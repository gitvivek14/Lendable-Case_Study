from __future__ import annotations

import json
import os
import time
from typing import Any, TypeVar

import pandas as pd
from pydantic import BaseModel, ValidationError

from .models import (
    AnalysisPlan,
    AnswerSpec,
    GroundedResponse,
    PresentationSpec,
    QueryProposal,
    ResultReview,
    SQLDraft,
    SQLReview,
    SemanticPlan,
)
from .policy import POLICY
from .response.models import GroundedAnswerPlan, VerbalizedResponse

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - surfaced through available/status_label
    genai = None
    types = None


SCHEMA_CONTEXT = """
SQLite schema
-------------
loans(
  loan_id TEXT PRIMARY KEY, customer_id TEXT, originator_id TEXT,
  originator_name TEXT, product_type TEXT, begin_date TEXT,
  original_end_date TEXT, rescheduled_end_date TEXT,
  reschedule_flag INTEGER, principal REAL,
  total_principal_interest REAL, currency_type TEXT, monthly_rate REAL
)
history(
  loan_id TEXT, record_date TEXT, month_on_book INTEGER,
  amount_due REAL, amount_paid REAL, days_late INTEGER, status TEXT,
  PRIMARY KEY(loan_id, month_on_book)
)
Relationship: history.loan_id = loans.loan_id.
Dates are ISO YYYY-MM-DD. All amounts are KES.
"""

METRIC_CONTRACT = POLICY.prompt_contract()

SQL_RULES = """
SQL execution rules
-------------------
- Generate exactly one SQLite SELECT or WITH statement.
- Query only loans and history.
- Use deterministic aliases and ORDER BY for displayed groups.
- Return aggregated evidence whenever possible and no more than 500 rows.
- Perform retrieval and portfolio calculations in SQL, not in prose.
- Never use PRAGMA, ATTACH, DDL, DML, comments, filesystem functions, or multiple statements.
"""

SEMANTIC_ROUTING_CONTEXT = """
Available analytical capabilities
---------------------------------
- par_trend: historical PAR0+/PAR30+/PAR60+ trend. Route governed_metric.
- par_comparison: governed PAR sliced or filtered by originator, product, rescheduled
  status, vintage, aging band, or time. Route governed_metric.
- rescheduled_par_contribution: how much current PAR comes from rescheduled loans;
  this is contribution by both late-loan count and late exposure, not causality.
  Route governed_metric.
- par_driver: why/what is driving portfolio PAR movement. Route trusted_analysis.
- reschedule_lateness: whether PAR includes lateness on rescheduled loans, whether
  due patterns align with revised terms, or provenance of days_late. Route trusted_analysis.
- reschedule_performance: whether rescheduled loans perform differently over their
  lifetime. Route trusted_analysis.
- generic: a legitimate database question outside these capabilities. Route ad_hoc_sql.

Disambiguation rules
--------------------
- "How much of PAR is driven by rescheduled loans?" is a contribution/share question,
  so use rescheduled_par_contribution. It is not the general par_driver investigation.
- "Does PAR include lateness from rescheduled loans?" asks about inclusion and schedule
  provenance, so use reschedule_lateness. It is not a segment PAR comparison.
- "What is driving PAR?" without limiting it to rescheduled share uses par_driver.
- Select semantics from meaning and parameters, not exact wording.
- Do not output SQL. The backend owns governed formulas and trusted evidence contracts.

Response-focus contract
-----------------------
- par_trend -> sub_intent=historical_trend, answer_target=requested_series_trend
- par_comparison -> sub_intent=current_comparison, answer_target=current_par_comparison
- rescheduled_par_contribution -> sub_intent=rescheduled_par_contribution,
  answer_target=rescheduled_par_contribution
- par_driver -> sub_intent=driver_attribution,
  answer_target=reconciled_driver_contributions
- reschedule_performance -> sub_intent=cohort_performance,
  answer_target=observed_reschedule_performance_difference
- generic -> sub_intent=ad_hoc_query, answer_target=ad_hoc_result
- reschedule_lateness has three distinct focuses:
  * inclusion/counting in PAR -> sub_intent=par_inclusion,
    answer_target=late_rescheduled_loans_are_included_in_par
  * whether observed dues align to original/revised terms -> sub_intent=schedule_alignment,
    answer_target=observed_schedule_alignment
  * whether the database can prove the schedule used for days_late/DPD ->
    sub_intent=days_late_schedule_provenance,
    answer_target=days_late_schedule_provenance
- The answer_target must belong to the selected analysis and sub_intent.

Execution and defaults
----------------------
- governed metric requests use mode=direct; open-ended driver/performance investigations
  use mode=investigative; long-tail SQL uses mode=ad_hoc.
- If no PAR threshold is stated, leave thresholds_explicit=false; the registry applies
  the documented default. Do the same for basis with bases_explicit=false.
- comparison_months is 12 unless the user requests another comparison window.
- presentation is a recommendation only. The backend validates it against result shape.
"""


TModel = TypeVar("TModel", bound=BaseModel)


_GEMINI_JSON_SCHEMA_KEYS = {
    "$id",
    "$defs",
    "$ref",
    "$anchor",
    "type",
    "format",
    "title",
    "description",
    "enum",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "anyOf",
    "oneOf",
    "properties",
    "additionalProperties",
    "required",
    "propertyOrdering",
}


def _gemini_json_schema(schema: type[BaseModel]) -> dict[str, Any]:
    """Convert Pydantic JSON Schema to Gemini's documented JSON subset.

    ``response_schema`` uses Gemini's smaller OpenAPI-style schema and rejects
    Pydantic's ``additionalProperties`` keyword. ``response_json_schema`` supports
    that keyword, so strict model contracts can remain intact. Pydantic annotations
    outside Gemini's supported subset (for example ``default``) are omitted here;
    the complete Pydantic model is still applied to the returned payload locally.
    """

    def clean_node(node: Any) -> Any:
        if isinstance(node, list):
            return [clean_node(item) for item in node]
        if not isinstance(node, dict):
            return node

        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key not in _GEMINI_JSON_SCHEMA_KEYS:
                continue
            if key in {"properties", "$defs"}:
                cleaned[key] = {name: clean_node(child) for name, child in value.items()}
            elif key == "additionalProperties" and isinstance(value, dict):
                cleaned[key] = clean_node(value)
            else:
                cleaned[key] = clean_node(value)
        return cleaned

    return clean_node(schema.model_json_schema())


class GeminiPlanner:
    """Typed LLM stages used by the bounded portfolio-agent state machine."""

    provider_name = "Gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
        self._client: Any | None = None

    @property
    def available(self) -> bool:
        return bool(self.api_key and genai is not None)

    @property
    def status_label(self) -> str:
        if self.available:
            return f"Gemini agent connected · {self.model}"
        if self.api_key and genai is None:
            return "Gemini key found · SDK unavailable"
        return "Gemini not configured"

    def _get_client(self):
        if not self.available:
            raise RuntimeError("Gemini is not configured. Set GEMINI_API_KEY.")
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _structured(self, prompt: str, schema: type[TModel]) -> TModel:
        """Request typed output and allow one schema-repair turn when needed.

        The retry is deliberately limited to validation failures. Network, quota, and
        authentication errors are surfaced immediately so the service can fail safely.
        """
        current_prompt = prompt
        for attempt in range(2):
            response = None
            for api_attempt in range(2):
                try:
                    response = self._get_client().models.generate_content(
                        model=self.model,
                        contents=current_prompt,
                        config=types.GenerateContentConfig(
                            temperature=0,
                            max_output_tokens=4096,
                            response_mime_type="application/json",
                            response_json_schema=_gemini_json_schema(schema),
                        ),
                    )
                    break
                except Exception as exc:
                    code = getattr(exc, "code", None)
                    transient = isinstance(code, int) and (code == 429 or code >= 500)
                    if api_attempt == 1 or not transient:
                        raise
                    time.sleep(1.5)
            if response is None:  # pragma: no cover - defensive guard
                raise RuntimeError("Gemini returned no response.")
            parsed = getattr(response, "parsed", None)
            try:
                if parsed is not None:
                    return schema.model_validate(parsed)
                return schema.model_validate_json(response.text)
            except ValidationError as exc:
                if attempt == 1:
                    raise
                previous = response.text or json.dumps(parsed, default=str)
                current_prompt = f"""
Your previous response failed the required structured-output contract.
Correct only the schema/field errors and return the complete corrected object.
Do not omit SQL or analysis content that was valid.

Validation errors:
{exc}

Original task:
{prompt}

Previous response:
{previous}
"""
        raise RuntimeError("Structured-output validation exhausted unexpectedly.")

    def propose_query(self, question: str, data_cutoff: str) -> QueryProposal:
        prompt = f"""
You are the planning and SQL-generation stage of a governed loan portfolio agent.
First formulate a precise business plan, then generate the single SQLite query that implements it.
Resolve relative phrases such as current/latest using data cutoff {data_cutoff}.
Use the default active-portfolio and PAR definitions whenever the question is about PAR.
Only request clarification if different interpretations would materially change the answer.
If clarification is required, set sql to null. Otherwise sql is required.

{SCHEMA_CONTEXT}
{METRIC_CONTRACT}
{SQL_RULES}

User question: {question}
"""
        return self._structured(prompt, QueryProposal)

    def plan_semantics(self, question: str, data_cutoff: str) -> SemanticPlan:
        """Classify analytical meaning without asking the model to implement formulas."""

        prompt = f"""
You are the semantic-planning stage of a governed loan portfolio analytics agent.
Return a typed analytical plan only; never generate SQL in this stage.
Resolve current/latest relative to data cutoff {data_cutoff}. Choose the narrowest
supported capability that answers the question. Use clarification only when different
reasonable interpretations would materially change the calculation.
Set thresholds_explicit=true only when the user explicitly asks for specific PAR
thresholds or says "only"; otherwise leave it false so portfolio PAR trend defaults to
PAR0+/PAR30+/PAR60+. Set bases_explicit=true only when the user explicitly selects or
limits loan-count, customer-count, or exposure basis; otherwise leave it false.

{SEMANTIC_ROUTING_CONTEXT}
{METRIC_CONTRACT}

User question: {question}
"""
        return self._structured(prompt, SemanticPlan)

    def repair_semantic_plan(
        self,
        question: str,
        data_cutoff: str,
        previous: SemanticPlan,
        feedback: str,
    ) -> SemanticPlan:
        prompt = f"""
Repair the typed semantic plan using the response-capability contract. Preserve the
user's analytical intent, but correct the analysis/sub_intent/answer_target combination.
Do not generate SQL. Return the complete SemanticPlan.

{SEMANTIC_ROUTING_CONTEXT}
{METRIC_CONTRACT}

Data cutoff: {data_cutoff}
Question: {question}
Previous plan: {previous.model_dump_json(indent=2)}
Validation feedback: {feedback}
"""
        return self._structured(prompt, SemanticPlan)

    def generate_ad_hoc_sql(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        data_cutoff: str,
    ) -> SQLDraft:
        """Generate SQL only for the explicitly routed long-tail lane."""

        prompt = f"""
You are the guarded ad-hoc SQL stage of a portfolio analytics agent. The semantic
router determined that the question is not covered by a governed metric or trusted
workflow. Generate exactly one safe SQLite query that retrieves the evidence required
by the plan. Do not silently change the analytical meaning.

{SCHEMA_CONTEXT}
{METRIC_CONTRACT}
{SQL_RULES}

Data cutoff: {data_cutoff}
Question: {question}
Semantic plan: {semantic_plan.model_dump_json(indent=2)}
"""
        return self._structured(prompt, SQLDraft)

    def verbalize_answer(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        answer_plan: GroundedAnswerPlan,
    ) -> VerbalizedResponse:
        prompt = f"""
You are a concise verbalizer for a governed portfolio-risk agent. The supplied
GroundedAnswerPlan is the complete factual contract. Do not calculate, reinterpret,
or introduce facts. Every statement must cite one or more exact semantic claim IDs
from the plan. Atomic dependency facts are expanded and validated by the backend.

Rules:
1. Preserve the backend-owned evidence level and assertion_mode of every cited claim
   in the natural wording. Do not output certainty, evidence_level, or assertion_mode.
2. Introduce no number absent from the cited semantic claims and their dependencies.
3. Do not infer trend direction, monotonicity, extrema, causality, or volatility.
   Use formatted_start, formatted_end, and formatted_change for trend quantities.
   A change between percentage rates uses percentage points, never percent.
4. Do not use steady/continuous/consistent trend language unless the supplied trend
   shape explicitly permits it.
5. A NOT_ANSWERABLE claim must remain an explicit limitation.
6. Cite every required_claim_id somewhere in the response. The summary must cite at
   least one primary_claim_id and directly answer the selected
   answer_target.
7. Optional facts may be omitted. Methodology is for the UI expander and should not be
   repeated unless it materially changes the answer.
8. Never combine claims with different assertion_mode values in one statement. Put
   direct findings, qualified inferences, and data limitations in separate statements.
9. Select one presentation_recommendation only from presentation_options.
10. Prefer a short risk-officer-friendly synthesis that compares direction and magnitude
    instead of listing mechanical diagnostics.

Question: {question}
Semantic plan: {semantic_plan.model_dump_json(indent=2)}
Grounded factual contract: {json.dumps(answer_plan.composition_contract(), indent=2)}
"""
        return self._structured(prompt, VerbalizedResponse)

    def repair_verbalization(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        answer_plan: GroundedAnswerPlan,
        previous: VerbalizedResponse,
        feedback: str,
    ) -> VerbalizedResponse:
        prompt = f"""
Repair the structured verbalization so every statement cites only valid semantic claim IDs
and uses only claims present in the GroundedAnswerPlan. Preserve evidence levels and do not
introduce calculations or qualitative trend properties. Cover every required_claim_id,
make the summary cite primary_claim_ids, and select only an allowed presentation.
Do not output certainty, evidence_level, effective_level, or assertion_mode. Split
claims with different backend assertion modes into separate statements.

Question: {question}
Semantic plan: {semantic_plan.model_dump_json(indent=2)}
Grounded factual contract: {json.dumps(answer_plan.composition_contract(), indent=2)}
Previous verbalization: {previous.model_dump_json(indent=2)}
Validation feedback: {feedback}
"""
        return self._structured(prompt, VerbalizedResponse)

    def review_sql(self, question: str, plan: AnalysisPlan, sql: str) -> SQLReview:
        prompt = f"""
You are the semantic SQL critic. Review the SQL against the question, analysis plan, schema,
and every relevant business rule. Reject queries with incorrect grain, denominator, status filter,
threshold, cumulative-field handling, latest-snapshot logic, comparison window, or exposure formula.
Do not reject solely for stylistic differences. Provide actionable feedback when rejecting.

{SCHEMA_CONTEXT}
{METRIC_CONTRACT}
{SQL_RULES}

Question: {question}
Plan: {plan.model_dump_json(indent=2)}
SQL: {sql}
"""
        return self._structured(prompt, SQLReview)

    def revise_sql(self, question: str, plan: AnalysisPlan, sql: str, feedback: str) -> SQLDraft:
        prompt = f"""
You are repairing SQL in a bounded agent feedback loop. Correct every supplied issue while
preserving the original analysis intent. Return one complete replacement query.

{SCHEMA_CONTEXT}
{METRIC_CONTRACT}
{SQL_RULES}

Question: {question}
Plan: {plan.model_dump_json(indent=2)}
Previous SQL: {sql}
Critic/execution feedback: {feedback}
"""
        return self._structured(prompt, SQLDraft)

    def review_and_compose(
        self,
        question: str,
        plan: AnalysisPlan,
        sql: str,
        data: pd.DataFrame,
        truncated: bool,
    ) -> GroundedResponse:
        evidence = self._evidence_payload(data, truncated, max_rows=100)
        prompt = f"""
You are the combined result critic and grounded presentation stage of a portfolio analytics agent.
First decide whether the executed evidence is sufficient and internally plausible. Check for empty
evidence, missing periods, wrong grain, missing metrics, duplicated categories, impossible percentages,
or unsupported conclusions. Require a requery only when SQL must change.

If requery is required, provide actionable review feedback and set answer to null.
Otherwise provide the final answer using only the SQL result. Never invent unavailable values, external
standards, or causal explanations. Use KES for every currency value—never $, USD, or another symbol.
Mention the relevant date and whether metrics are loan-count or exposure based.

Choose the primary presentation after inspecting the result:
- line chart for ordered time trends;
- bar chart for category comparisons;
- stacked_bar for contribution/share composition;
- table for detailed records, validation evidence, or results unsuitable for a chart;
- kpi for a small number of scalar results (the evidence table will still be available).
Only name columns that exactly exist in Result evidence. KPI values must be copied from the result.

{METRIC_CONTRACT}

Question: {question}
Plan: {plan.model_dump_json(indent=2)}
Executed SQL: {sql}
Result evidence: {evidence}
"""
        return self._structured(prompt, GroundedResponse)

    def repair_presentation(
        self,
        answer: AnswerSpec,
        available_columns: list[str],
        feedback: str,
    ) -> PresentationSpec:
        prompt = f"""
Repair only the presentation specification. Use exact available column names.
If a valid chart cannot be built, choose table. Do not change or reinterpret the answer.

Available columns: {json.dumps(available_columns)}
Previous presentation: {answer.presentation.model_dump_json(indent=2)}
Validation feedback: {feedback}
"""
        return self._structured(prompt, PresentationSpec)

    def repair_answer(
        self,
        question: str,
        plan: AnalysisPlan,
        sql: str,
        data: pd.DataFrame,
        previous: AnswerSpec,
        feedback: str,
    ) -> AnswerSpec:
        evidence = self._evidence_payload(data, truncated=False, max_rows=100)
        prompt = f"""
You are repairing a grounded portfolio answer that failed a deterministic completeness check.
Correct every issue using only the SQL evidence. Preserve accurate content, use KES for currency,
and do not invent causes or external standards. Return the complete AnswerSpec, including a
presentation that names only exact result columns.

{METRIC_CONTRACT}

Question: {question}
Plan: {plan.model_dump_json(indent=2)}
Executed SQL: {sql}
Result evidence: {evidence}
Previous answer: {previous.model_dump_json(indent=2)}
Required corrections: {feedback}
"""
        return self._structured(prompt, AnswerSpec)

    @staticmethod
    def _evidence_payload(data: pd.DataFrame, truncated: bool, max_rows: int = 50) -> str:
        safe = data.head(max_rows).astype(object).where(pd.notna(data.head(max_rows)), None)
        payload = {
            "row_count_returned": int(len(data)),
            "truncated": truncated,
            "columns": [str(column) for column in data.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in data.dtypes.items()},
            "rows": safe.to_dict(orient="records"),
        }
        return json.dumps(payload, default=str)
