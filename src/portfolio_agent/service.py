from __future__ import annotations

import re
import hashlib
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .database import PortfolioDatabase, QueryOutput, locate_database
from .evidence import CLAIM_RESOLVER, render_governed_summary
from .analyses import run_trusted_analysis
from .intent import classify_local_intent
from .integrity import run_integrity_checks
from .investigation import InvestigationState, InvestigationStopReason
from .models import (
    AnalysisKind,
    AnalysisPlan,
    AnalysisResult,
    AnalysisRoute,
    AnswerSpec,
    Metric,
    PresentationSpec,
    ResultSection,
    SQLDraft,
    SemanticPlan,
)
from .queries import TOOL_REGISTRY
from .policy import POLICY
from .providers import create_planner
from .response import (
    build_claim_answer_plan,
    build_governed_answer_plan,
    render_grounded_answer,
    validate_verbalized_response,
)
from .safety import validate_readonly_sql
from .semantic import RESPONSE_CAPABILITIES, SemanticCompiler, SemanticRouter


StageCallback = Callable[[str, str], None]

RESPONSE_CONTRACT_VERSION = "grounded-answer-plan/3"
CLAIM_CONTRACT_VERSION = "semantic-claim/1"
VALIDATOR_VERSION = "semantic-grounding/1"
VERBALIZER_PROMPT_VERSION = "portfolio-verbalizer/3"


@dataclass(slots=True)
class RequestBudget:
    max_model_calls: int
    max_tool_calls: int
    model_calls: int = 0
    tool_calls: int = 0

    def use_model(self, stage: str) -> None:
        if self.model_calls >= self.max_model_calls:
            raise RuntimeError(f"Model-call budget exhausted before {stage}.")
        self.model_calls += 1

    def use_tool(self, stage: str) -> None:
        if self.tool_calls >= self.max_tool_calls:
            raise RuntimeError(f"Tool-call budget exhausted before {stage}.")
        self.tool_calls += 1

    def snapshot(self) -> dict[str, int]:
        return {
            "model_calls": self.model_calls,
            "max_model_calls": self.max_model_calls,
            "tool_calls": self.tool_calls,
            "max_tool_calls": self.max_tool_calls,
        }


class PipelineError(RuntimeError):
    def __init__(self, message: str, category: str = "PIPELINE_ERROR"):
        super().__init__(message)
        self.category = category


class PortfolioAgent:
    """Semantic-first orchestrator for governed, trusted, and ad-hoc analysis."""

    MAX_SQL_ATTEMPTS = 3

    def __init__(
        self,
        project_root: Path | None = None,
        database_path: Path | None = None,
        planner: Any | None = None,
    ):
        self.project_root = (project_root or Path.cwd()).resolve()
        self.db = PortfolioDatabase(database_path or locate_database(self.project_root))
        self.planner = planner or create_planner()
        self.dataset = self.db.metadata()
        self.integrity = run_integrity_checks(self.db)
        self.semantic_router = SemanticRouter()
        self.semantic_compiler = SemanticCompiler()
        self.max_model_calls = max(1, int(os.getenv("AGENT_MAX_MODEL_CALLS", "3")))
        self.max_tool_calls = max(1, int(os.getenv("AGENT_MAX_TOOL_CALLS", "6")))
        self.response_composition = os.getenv("AGENT_RESPONSE_COMPOSITION", "model").strip().lower()
        self._response_cache: dict[str, Any] = {}

    @property
    def status_label(self) -> str:
        return self.planner.status_label

    @property
    def provider_name(self) -> str:
        return str(getattr(self.planner, "provider_name", "Gemini"))

    def answer(self, question: str, on_stage: StageCallback | None = None) -> AnalysisResult:
        clean_question = question.strip()
        if not clean_question:
            return self._error_result(question, "Please enter a portfolio question.")

        if not self.planner.available:
            result = self._error_result(
                clean_question,
                f"{self.provider_name} is not configured, so the AI investigation was not run.",
            )
            result.route = "AI investigation unavailable"
            result.metadata = {
                "retryable": False,
                "failure_type": "configuration",
                "provider": self.provider_name,
            }
            return result

        try:
            return self._run_agentic(clean_question, on_stage)
        except Exception as exc:
            safe_error = self._sanitize_error(exc)
            category = getattr(exc, "category", "MODEL_OR_PIPELINE_ERROR")
            labels = {
                "SEMANTIC_PLAN_ERROR": (f"{self.provider_name} planning failed", f"{self.provider_name} could not interpret this request safely."),
                "UNSUPPORTED_SEMANTIC_QUERY": ("Semantic capability unavailable", "This analysis is not yet supported by the governed semantic layer."),
                "SQL_SAFETY_ERROR": ("SQL safety validation failed", "The proposed query was rejected by the read-only safety boundary."),
                "SQL_EXECUTION_ERROR": ("Database execution failed", "The approved query could not be executed."),
                "RESULT_VALIDATION_ERROR": ("Evidence validation failed", "The returned evidence did not satisfy its analytical contract."),
                "MODEL_EXPLANATION_ERROR": ("Answer generation failed", "Validated evidence was produced, but the final explanation could not be completed safely."),
            }
            route, message = labels.get(
                category,
                ("Analysis pipeline failed", f"{self.provider_name} could not complete this analysis safely."),
            )
            result = self._error_result(
                clean_question,
                f"{message} Retry the request.",
            )
            result.route = route
            result.metadata = {
                "provider": self.provider_name,
                "retryable": True,
                "failure_type": type(exc).__name__,
                "error_category": category,
                "pipeline_error": safe_error,
            }
            return result

    def _sanitize_error(self, exc: Exception) -> str:
        """Keep diagnostics useful without exposing the configured credential."""

        message = f"{type(exc).__name__}: {exc}"
        configured_key = str(getattr(self.planner, "api_key", "") or "")
        if configured_key:
            message = message.replace(configured_key, "[REDACTED_API_KEY]")
        message = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", message)
        message = re.sub(
            r"(?i)(api[_ -]?key|key)(\s*[:=]\s*)[^\s,;&]+",
            r"\1\2[REDACTED]",
            message,
        )
        return message[:4_000]

    def verified_report(self, question: str) -> AnalysisResult:
        """Run an explicitly selected audited report without invoking a model provider."""
        clean_question = question.strip()
        local_plan = classify_local_intent(clean_question)
        if local_plan.tool not in TOOL_REGISTRY:
            return self._error_result(clean_question, "No audited report matches this selection.")
        result = TOOL_REGISTRY[local_plan.tool](self.db, clean_question)
        result.route = "Verified report · audited SQL · no LLM"
        result.metadata["verified_report"] = True
        result.metadata["policy_version"] = POLICY.version
        return result

    def _run_agentic(self, question: str, on_stage: StageCallback | None) -> AnalysisResult:
        trace: list[dict[str, Any]] = []
        request_id = str(uuid.uuid4())
        budget = RequestBudget(self.max_model_calls, self.max_tool_calls)

        def stage(name: str, detail: str) -> None:
            trace.append({"stage": name, "detail": detail})
            if on_stage:
                on_stage(name, detail)

        cutoff = str(self.dataset["data_cutoff"])
        stage("Interpret question", "Creating a typed semantic plan without generating SQL")
        try:
            budget.use_model("semantic planning")
            proposed_plan = self.planner.plan_semantics(question, cutoff)
        except Exception as exc:
            raise PipelineError(str(exc), "SEMANTIC_PLAN_ERROR") from exc
        try:
            semantic_plan = self.semantic_router.normalize(proposed_plan)
        except Exception as exc:
            if not hasattr(self.planner, "repair_semantic_plan"):
                raise PipelineError(str(exc), "SEMANTIC_PLAN_ERROR") from exc
            stage("Repair semantic focus", "Correcting an invalid analysis/sub-intent/answer-target combination")
            try:
                budget.use_model("semantic repair")
                repaired_plan = self.planner.repair_semantic_plan(
                    question, cutoff, proposed_plan, str(exc)
                )
                semantic_plan = self.semantic_router.normalize(repaired_plan)
            except Exception as repair_exc:
                raise PipelineError(str(repair_exc), "SEMANTIC_PLAN_ERROR") from repair_exc

        analysis_plan = self.semantic_router.to_analysis_plan(semantic_plan, cutoff)
        if semantic_plan.needs_clarification:
            message = semantic_plan.clarification_question or "Please clarify the requested analysis."
            return self._clarification_result(question, analysis_plan, message, trace)

        stage(
            "Route analysis",
            f"Selected {semantic_plan.route.value} / {semantic_plan.analysis.value}",
        )
        if semantic_plan.route == AnalysisRoute.GOVERNED_METRIC:
            return self._run_governed(
                question, semantic_plan, analysis_plan, trace, request_id, stage, budget
            )
        if semantic_plan.route == AnalysisRoute.TRUSTED_ANALYSIS:
            return self._run_trusted(
                question, semantic_plan, trace, request_id, stage, budget
            )
        return self._run_ad_hoc(
            question, semantic_plan, analysis_plan, trace, request_id, stage
        )

    def _run_governed(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        analysis_plan: AnalysisPlan,
        trace: list[dict[str, Any]],
        request_id: str,
        stage: Callable[[str, str], None],
        budget: RequestBudget,
    ) -> AnalysisResult:
        cutoff = str(self.dataset["data_cutoff"])
        stage("Compile governed metric", "Composing canonical SQL from the versioned semantic registry")
        try:
            compiled = self.semantic_compiler.compile(semantic_plan, cutoff)
        except Exception as exc:
            raise PipelineError(str(exc), "UNSUPPORTED_SEMANTIC_QUERY") from exc

        stage("Validate SQL safety", "Applying the global read-only SQL safety boundary")
        try:
            sql = validate_readonly_sql(compiled.sql)
        except Exception as exc:
            raise PipelineError(str(exc), "SQL_SAFETY_ERROR") from exc

        stage("Execute governed query", "Running compiler-owned SQL against read-only SQLite")
        try:
            budget.use_tool("governed metric execution")
            output = self.db.query(sql, compiled.params, max_rows=POLICY.row_limit)
        except Exception as exc:
            raise PipelineError(str(exc), "SQL_EXECUTION_ERROR") from exc

        stage("Validate evidence", f"Checking governed result contract {compiled.contract}")
        try:
            compiled.validate_result(output.data)
        except Exception as exc:
            raise PipelineError(str(exc), "RESULT_VALIDATION_ERROR") from exc

        governed_summary = render_governed_summary(semantic_plan, output.data, cutoff)
        stage("Build factual response", "Calculating deterministic focus, snapshot, and trend facts")
        answer_plan = build_governed_answer_plan(
            semantic_plan,
            output.data,
            cutoff,
            compiled.title,
            governed_summary,
        )
        answer, explanation_mode, explanation_warning, composition_cache_hit = self._compose_grounded_answer(
            question, semantic_plan, answer_plan, budget, stage
        )

        stage("Complete", "Returning compiler-owned evidence with an auditable semantic plan")
        return self._build_governed_result(
            question,
            semantic_plan,
            analysis_plan,
            answer,
            compiled,
            output,
            sql,
            trace,
            request_id,
            explanation_mode,
            explanation_warning,
            answer_plan.model_dump(mode="json"),
            budget.snapshot(),
            composition_cache_hit,
        )

    def _run_trusted(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        trace: list[dict[str, Any]],
        request_id: str,
        stage: Callable[[str, str], None],
        budget: RequestBudget,
    ) -> AnalysisResult:
        investigation = InvestigationState(
            objective=semantic_plan.interpretation,
            allowed_tools=[semantic_plan.analysis.value],
            max_steps=min(self.max_tool_calls, 6),
        )
        stage("Plan investigation", "Selecting a trusted analytical tool within the request budget")
        stage("Run trusted workflow", "Executing a bounded investigation with its own evidence contract")
        workflow_started = time.perf_counter()
        try:
            budget.use_tool("trusted analysis")
            evidence_bundle = run_trusted_analysis(self.db, question, semantic_plan)
        except Exception as exc:
            raise PipelineError(str(exc), "RESULT_VALIDATION_ERROR") from exc
        workflow_latency_ms = round((time.perf_counter() - workflow_started) * 1_000, 2)

        stage("Validate evidence", f"Checking trusted result contract {evidence_bundle.contract}")
        evidence_bundle.validate()
        investigation.record(
            tool=semantic_plan.analysis.value,
            objective=semantic_plan.interpretation,
            observation=f"Validated evidence contract {evidence_bundle.contract}.",
            evidence_ids=[claim.key for claim in evidence_bundle.claims],
        )
        investigation.stop(InvestigationStopReason.SUFFICIENT_EVIDENCE)
        stage("Observe and stop", "The trusted evidence contract is sufficient; no duplicate tool call is needed")
        capability = RESPONSE_CAPABILITIES.capability(semantic_plan)
        try:
            resolved_claims = CLAIM_RESOLVER.resolve(
                semantic_plan, evidence_bundle.claims, capability
            )
        except Exception as exc:
            raise PipelineError(str(exc), "RESULT_VALIDATION_ERROR") from exc
        answer_plan = build_claim_answer_plan(
            semantic_plan,
            resolved_claims,
            title=evidence_bundle.result.title,
            workflow_summary=evidence_bundle.result.takeaway,
            limitations=evidence_bundle.result.assumptions,
            allow_model_verbalization=(
                True
            ),
            analysis_result=evidence_bundle.result,
        )
        result = evidence_bundle.result
        answer, explanation_mode, explanation_warning, composition_cache_hit = self._compose_grounded_answer(
            question, semantic_plan, answer_plan, budget, stage
        )

        result.title = answer.title
        result.takeaway = answer.answer
        result.interpretation = semantic_plan.interpretation
        result.assumptions = list(dict.fromkeys([
            *semantic_plan.assumptions,
            *result.assumptions,
            *answer.caveats,
            "The trusted workflow validated its typed evidence before the model received aggregates.",
        ]))
        result.route = (
            f"{self.provider_name} semantic agent · trusted analysis · "
            f"{getattr(self.planner, 'model', 'configured model')} · "
            f"{'model-composed answer' if 'model_composer' in explanation_mode else 'grounded fallback'}"
        )
        result.metadata.update({
            "request_id": request_id,
            "pipeline_trace": trace,
            "semantic_plan": semantic_plan.model_dump(mode="json"),
            "selected_route": semantic_plan.route.value,
            "selected_analysis": semantic_plan.analysis.value,
            "evidence_contract": evidence_bundle.contract,
            "result_validation": "passed",
            "answerability_claims": [claim.model_dump(mode="json") for claim in evidence_bundle.claims],
            "answerability_levels": sorted({claim.level.value for claim in evidence_bundle.claims}),
            "grounded_answer_plan": answer_plan.model_dump(mode="json"),
            "primary_claim_key": resolved_claims.primary.key,
            "supporting_claim_keys": [claim.key for claim in resolved_claims.supporting],
            "explanation_mode": explanation_mode,
            "explanation_warning": explanation_warning,
            "composition_cache_hit": composition_cache_hit,
            "request_budget": budget.snapshot(),
            "investigation_state": investigation.model_dump(mode="json"),
            "row_count": sum(len(section.data) for section in result.sections),
            "query_latency_ms": workflow_latency_ms,
            "model": getattr(self.planner, "model", "unknown"),
            "provider": self.provider_name,
            "policy_version": POLICY.version,
            "prompt_contract": "semantic-portfolio-agent/2.0",
            "response_contract_version": RESPONSE_CONTRACT_VERSION,
            "claim_contract_version": CLAIM_CONTRACT_VERSION,
            "validator_version": VALIDATOR_VERSION,
            "verbalizer_prompt_version": VERBALIZER_PROMPT_VERSION,
            "selected_semantic_claim_ids": answer_plan.required_claim_ids,
            "expanded_dependency_fact_ids": sorted({
                dependency
                for claim_id in answer_plan.required_claim_ids
                for dependency in answer_plan.claim_for(claim_id).dependency_fact_ids
            }),
            "retry_count": 0,
        })
        stage("Complete", "Returning validated trusted evidence and explicit provenance")
        return result

    def _compose_grounded_answer(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        answer_plan: Any,
        budget: RequestBudget,
        stage: Callable[[str, str], None],
    ) -> tuple[AnswerSpec, str, str | None, bool]:
        """Use the selected model normally; retain one repair and a grounded fallback."""

        can_compose = (
            answer_plan.allow_model_verbalization
            and self.response_composition != "fallback"
            and hasattr(self.planner, "verbalize_answer")
        )
        if not can_compose:
            stage("Render grounded fallback", "Model composition is disabled or unavailable")
            return render_grounded_answer(answer_plan), "grounded_answer_plan_renderer", None, False

        cache_material = "|".join([
            RESPONSE_CONTRACT_VERSION,
            CLAIM_CONTRACT_VERSION,
            VALIDATOR_VERSION,
            VERBALIZER_PROMPT_VERSION,
            self.provider_name,
            str(getattr(self.planner, "model", "unknown")),
            question,
            semantic_plan.model_dump_json(),
            answer_plan.model_dump_json(),
        ])
        cache_key = hashlib.sha256(cache_material.encode("utf-8")).hexdigest()
        cached = self._response_cache.get(cache_key)
        if cached is not None:
            stage("Reuse grounded composition", "Using a validated response for the identical factual contract")
            return render_grounded_answer(answer_plan, cached), "cached_structured_model_composer", None, True

        stage("Compose grounded response", "Selected model is synthesizing only cited verified facts")
        verbalized = None
        try:
            budget.use_model("grounded response composition")
            verbalized = self.planner.verbalize_answer(question, semantic_plan, answer_plan)
            validate_verbalized_response(verbalized, answer_plan)
            self._remember_composition(cache_key, verbalized)
            return render_grounded_answer(answer_plan, verbalized), "structured_model_composer", None, False
        except Exception as exc:
            category = getattr(exc, "category", None)
            first_error = self._sanitize_error(exc)
            if category:
                first_error = f"{category} · {first_error}"
            repaired = None
            if verbalized is not None and hasattr(self.planner, "repair_verbalization"):
                stage("Repair grounded response", "Applying one bounded repair without re-running analysis")
                try:
                    budget.use_model("grounded response repair")
                    candidate = self.planner.repair_verbalization(
                        question, semantic_plan, answer_plan, verbalized, str(exc)
                    )
                    validate_verbalized_response(candidate, answer_plan)
                    repaired = candidate
                except Exception as repair_exc:
                    category = getattr(repair_exc, "category", None)
                    first_error = self._sanitize_error(repair_exc)
                    if category:
                        first_error = f"{category} · {first_error}"
            if repaired is not None:
                self._remember_composition(cache_key, repaired)
                return render_grounded_answer(answer_plan, repaired), "repaired_structured_model_composer", first_error, False
            stage("Render grounded fallback", "Validated evidence remains available after composition failure")
            return render_grounded_answer(answer_plan), "grounded_answer_plan_fallback", first_error, False

    def _remember_composition(self, key: str, response: Any) -> None:
        if len(self._response_cache) >= 128:
            self._response_cache.pop(next(iter(self._response_cache)))
        self._response_cache[key] = response

    def _run_ad_hoc(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        analysis_plan: AnalysisPlan,
        trace: list[dict[str, Any]],
        request_id: str,
        stage: Callable[[str, str], None],
    ) -> AnalysisResult:
        cutoff = str(self.dataset["data_cutoff"])
        stage("Generate ad-hoc SQL", "Generating SQL only for a long-tail question outside governed coverage")
        try:
            draft = self.planner.generate_ad_hoc_sql(question, semantic_plan, cutoff)
        except Exception as exc:
            raise PipelineError(str(exc), "SEMANTIC_PLAN_ERROR") from exc
        output, final_sql = self._validate_review_execute(
            question,
            analysis_plan,
            draft,
            stage,
            max_attempts=2,
        )
        stage("Critique result & choose presentation", "Grounding the answer in bounded ad-hoc evidence")
        grounded = self.planner.review_and_compose(
            question, analysis_plan, final_sql, output.data, output.truncated
        )
        if grounded.review.requires_requery:
            feedback = grounded.review.feedback or "; ".join(grounded.review.issues)
            stage("Repair ad-hoc SQL", "Applying the single bounded result-driven repair")
            revised = self.planner.revise_sql(question, analysis_plan, final_sql, feedback)
            output, final_sql = self._validate_review_execute(
                question,
                analysis_plan,
                revised,
                stage,
                max_attempts=1,
            )
            grounded = self.planner.review_and_compose(
                question, analysis_plan, final_sql, output.data, output.truncated
            )
        if grounded.review.requires_requery or grounded.answer is None:
            raise PipelineError("Ad-hoc result could not satisfy its planned evidence shape.", "RESULT_VALIDATION_ERROR")
        answer = self._validated_answer(
            question, analysis_plan, final_sql, output.data, grounded.answer, stage
        )
        presentation = self._validated_presentation(answer, output.data, stage)
        stage("Complete", "Returning bounded ad-hoc evidence with an auditable SQL trail")
        result = self._build_agentic_result(
            question,
            analysis_plan,
            answer,
            presentation,
            output,
            final_sql,
            trace,
            list(grounded.review.issues),
            request_id,
        )
        result.route = (
            f"{self.provider_name} semantic agent · guarded ad-hoc SQL · "
            f"{getattr(self.planner, 'model', 'configured model')}"
        )
        result.metadata.update({
            "semantic_plan": semantic_plan.model_dump(mode="json"),
            "selected_route": semantic_plan.route.value,
            "selected_analysis": semantic_plan.analysis.value,
            "prompt_contract": "semantic-portfolio-agent/2.0",
        })
        return result

    def _validate_review_execute(
        self,
        question: str,
        plan: AnalysisPlan,
        initial: SQLDraft,
        stage: Callable[[str, str], None],
        *,
        max_attempts: int | None = None,
    ) -> tuple[QueryOutput, str]:
        attempts = max_attempts or self.MAX_SQL_ATTEMPTS
        draft = initial
        last_feedback = ""

        for attempt in range(1, attempts + 1):
            stage("Validate SQL", f"Static safety validation · attempt {attempt}/{attempts}")
            try:
                sql = validate_readonly_sql(draft.sql)
            except Exception as exc:
                last_feedback = f"Static SQL validation failed: {exc}"
                if attempt == attempts:
                    raise PipelineError(last_feedback) from exc
                stage("Repair SQL", last_feedback)
                draft = self.planner.revise_sql(question, plan, draft.sql, last_feedback)
                continue

            stage("Critique SQL", f"Semantic business-rule review · attempt {attempt}/{attempts}")
            review = self.planner.review_sql(question, plan, sql)
            if not review.approved:
                issues = "; ".join(review.issues)
                last_feedback = review.feedback or issues or "Semantic SQL critic rejected the query."
                if attempt == attempts:
                    raise PipelineError(last_feedback)
                stage("Repair SQL", last_feedback)
                draft = self.planner.revise_sql(question, plan, sql, last_feedback)
                continue

            stage("Execute SQL", f"Running approved read-only query · attempt {attempt}/{attempts}")
            try:
                return self.db.query(sql, max_rows=POLICY.row_limit), sql
            except Exception as exc:
                last_feedback = f"SQLite execution failed: {exc}"
                if attempt == attempts:
                    raise PipelineError(last_feedback) from exc
                stage("Repair SQL", last_feedback)
                draft = self.planner.revise_sql(question, plan, sql, last_feedback)

        raise PipelineError(last_feedback or "SQL pipeline exhausted without a result.")

    def _validated_answer(
        self,
        question: str,
        plan: AnalysisPlan,
        sql: str,
        data: pd.DataFrame,
        answer: AnswerSpec,
        stage: Callable[[str, str], None],
    ) -> AnswerSpec:
        issue = self._ad_hoc_answer_issue(answer)
        if issue is None:
            return answer

        stage("Repair answer", issue)
        repaired = self.planner.repair_answer(question, plan, sql, data, answer, issue)
        remaining = self._ad_hoc_answer_issue(repaired)
        if remaining is not None:
            raise PipelineError(f"The repaired answer still failed its evidence contract: {remaining}")
        return repaired

    @staticmethod
    def _ad_hoc_answer_issue(answer: AnswerSpec) -> str | None:
        text = answer.answer.lower()
        if "$" in answer.answer or " usd" in text:
            return "Use KES, never $ or USD, for currency values"
        return None

    def _validated_presentation(
        self,
        answer: AnswerSpec,
        data: pd.DataFrame,
        stage: Callable[[str, str], None],
    ) -> PresentationSpec:
        issue = self._presentation_issue(answer.presentation, data)
        if issue is None:
            return answer.presentation

        stage("Repair presentation", issue)
        repaired = self.planner.repair_presentation(answer, [str(column) for column in data.columns], issue)
        if self._presentation_issue(repaired, data) is None:
            return repaired
        return PresentationSpec(
            display="table",
            rationale="The model's chart specification could not be validated against the SQL result, so the safe renderer used a table.",
        )

    @staticmethod
    def _presentation_issue(spec: PresentationSpec, data: pd.DataFrame) -> str | None:
        if spec.display != "chart":
            return None
        columns = {str(column) for column in data.columns}
        if spec.chart_type is None:
            return "A chart presentation requires chart_type."
        if not spec.x_column or spec.x_column not in columns:
            return "The requested x_column does not exist in the SQL result."
        if not spec.y_columns:
            return "A chart presentation requires at least one y_column."
        missing = [column for column in spec.y_columns if column not in columns]
        if missing:
            return f"Unknown y_column(s): {', '.join(missing)}."
        non_numeric = [column for column in spec.y_columns if not pd.api.types.is_numeric_dtype(data[column])]
        if non_numeric:
            return f"Chart y_column(s) must be numeric: {', '.join(non_numeric)}."
        if spec.series_column and spec.series_column not in columns:
            return "The requested series_column does not exist in the SQL result."
        if data.empty:
            return "An empty SQL result cannot be charted."
        return None

    def _build_agentic_result(
        self,
        question: str,
        plan: AnalysisPlan,
        answer: AnswerSpec,
        presentation: PresentationSpec,
        output: QueryOutput,
        sql: str,
        trace: list[dict[str, Any]],
        result_feedback: list[str],
        request_id: str,
    ) -> AnalysisResult:
        metrics = [Metric(item.label, item.value, item.help) for item in answer.kpis[:8]]
        if not metrics:
            metrics = [Metric("Rows returned", f"{len(output.data):,}")]

        if presentation.display == "chart":
            display_map = {"line": "line", "bar": "bar", "stacked_bar": "stacked"}
            section = ResultSection(
                title="Agent-selected visualization",
                data=output.data,
                display=display_map[presentation.chart_type or "bar"],
                x=presentation.x_column,
                y=presentation.y_columns,
                color=presentation.series_column,
                note=presentation.rationale,
            )
        else:
            section = ResultSection(
                title="SQL result" if presentation.display == "table" else "Supporting evidence",
                data=output.data,
                display="table",
                note=presentation.rationale,
            )

        caveats = list(dict.fromkeys([
            *plan.assumptions,
            *answer.caveats,
            *result_feedback,
            "The SQL was statically validated, semantically reviewed, and executed against SQLite in read-only mode.",
        ]))
        if output.truncated:
            caveats.append(f"Displayed results are limited to the first {POLICY.row_limit} rows.")

        return AnalysisResult(
            question=question,
            tool="custom_sql",
            title=answer.title,
            takeaway=answer.answer,
            interpretation=plan.interpretation,
            data_cutoff=str(self.dataset["data_cutoff"]),
            metrics=metrics,
            sections=[section],
            sql=[sql],
            assumptions=caveats,
            route=f"{self.provider_name} multi-stage agent · {self.planner.model}",
            metadata={
                "request_id": request_id,
                "pipeline_trace": trace,
                "analysis_plan": plan.model_dump(),
                "presentation": presentation.model_dump(),
                "truncated": output.truncated,
                "row_count": len(output.data),
                "query_latency_ms": output.latency_ms,
                "row_limit": output.row_limit,
                "normalized_sql": output.executed_sql,
                "model": self.planner.model,
                "provider": self.provider_name,
                "policy_version": POLICY.version,
                "prompt_contract": "portfolio-agent/1.0",
                "sql_attempts": sum(item["stage"] == "Validate SQL" for item in trace),
            },
        )

    def _build_governed_result(
        self,
        question: str,
        semantic_plan: SemanticPlan,
        analysis_plan: AnalysisPlan,
        answer: AnswerSpec,
        compiled: Any,
        output: QueryOutput,
        sql: str,
        trace: list[dict[str, Any]],
        request_id: str,
        explanation_mode: str,
        explanation_warning: str | None,
        grounded_answer_plan: dict[str, Any],
        request_budget: dict[str, int],
        composition_cache_hit: bool,
    ) -> AnalysisResult:
        data = output.data
        sections: list[ResultSection]
        metrics: list[Metric]
        if compiled.contract == "rescheduled_par_contribution":
            rescheduled = data[data["schedule"] == "Rescheduled"].iloc[0]
            total_late_loans = int(data["late_loans"].sum())
            total_late_exposure = float(data["late_exposure"].sum())
            chart = pd.concat([
                data[["schedule", "share_late_loans_pct"]]
                .rename(columns={"share_late_loans_pct": "share_pct"})
                .assign(basis="Late loans"),
                data[["schedule", "share_late_exposure_pct"]]
                .rename(columns={"share_late_exposure_pct": "share_pct"})
                .assign(basis="Late exposure"),
            ], ignore_index=True)
            metrics = [
                Metric("Currently late loans", f"{total_late_loans:,}"),
                Metric("Rescheduled late loans", f"{int(rescheduled['late_loans']):,}"),
                Metric("Share · loan count", f"{float(rescheduled['share_late_loans_pct']):.1f}%"),
                Metric("Share · exposure", f"{float(rescheduled['share_late_exposure_pct']):.1f}%"),
                Metric("Rescheduled late exposure", f"KES {float(rescheduled['late_exposure']):,.0f}"),
                Metric("Total late exposure", f"KES {total_late_exposure:,.0f}"),
            ]
            sections = [
                ResultSection(
                    "Contribution by basis", chart, "stacked",
                    x="basis", y=["share_pct"], color="schedule",
                    note="Each bar reconciles to 100%; contribution is not a causal claim.",
                ),
                ResultSection("Underlying governed values", data, "table"),
            ]
            tool = "rescheduled_par_share"
        else:
            if semantic_plan.analysis == AnalysisKind.PAR_TREND:
                latest = data.iloc[-1]
                metrics = [Metric("Active loans", f"{int(latest['active_loans']):,}")]
                for threshold in semantic_plan.thresholds:
                    for suffix, label in (
                        ("loan_pct", "loans"),
                        ("customer_pct", "customers"),
                        ("exposure_pct", "exposure"),
                    ):
                        column = f"par{threshold}_{suffix}"
                        if column in data.columns:
                            metrics.append(
                                Metric(
                                    f"PAR{threshold}+ · {label}",
                                    f"{float(latest[column]):.1f}%",
                                )
                            )
                metrics.append(
                    Metric("Active exposure", f"KES {float(latest['active_exposure']):,.0f}")
                )
            else:
                metrics = [
                    Metric("Groups returned", f"{len(data):,}"),
                    Metric("Active loans", f"{int(data['active_loans'].sum()):,}"),
                    Metric("Active exposure", f"KES {float(data['active_exposure'].sum()):,.0f}"),
                ]
            requested_display = (
                "table"
                if answer.presentation.display in {"table", "kpi"}
                else ("line" if answer.presentation.chart_type == "line" else "bar")
            )
            sections = [ResultSection(
                "Governed PAR result",
                data,
                requested_display,
                x=compiled.presentation.x_column,
                y=compiled.presentation.y_columns,
                note=(
                    "The agent selected this presentation from options validated against the result shape."
                    if requested_display != "table"
                    else "A table was selected from the presentations supported by this result."
                ),
            )]
            tool = "par_trend"

        assumptions = list(dict.fromkeys([
            *analysis_plan.assumptions,
            *compiled.assumptions,
            *answer.caveats,
            "The model selected semantics; the versioned compiler owned all financial formulas.",
            "SQLite executed in read-only mode after static SQL safety validation.",
        ]))
        return AnalysisResult(
            question=question,
            tool=tool,
            title=answer.title or compiled.title,
            takeaway=answer.answer,
            interpretation=semantic_plan.interpretation,
            data_cutoff=str(self.dataset["data_cutoff"]),
            metrics=metrics,
            sections=sections,
            sql=[sql],
            assumptions=assumptions,
            route=(
                f"{self.provider_name} semantic agent · governed metric · "
                f"{getattr(self.planner, 'model', 'configured model')} · "
                f"{'model-composed answer' if 'model_composer' in explanation_mode else 'grounded fallback'}"
            ),
            metadata={
                "request_id": request_id,
                "pipeline_trace": trace,
                "semantic_plan": semantic_plan.model_dump(mode="json"),
                "analysis_plan": analysis_plan.model_dump(mode="json"),
                "selected_route": semantic_plan.route.value,
                "selected_analysis": semantic_plan.analysis.value,
                "semantic_registry_version": POLICY.version,
                "evidence_contract": compiled.contract,
                "compiled_parameters": compiled.params,
                "result_validation": "passed",
                "row_count": len(data),
                "query_latency_ms": output.latency_ms,
                "normalized_sql": output.executed_sql,
                "model": getattr(self.planner, "model", "unknown"),
                "provider": self.provider_name,
                "policy_version": POLICY.version,
                "prompt_contract": "semantic-portfolio-agent/2.0",
                "response_contract_version": RESPONSE_CONTRACT_VERSION,
                "claim_contract_version": CLAIM_CONTRACT_VERSION,
                "validator_version": VALIDATOR_VERSION,
                "verbalizer_prompt_version": VERBALIZER_PROMPT_VERSION,
                "selected_semantic_claim_ids": grounded_answer_plan.get(
                    "required_claim_ids", []
                ),
                "expanded_dependency_fact_ids": sorted({
                    dependency
                    for claim in grounded_answer_plan.get("claims", [])
                    if (
                        claim.get("key")
                        if str(claim.get("key", "")).startswith("claim.")
                        else f"claim.{claim.get('key')}"
                    ) in grounded_answer_plan.get("required_claim_ids", [])
                    for dependency in claim.get("dependency_fact_ids", [])
                }),
                "retry_count": 0,
                "answerability_levels": ["PROVEN_FROM_DATA"],
                "grounded_answer_plan": grounded_answer_plan,
                "explanation_mode": explanation_mode,
                "explanation_warning": explanation_warning,
                "composition_cache_hit": composition_cache_hit,
                "request_budget": request_budget,
            },
        )

    def _clarification_result(
        self,
        question: str,
        plan: AnalysisPlan,
        message: str,
        trace: list[dict[str, Any]],
    ) -> AnalysisResult:
        result = self._error_result(question, message)
        result.title = "Clarification needed"
        result.interpretation = plan.interpretation
        result.route = f"{self.provider_name} planning stage · {self.planner.model}"
        result.metadata = {"pipeline_trace": trace, "analysis_plan": plan.model_dump()}
        return result

    def _error_result(self, question: str, message: str) -> AnalysisResult:
        return AnalysisResult(
            question=question,
            tool="unsupported",
            title="I could not answer that safely",
            takeaway=message,
            interpretation="No supported SQL-backed analysis completed.",
            data_cutoff=str(self.dataset.get("data_cutoff", "unknown")),
            assumptions=["No database result was fabricated."],
            route="No analysis completed",
            error=message,
        )
