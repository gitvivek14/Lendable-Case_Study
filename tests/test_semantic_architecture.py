from __future__ import annotations

import pytest

from portfolio_agent.models import (
    AnalysisKind,
    AnswerSpec,
    GroundedResponse,
    PresentationSpec,
    ResultReview,
    SQLDraft,
    SQLReview,
    SemanticPlan,
)
from portfolio_agent.semantic import SemanticCompiler, SemanticRouter
from portfolio_agent.service import PipelineError, PortfolioAgent


class FakeSemanticPlanner:
    available = True
    status_label = "Fake semantic planner"
    provider_name = "Test provider"
    model = "test-model"
    api_key = ""

    def __init__(self, plan: SemanticPlan):
        self.plan = plan
        self.semantic_calls = 0
        self.ad_hoc_calls = 0
        self.sql_review_calls = 0
        self.explain_calls = 0

    def plan_semantics(self, question, data_cutoff):
        self.semantic_calls += 1
        return self.plan

    def explain_evidence(self, question, semantic_plan, evidence):
        self.explain_calls += 1
        answers = {
            AnalysisKind.PAR_TREND: (
                "As of 2025-12-01, loan-count PAR0+/PAR30+/PAR60+ are 65.0%, 50.0%, and 25.0%; "
                "exposure PAR0+/PAR30+/PAR60+ are 59.8%, 32.6%, and 9.8%. The history is volatile."
            ),
            AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION: (
                "Rescheduled loans contribute 48.7% of currently late loans and 71.8% of late exposure. "
                "This is an observed contribution, not a causal claim."
            ),
            AnalysisKind.PAR_DRIVER: (
                "The verified segment contribution changes are associated with the observed portfolio PAR movement; "
                "they do not establish causality."
            ),
            AnalysisKind.RESCHEDULE_LATENESS: (
                "Late active rescheduled loans are included in PAR. Due patterns appear to align with revised terms, "
                "but the exact stored days_late calculation cannot be reconstructed from the available schedule provenance."
            ),
            AnalysisKind.RESCHEDULE_PERFORMANCE: (
                "The verified cohorts have different observed resolved outcomes and month-on-book behavior; this does not prove causality."
            ),
        }
        return AnswerSpec(
            title="Verified semantic analysis",
            answer=answers[semantic_plan.analysis],
            presentation=PresentationSpec(display="table"),
        )

    def generate_ad_hoc_sql(self, question, semantic_plan, data_cutoff):
        self.ad_hoc_calls += 1
        return SQLDraft(
            sql=(
                "SELECT product_type, ROUND(AVG(monthly_rate), 4) AS average_monthly_rate "
                "FROM loans GROUP BY product_type ORDER BY product_type"
            )
        )

    def review_sql(self, question, plan, sql):
        self.sql_review_calls += 1
        return SQLReview(approved=True)

    def revise_sql(self, question, plan, sql, feedback):
        return SQLDraft(sql=sql)

    def review_and_compose(self, question, plan, sql, data, truncated):
        return GroundedResponse(
            review=ResultReview(approved=True),
            answer=AnswerSpec(
                title="Average rate by product",
                answer="The result reports average monthly rate by product from the executed SQL.",
                presentation=PresentationSpec(
                    display="chart",
                    chart_type="bar",
                    x_column="product_type",
                    y_columns=["average_monthly_rate"],
                ),
            ),
        )

    def repair_presentation(self, answer, available_columns, feedback):
        return PresentationSpec(display="table")

    def repair_answer(self, question, plan, sql, data, previous, feedback):
        return previous


class DateOmittingPlanner(FakeSemanticPlanner):
    def explain_evidence(self, question, semantic_plan, evidence):
        self.explain_calls += 1
        return AnswerSpec(
            title="PAR30 trend",
            answer="PAR30 moves across the observed period.",
            presentation=PresentationSpec(display="table"),
        )


def plan(analysis: str, route: str, **updates) -> SemanticPlan:
    focus = {
        "par_trend": ("historical_trend", "requested_series_trend"),
        "par_comparison": ("current_comparison", "current_par_comparison"),
        "rescheduled_par_contribution": (
            "rescheduled_par_contribution", "rescheduled_par_contribution"
        ),
        "par_driver": ("driver_attribution", "reconciled_driver_contributions"),
        "reschedule_lateness": (
            "par_inclusion", "late_rescheduled_loans_are_included_in_par"
        ),
        "reschedule_performance": (
            "cohort_performance", "observed_reschedule_performance_difference"
        ),
        "generic": ("ad_hoc_query", "ad_hoc_result"),
    }[analysis]
    values = {
        "analysis": analysis,
        "route": route,
        "sub_intent": focus[0],
        "answer_target": focus[1],
        "interpretation": f"Test {analysis}",
        "time_scope": {"type": "current"},
    }
    values.update(updates)
    return SemanticPlan(**values)


def test_governed_compiler_matches_golden_par_values(database) -> None:
    semantic = SemanticRouter().normalize(plan(
        "par_trend",
        "governed_metric",
        metric="par",
        thresholds=[0, 30, 60],
        bases=["loan_count", "exposure"],
        dimensions=["record_date"],
        time_scope={"type": "history"},
    ))
    compiled = SemanticCompiler().compile(semantic, "2025-12-01")
    output = database.query(compiled.sql, compiled.params)
    compiled.validate_result(output.data)
    latest = output.data.iloc[-1]
    assert int(latest["active_loans"]) == 60
    assert latest["par0_loan_pct"] == 65.0
    assert latest["par30_loan_pct"] == 50.0
    assert latest["par60_loan_pct"] == 25.0
    assert latest["par0_exposure_pct"] == 59.75
    assert latest["par30_exposure_pct"] == 32.64
    assert latest["par60_exposure_pct"] == 9.83


def test_q1_uses_governed_lane_without_model_sql(project_root) -> None:
    planner = FakeSemanticPlanner(plan("par_trend", "governed_metric"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer("Is PAR increasing?")
    assert result.error is None
    assert planner.semantic_calls == 1
    assert planner.ad_hoc_calls == 0
    assert planner.sql_review_calls == 0
    assert result.metadata["selected_route"] == "governed_metric"
    assert result.metadata["evidence_contract"] == "par_metric"
    assert result.metadata["retry_count"] == 0


def test_q4_contract_always_returns_count_and_exposure(project_root) -> None:
    planner = FakeSemanticPlanner(plan("rescheduled_par_contribution", "governed_metric"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "How much PAR is driven by rescheduled loans?"
    )
    assert result.error is None
    underlying = result.sections[1].data
    rescheduled = underlying[underlying["schedule"] == "Rescheduled"].iloc[0]
    assert int(rescheduled["late_loans"]) == 19
    assert underlying["late_loans"].sum() == 39
    assert float(rescheduled["late_exposure"]) == 999_885
    assert float(underlying["late_exposure"].sum()) == 1_392_660
    assert float(rescheduled["share_late_loans_pct"]) == 48.72
    assert float(rescheduled["share_late_exposure_pct"]) == 71.8
    assert planner.ad_hoc_calls == 0


def test_q3_uses_isolated_trusted_contract_and_answerability(project_root) -> None:
    planner = FakeSemanticPlanner(plan("reschedule_lateness", "trusted_analysis"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Does PAR include lateness from rescheduled loans?"
    )
    assert result.error is None
    assert planner.ad_hoc_calls == 0
    assert result.metadata["evidence_contract"] == "reschedule_lateness"
    assert result.metadata["explanation_mode"] == "grounded_answer_plan_renderer"
    assert planner.explain_calls == 0
    assert set(result.metadata["answerability_levels"]) == {
        "PROVEN_FROM_DATA",
        "INFERRED_FROM_DATA",
        "NOT_ANSWERABLE_FROM_AVAILABLE_DATA",
    }
    assert len(result.sql) == 3
    assert "**What the data shows:**" in result.takeaway
    assert "**Supporting inference:**" in result.takeaway
    assert "**Data limitation:**" in result.takeaway
    assert "24 rescheduled loans are currently active and 19 are late" in result.takeaway


def test_router_corrects_wrong_model_lane_for_known_analysis() -> None:
    normalized = SemanticRouter().normalize(
        plan("rescheduled_par_contribution", "trusted_analysis")
    )
    assert normalized.route.value == "governed_metric"
    assert normalized.bases[0].value == "loan_count"
    assert {basis.value for basis in normalized.bases} == {"loan_count", "exposure"}


def test_explicit_par_threshold_and_basis_are_preserved(database) -> None:
    semantic = SemanticRouter().normalize(plan(
        "par_trend",
        "governed_metric",
        metric="par",
        thresholds=[30],
        thresholds_explicit=True,
        bases=["loan_count"],
        bases_explicit=True,
        dimensions=["record_date"],
        filters={"product_type": "Agricultural"},
        time_scope={"type": "history"},
    ))
    assert semantic.thresholds == [30]
    assert [basis.value for basis in semantic.bases] == ["loan_count"]
    compiled = SemanticCompiler().compile(semantic, "2025-12-01")
    output = database.query(compiled.sql, compiled.params)
    assert "par30_loan_pct" in output.data.columns
    assert "par0_loan_pct" not in output.data.columns
    assert "par30_exposure_pct" not in output.data.columns
    assert compiled.params["product_type"] == "Agricultural"


def test_governed_renderer_injects_date_and_requested_metric(project_root) -> None:
    planner = DateOmittingPlanner(plan(
        "par_trend",
        "governed_metric",
        metric="par",
        thresholds=[30],
        thresholds_explicit=True,
        bases=["loan_count", "exposure"],
        bases_explicit=True,
        time_scope={"type": "history"},
    ))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Show only the PAR30 trend."
    )
    assert result.error is None
    assert "**Verified snapshot (2025-12-01):**" in result.takeaway
    assert "PAR30+ is 50.0% by loan count and 32.6% by exposure" in result.takeaway
    assert result.metadata["explanation_mode"] == "grounded_answer_plan_renderer"
    labels = {metric.label for metric in result.metrics}
    assert "PAR30+ · loans" in labels
    assert "PAR30+ · exposure" in labels
    assert "PAR0+ · loans" not in labels
    assert "PAR60+ · loans" not in labels


@pytest.mark.parametrize(
    ("analysis", "question", "contract"),
    [
        ("par_driver", "What is driving PAR up?", "par_driver"),
        ("reschedule_performance", "Do rescheduled loans perform differently?", "reschedule_performance"),
    ],
)
def test_remaining_required_investigations_use_trusted_lane(
    project_root, analysis, question, contract
) -> None:
    planner = FakeSemanticPlanner(plan(analysis, "trusted_analysis"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(question)
    assert result.error is None
    assert planner.ad_hoc_calls == 0
    assert result.metadata["selected_route"] == "trusted_analysis"
    assert result.metadata["evidence_contract"] == contract
    assert result.metadata["result_validation"] == "passed"


def test_driver_response_contract_contains_requested_assignment_evidence(project_root) -> None:
    planner = FakeSemanticPlanner(plan("par_driver", "trusted_analysis"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "What is driving PAR?"
    )
    facts = {
        item["fact_id"]: item["text"]
        for item in result.metadata["grounded_answer_plan"]["facts"]
    }
    assert "driver.portfolio_movement" in facts
    assert "driver.top_originator" in facts
    assert "driver.branch_kenya" in facts
    assert "56.9%" in facts["driver.branch_kenya"]
    assert "86.7%" in facts["driver.branch_kenya"]
    assert "57.32%" in facts["driver.portfolio_movement"]
    assert "59.75%" in facts["driver.portfolio_movement"]
    assert "+2.43 percentage points" in facts["driver.portfolio_movement"]
    assert "+2.50 percentage points" not in facts["driver.portfolio_movement"]
    assert "driver.rescheduled_mix" in facts
    assert "Active portfolio excludes" not in result.takeaway


def test_unrelated_ad_hoc_sql_never_gets_q3_alias_contract(project_root) -> None:
    planner = FakeSemanticPlanner(plan("generic", "ad_hoc_sql"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "What is average monthly interest rate by product?"
    )
    assert result.error is None
    assert result.metadata["selected_route"] == "ad_hoc_sql"
    assert planner.ad_hoc_calls == 1
    assert "active_rescheduled_loans" not in result.sql[0]


def test_q3_claims_have_structural_keys_and_values(project_root) -> None:
    planner = FakeSemanticPlanner(plan("reschedule_lateness", "trusted_analysis"))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Does PAR include lateness from rescheduled loans?"
    )
    claims = {claim["key"]: claim for claim in result.metadata["answerability_claims"]}
    assert claims["late_rescheduled_loans_are_included_in_par"]["value"] == {
        "included": True,
        "active_rescheduled_loans": 24,
        "late_active_rescheduled_loans": 19,
    }
    assert claims["observed_schedule_alignment"]["level"] == "INFERRED_FROM_DATA"
    assert claims["days_late_schedule_provenance"]["value"] is None


def test_q3_provenance_question_leads_with_no_and_omits_inclusion(project_root) -> None:
    planner = FakeSemanticPlanner(plan(
        "reschedule_lateness",
        "trusted_analysis",
        sub_intent="days_late_schedule_provenance",
        answer_target="days_late_schedule_provenance",
    ))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Can the database prove which schedule was used to calculate days_late?"
    )
    assert result.error is None
    assert result.metadata["primary_claim_key"] == "days_late_schedule_provenance"
    assert result.takeaway.startswith("**Direct answer:** No.")
    assert "24 rescheduled loans are currently active" not in result.takeaway


def test_q3_alignment_question_leads_with_inference(project_root) -> None:
    planner = FakeSemanticPlanner(plan(
        "reschedule_lateness",
        "trusted_analysis",
        sub_intent="schedule_alignment",
        answer_target="observed_schedule_alignment",
    ))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Do cumulative dues align with original or revised terms?"
    )
    assert result.error is None
    assert result.metadata["primary_claim_key"] == "observed_schedule_alignment"
    assert result.takeaway.startswith("**Supporting inference:**")
    assert "**Data limitation:**" in result.takeaway


def test_par30_par60_trend_language_comes_from_trend_facts(project_root) -> None:
    planner = FakeSemanticPlanner(plan(
        "par_trend",
        "governed_metric",
        metric="par",
        thresholds=[30, 60],
        thresholds_explicit=True,
        bases=["exposure"],
        bases_explicit=True,
        time_scope={"type": "history"},
    ))
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Show PAR30 and PAR60 exposure trends."
    )
    assert result.error is None
    lower = result.takeaway.lower()
    assert "with fluctuations and interim reversals" in lower
    assert "steadily" not in lower
    assert "continuously" not in lower
    assert "consistently" not in lower
    grounded = result.metadata["grounded_answer_plan"]
    full = {item["metric"]: item for item in grounded["full_history_trends"]}
    comparison = {item["metric"]: item for item in grounded["comparison_trends"]}
    assert full["PAR30+ Exposure"]["shape"] == "FLUCTUATING_NET_UP"
    assert full["PAR60+ Exposure"]["shape"] == "FLUCTUATING_NET_UP"
    assert comparison["PAR30+ Exposure"]["overall_direction"] == "UP"
    assert comparison["PAR60+ Exposure"]["overall_direction"] == "DOWN"
