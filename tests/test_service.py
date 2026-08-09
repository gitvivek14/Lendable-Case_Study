from __future__ import annotations

from portfolio_agent.gemini import GeminiPlanner
from portfolio_agent.models import AnswerTarget, SemanticPlan
from portfolio_agent.response.models import SupportedStatement, VerbalizedResponse
from portfolio_agent.service import PortfolioAgent


class BrokenSemanticPlanner:
    available = True
    status_label = "Broken semantic provider"
    provider_name = "Test provider"
    model = "test-model"
    api_key = ""

    def plan_semantics(self, question, data_cutoff):
        raise RuntimeError("simulated API outage")


class SecretFailingPlanner(BrokenSemanticPlanner):
    api_key = "secret-provider-key-value"

    def plan_semantics(self, question, data_cutoff):
        raise RuntimeError(f"authentication failed for key={self.api_key}")


class ClarifyingPlanner(BrokenSemanticPlanner):
    def plan_semantics(self, question, data_cutoff):
        return SemanticPlan(
            route="ad_hoc_sql",
            analysis="generic",
            interpretation="The requested basis is materially ambiguous.",
            time_scope={"type": "current"},
            needs_clarification=True,
            clarification_question="Should this comparison use loan count or outstanding exposure?",
        )


class ExplanationFailingPlanner(BrokenSemanticPlanner):
    def plan_semantics(self, question, data_cutoff):
        return SemanticPlan(
            route="governed_metric",
            analysis="par_trend",
            interpretation="Show the governed PAR trend.",
            metric="par",
            time_scope={"type": "history"},
        )

    def explain_evidence(self, question, semantic_plan, evidence):
        raise RuntimeError("simulated explanation failure")


class FocusRepairPlanner(BrokenSemanticPlanner):
    def __init__(self):
        self.repair_calls = 0

    def plan_semantics(self, question, data_cutoff):
        return SemanticPlan(
            route="governed_metric",
            analysis="par_trend",
            sub_intent="historical_trend",
            answer_target="days_late_schedule_provenance",
            interpretation="Show the PAR trend.",
            metric="par",
            time_scope={"type": "history"},
        )

    def repair_semantic_plan(self, question, data_cutoff, previous, feedback):
        self.repair_calls += 1
        return previous.model_copy(
            update={"answer_target": AnswerTarget.REQUESTED_SERIES_TREND}
        )


class ComposingPlanner(ExplanationFailingPlanner):
    def __init__(self):
        self.verbalize_calls = 0

    def verbalize_answer(self, question, semantic_plan, answer_plan):
        self.verbalize_calls += 1
        return VerbalizedResponse(
            title="Agent-composed PAR comparison",
            summary=SupportedStatement(
                text="The requested PAR series have different verified movements over the comparison window.",
                supported_by=list(answer_plan.required_claim_ids),
            ),
            presentation_recommendation="line_chart",
        )


class InvalidComposingPlanner(ComposingPlanner):
    def __init__(self):
        super().__init__()
        self.repair_calls = 0

    def verbalize_answer(self, question, semantic_plan, answer_plan):
        self.verbalize_calls += 1
        return VerbalizedResponse(
            title="Invalid composition",
            summary=SupportedStatement(
                text="The unsupported result is 999.99%.",
                supported_by=list(answer_plan.required_claim_ids),
            ),
            presentation_recommendation="line_chart",
        )

    def repair_verbalization(self, question, semantic_plan, answer_plan, previous, feedback):
        self.repair_calls += 1
        return previous


class DownwardTrendPlanner(ComposingPlanner):
    def plan_semantics(self, question, data_cutoff):
        return SemanticPlan(
            route="governed_metric",
            analysis="par_trend",
            interpretation="Compare PAR60 exposure over the documented window.",
            metric="par",
            thresholds=[60],
            thresholds_explicit=True,
            bases=["exposure"],
            bases_explicit=True,
            comparison_months=12,
            time_scope={"type": "history"},
        )

    def verbalize_answer(self, question, semantic_plan, answer_plan):
        self.verbalize_calls += 1
        return VerbalizedResponse(
            title="PAR60 exposure trend",
            summary=SupportedStatement(
                text=(
                    "Over the 12-month comparison period, PAR60+ Exposure decreased by "
                    "0.77 percentage points from 10.60% to 9.83%."
                ),
                supported_by=list(answer_plan.required_claim_ids),
            ),
            presentation_recommendation="line_chart",
        )


def test_ai_chat_does_not_fallback_when_provider_is_unavailable(project_root) -> None:
    agent = PortfolioAgent(project_root=project_root, planner=GeminiPlanner(api_key=""))
    result = agent.answer("Is PAR going up?")
    assert result.tool == "unsupported"
    assert result.route == "AI investigation unavailable"
    assert result.error
    assert result.metadata["failure_type"] == "configuration"


def test_verified_report_is_explicit_and_separate(project_root) -> None:
    agent = PortfolioAgent(project_root=project_root, planner=GeminiPlanner(api_key=""))
    result = agent.verified_report("How much of PAR is driven by rescheduled loans?")
    assert result.error is None
    assert result.tool == "rescheduled_par_share"
    assert result.metadata["verified_report"] is True


def test_provider_failure_never_switches_to_local_report(project_root) -> None:
    result = PortfolioAgent(project_root=project_root, planner=BrokenSemanticPlanner()).answer(
        "How much of PAR is driven by rescheduled loans?"
    )
    assert result.error
    assert result.tool == "unsupported"
    assert result.route == "Test provider planning failed"
    assert result.metadata["retryable"] is True
    assert result.metadata["error_category"] == "SEMANTIC_PLAN_ERROR"
    assert "simulated API outage" in result.metadata["pipeline_error"]
    assert not result.metadata.get("verified_report")


def test_pipeline_error_redacts_configured_key(project_root) -> None:
    result = PortfolioAgent(project_root=project_root, planner=SecretFailingPlanner()).answer(
        "Is PAR going up?"
    )
    diagnostic = result.metadata["pipeline_error"]
    assert "secret-provider-key-value" not in diagnostic
    assert "[REDACTED" in diagnostic


def test_simple_governed_answer_does_not_depend_on_model_explanation(project_root) -> None:
    result = PortfolioAgent(project_root=project_root, planner=ExplanationFailingPlanner()).answer(
        "Is PAR going up?"
    )
    assert result.error is None
    assert result.metadata["explanation_mode"] == "grounded_answer_plan_renderer"
    assert "Verified snapshot (2025-12-01)" in result.takeaway
    assert result.metadata["explanation_warning"] is None


def test_ambiguous_semantics_return_clarification_without_sql(project_root) -> None:
    result = PortfolioAgent(project_root=project_root, planner=ClarifyingPlanner()).answer(
        "Compare the portfolio"
    )
    assert result.title == "Clarification needed"
    assert "loan count or outstanding exposure" in result.takeaway
    assert result.sql == []


def test_invalid_cross_analysis_focus_gets_one_semantic_repair(project_root) -> None:
    planner = FocusRepairPlanner()
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Show the PAR trend"
    )
    assert result.error is None
    assert planner.repair_calls == 1
    assert result.metadata["semantic_plan"]["answer_target"] == "requested_series_trend"
    assert any(
        item["stage"] == "Repair semantic focus"
        for item in result.metadata["pipeline_trace"]
    )


def test_failure_does_not_fabricate_unknown_answer(project_root) -> None:
    result = PortfolioAgent(project_root=project_root, planner=BrokenSemanticPlanner()).answer(
        "Which customers will default next month?"
    )
    assert result.error
    assert result.sections == []
    assert result.assumptions == ["No database result was fabricated."]


def test_governed_answer_is_model_composed_and_cached(project_root) -> None:
    planner = ComposingPlanner()
    agent = PortfolioAgent(project_root=project_root, planner=planner)

    first = agent.answer("Compare the PAR trends")
    second = agent.answer("Compare the PAR trends")

    assert first.error is None
    assert first.metadata["explanation_mode"] == "structured_model_composer"
    assert first.takeaway.startswith("The requested PAR series")
    assert first.metadata["request_budget"]["model_calls"] == 2
    assert first.metadata["request_budget"]["tool_calls"] == 1
    assert second.metadata["explanation_mode"] == "cached_structured_model_composer"
    assert second.metadata["composition_cache_hit"] is True
    assert planner.verbalize_calls == 1


def test_invalid_model_composition_repairs_once_then_falls_back(project_root) -> None:
    planner = InvalidComposingPlanner()
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Compare the PAR trends"
    )

    assert result.error is None
    assert result.metadata["explanation_mode"] == "grounded_answer_plan_fallback"
    assert result.metadata["explanation_warning"]
    assert "UNSUPPORTED_NUMBER" in result.metadata["explanation_warning"]
    assert planner.verbalize_calls == 1
    assert planner.repair_calls == 1
    assert "Verified snapshot" in result.takeaway


def test_service_accepts_direction_aware_change_and_claim_scoped_window(project_root) -> None:
    planner = DownwardTrendPlanner()
    result = PortfolioAgent(project_root=project_root, planner=planner).answer(
        "Compare PAR60 exposure over 12 months"
    )

    assert result.error is None
    assert result.metadata["explanation_mode"] == "structured_model_composer"
    assert "decreased by 0.77 percentage points" in result.takeaway
    assert result.metadata["composition_cache_hit"] is False
    assert "comparison.window" in result.metadata["expanded_dependency_fact_ids"]
    assert any(
        item.startswith("trend.comparison.par60_exposure")
        for item in result.metadata["expanded_dependency_fact_ids"]
    )
