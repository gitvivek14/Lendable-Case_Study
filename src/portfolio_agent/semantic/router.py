from __future__ import annotations

from portfolio_agent.models import (
    AnalysisKind,
    AnalysisPlan,
    AnalysisRoute,
    ExecutionMode,
    MetricBasis,
    SemanticDimension,
    SemanticPlan,
    TimeScope,
    TimeScopeType,
)

from .response_registry import RESPONSE_CAPABILITIES


class SemanticRouter:
    """Normalizes a provider plan into one of the three supported execution lanes."""

    GOVERNED = {
        AnalysisKind.PAR_TREND,
        AnalysisKind.PAR_COMPARISON,
        AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION,
    }
    TRUSTED = {
        AnalysisKind.PAR_DRIVER,
        AnalysisKind.RESCHEDULE_LATENESS,
        AnalysisKind.RESCHEDULE_PERFORMANCE,
    }

    def normalize(self, plan: SemanticPlan) -> SemanticPlan:
        updates: dict[str, object] = {}
        assumptions = list(plan.assumptions)
        defaults = list(plan.defaults_applied)
        if plan.analysis in self.GOVERNED:
            expected_route = AnalysisRoute.GOVERNED_METRIC
            expected_mode = ExecutionMode.DIRECT
        elif plan.analysis in self.TRUSTED:
            expected_route = AnalysisRoute.TRUSTED_ANALYSIS
            expected_mode = ExecutionMode.INVESTIGATIVE
        else:
            expected_route = AnalysisRoute.AD_HOC_SQL
            expected_mode = ExecutionMode.AD_HOC
        if plan.route != expected_route:
            updates["route"] = expected_route
            assumptions.append(
                f"Route normalized from {plan.route.value} to {expected_route.value} "
                f"for analysis {plan.analysis.value}."
            )
        if plan.mode != expected_mode:
            updates["mode"] = expected_mode

        if plan.analysis == AnalysisKind.PAR_TREND:
            if not plan.thresholds_explicit:
                defaults.append("PAR trend includes PAR0+, PAR30+, and PAR60+ when thresholds are unspecified.")
            if not plan.bases_explicit:
                defaults.append("PAR trend includes loan-count and exposure bases when basis is unspecified.")
            if plan.comparison_months == 12:
                defaults.append("Trend comparison uses the latest reporting month versus 12 months earlier.")
            updates.update({
                "metric": "par",
                "thresholds": (
                    plan.thresholds if plan.thresholds_explicit else [0, 30, 60]
                ),
                "bases": (
                    plan.bases
                    if plan.bases_explicit
                    else [MetricBasis.LOAN_COUNT, MetricBasis.EXPOSURE]
                ),
                "dimensions": list(dict.fromkeys([
                    SemanticDimension.RECORD_DATE,
                    *plan.dimensions,
                ])),
                "time_scope": (
                    plan.time_scope
                    if plan.time_scope.type in {TimeScopeType.EXPLICIT_RANGE, TimeScopeType.TRAILING_MONTHS}
                    else TimeScope(type=TimeScopeType.HISTORY, start=plan.time_scope.start, end=plan.time_scope.end)
                ),
                "presentation": "line",
            })
        elif plan.analysis == AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION:
            updates.update({
                "metric": "par",
                "thresholds": [0],
                "bases": [MetricBasis.LOAN_COUNT, MetricBasis.EXPOSURE],
                "dimensions": [SemanticDimension.RESCHEDULED],
                "time_scope": TimeScope(
                    type=TimeScopeType.CURRENT,
                    end=plan.time_scope.end,
                ),
                "presentation": "stacked_bar",
            })
        elif plan.analysis == AnalysisKind.PAR_COMPARISON:
            updates.update({
                "metric": "par",
                "thresholds": plan.thresholds or [0],
                "bases": plan.bases or [MetricBasis.EXPOSURE],
                "time_scope": plan.time_scope,
                "presentation": "bar",
            })
        elif plan.analysis in self.TRUSTED:
            updates["presentation"] = "table"
        elif plan.analysis == AnalysisKind.GENERIC:
            updates.update({"route": AnalysisRoute.AD_HOC_SQL, "metric": "generic"})

        updates["assumptions"] = list(dict.fromkeys(assumptions))
        updates["defaults_applied"] = list(dict.fromkeys(defaults))
        normalized = plan.model_copy(update=updates)
        return RESPONSE_CAPABILITIES.normalize(normalized)

    @staticmethod
    def to_analysis_plan(plan: SemanticPlan, data_cutoff: str) -> AnalysisPlan:
        shape = {
            "line": "time_series",
            "bar": "category_comparison",
            "stacked_bar": "category_comparison",
            "kpi": "single_value",
            "table": "detail_rows",
            "auto": "detail_rows",
        }[plan.presentation]
        return AnalysisPlan(
            interpretation=plan.interpretation,
            metrics=[
                plan.metric,
                *[f"PAR{threshold}+" for threshold in plan.thresholds],
                *[basis.value for basis in plan.bases],
            ],
            dimensions=[item.value for item in plan.dimensions],
            filters=[
                f"{key}={value}"
                for key, value in plan.filters.model_dump().items()
                if value is not None
            ],
            time_window=(
                f"{plan.time_scope.type.value}; data through "
                f"{plan.time_scope.end or data_cutoff}"
            ),
            grain=", ".join(item.value for item in plan.dimensions) or "portfolio",
            assumptions=plan.assumptions,
            expected_shape=shape,
            needs_clarification=plan.needs_clarification,
            clarification_question=plan.clarification_question,
        )
