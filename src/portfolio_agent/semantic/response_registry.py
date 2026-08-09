from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from portfolio_agent.models import (
    AnalysisKind,
    AnswerTarget,
    AnswerabilityLevel,
    SemanticPlan,
    SubIntent,
)


class GroundedAnswerType(str, Enum):
    TREND = "trend"
    COMPARISON = "comparison"
    CONTRIBUTION = "contribution"
    DIRECT_CLAIM = "direct_claim"
    MULTI_EVIDENCE = "multi_evidence"
    AD_HOC = "ad_hoc"


@dataclass(frozen=True, slots=True)
class ResponseCapability:
    sub_intent: SubIntent
    answer_target: AnswerTarget
    answer_type: GroundedAnswerType
    expected_level: AnswerabilityLevel | None = None
    required_supporting_targets: tuple[AnswerTarget, ...] = ()
    optional_supporting_targets: tuple[AnswerTarget, ...] = ()
    presentation_options: tuple[str, ...] = ("table",)


class SemanticFocusError(ValueError):
    pass


CAPABILITIES: dict[AnalysisKind, tuple[ResponseCapability, ...]] = {
    AnalysisKind.PAR_TREND: (
        ResponseCapability(
            SubIntent.HISTORICAL_TREND,
            AnswerTarget.REQUESTED_SERIES_TREND,
            GroundedAnswerType.TREND,
            presentation_options=("line_chart", "table", "summary"),
        ),
    ),
    AnalysisKind.PAR_COMPARISON: (
        ResponseCapability(
            SubIntent.CURRENT_COMPARISON,
            AnswerTarget.CURRENT_PAR_COMPARISON,
            GroundedAnswerType.COMPARISON,
            presentation_options=("bar_chart", "table", "summary"),
        ),
    ),
    AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION: (
        ResponseCapability(
            SubIntent.RESCHEDULED_PAR_CONTRIBUTION,
            AnswerTarget.RESCHEDULED_PAR_CONTRIBUTION,
            GroundedAnswerType.CONTRIBUTION,
            presentation_options=("stacked_bar", "table", "summary"),
        ),
    ),
    AnalysisKind.PAR_DRIVER: (
        ResponseCapability(
            SubIntent.DRIVER_ATTRIBUTION,
            AnswerTarget.RECONCILED_DRIVER_CONTRIBUTIONS,
            GroundedAnswerType.MULTI_EVIDENCE,
            AnswerabilityLevel.PROVEN_FROM_DATA,
            presentation_options=("bar_chart", "table", "summary"),
        ),
    ),
    AnalysisKind.RESCHEDULE_LATENESS: (
        ResponseCapability(
            SubIntent.PAR_INCLUSION,
            AnswerTarget.RESCHEDULED_LOANS_IN_PAR,
            GroundedAnswerType.DIRECT_CLAIM,
            AnswerabilityLevel.PROVEN_FROM_DATA,
            required_supporting_targets=(AnswerTarget.DAYS_LATE_SCHEDULE_PROVENANCE,),
            optional_supporting_targets=(AnswerTarget.OBSERVED_SCHEDULE_ALIGNMENT,),
            presentation_options=("kpi", "table", "summary"),
        ),
        ResponseCapability(
            SubIntent.SCHEDULE_ALIGNMENT,
            AnswerTarget.OBSERVED_SCHEDULE_ALIGNMENT,
            GroundedAnswerType.DIRECT_CLAIM,
            AnswerabilityLevel.INFERRED_FROM_DATA,
            required_supporting_targets=(AnswerTarget.DAYS_LATE_SCHEDULE_PROVENANCE,),
            presentation_options=("kpi", "table", "summary"),
        ),
        ResponseCapability(
            SubIntent.DAYS_LATE_SCHEDULE_PROVENANCE,
            AnswerTarget.DAYS_LATE_SCHEDULE_PROVENANCE,
            GroundedAnswerType.DIRECT_CLAIM,
            AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
            optional_supporting_targets=(AnswerTarget.OBSERVED_SCHEDULE_ALIGNMENT,),
            presentation_options=("kpi", "table", "summary"),
        ),
    ),
    AnalysisKind.RESCHEDULE_PERFORMANCE: (
        ResponseCapability(
            SubIntent.COHORT_PERFORMANCE,
            AnswerTarget.RESCHEDULED_PERFORMANCE,
            GroundedAnswerType.MULTI_EVIDENCE,
            AnswerabilityLevel.PROVEN_FROM_DATA,
            presentation_options=("line_chart", "bar_chart", "table", "summary"),
        ),
    ),
    AnalysisKind.GENERIC: (
        ResponseCapability(
            SubIntent.AD_HOC_QUERY,
            AnswerTarget.AD_HOC_RESULT,
            GroundedAnswerType.AD_HOC,
        ),
    ),
}


class ResponseCapabilityRegistry:
    """Validates analysis/focus combinations and derives response behavior."""

    def normalize(self, plan: SemanticPlan) -> SemanticPlan:
        options = CAPABILITIES.get(plan.analysis)
        if not options:
            raise SemanticFocusError(
                f"No response capabilities are registered for {plan.analysis.value}."
            )

        candidates = list(options)
        if plan.sub_intent is not None:
            candidates = [item for item in candidates if item.sub_intent == plan.sub_intent]
        if plan.answer_target is not None:
            candidates = [item for item in candidates if item.answer_target == plan.answer_target]

        if len(candidates) != 1:
            allowed = ", ".join(
                f"{item.sub_intent.value}/{item.answer_target.value}" for item in options
            )
            supplied = (
                f"sub_intent={getattr(plan.sub_intent, 'value', None)}, "
                f"answer_target={getattr(plan.answer_target, 'value', None)}"
            )
            raise SemanticFocusError(
                f"Invalid or ambiguous response focus for analysis {plan.analysis.value}: "
                f"{supplied}. Allowed combinations: {allowed}."
            )

        selected = candidates[0]
        return plan.model_copy(update={
            "sub_intent": selected.sub_intent,
            "answer_target": selected.answer_target,
        })

    def capability(self, plan: SemanticPlan) -> ResponseCapability:
        normalized = self.normalize(plan)
        return next(
            item
            for item in CAPABILITIES[normalized.analysis]
            if item.sub_intent == normalized.sub_intent
            and item.answer_target == normalized.answer_target
        )


RESPONSE_CAPABILITIES = ResponseCapabilityRegistry()
