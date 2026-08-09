from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from portfolio_agent.analytics import TrendDirection, TrendShape, analyze_trend
from portfolio_agent.evidence import CLAIM_RESOLVER
from portfolio_agent.models import (
    AnswerTarget,
    AnswerabilityLevel,
    ClaimType,
    EvidenceClaim,
    SemanticPlan,
)
from portfolio_agent.response import build_claim_answer_plan, render_grounded_answer
from portfolio_agent.response.models import (
    GroundedAnswerPlan,
    GroundedFact,
    SupportedStatement,
    VerbalizedResponse,
)
from portfolio_agent.response.validator import (
    VerbalizationValidationError,
    validate_verbalized_response,
)
from portfolio_agent.semantic.response_registry import GroundedAnswerType
from portfolio_agent.semantic import RESPONSE_CAPABILITIES, SemanticFocusError, SemanticRouter


def semantic_plan(**updates) -> SemanticPlan:
    values = {
        "route": "trusted_analysis",
        "analysis": "reschedule_lateness",
        "sub_intent": "par_inclusion",
        "answer_target": "late_rescheduled_loans_are_included_in_par",
        "interpretation": "Resolve the requested reschedule-lateness claim.",
        "time_scope": {"type": "current"},
    }
    values.update(updates)
    return SemanticPlan(**values)


def q3_claims() -> list[EvidenceClaim]:
    return [
        EvidenceClaim(
            key="late_rescheduled_loans_are_included_in_par",
            level=AnswerabilityLevel.PROVEN_FROM_DATA,
            claim="Yes. Late active rescheduled loans are included in PAR.",
            value=True,
        ),
        EvidenceClaim(
            key="observed_schedule_alignment",
            level=AnswerabilityLevel.INFERRED_FROM_DATA,
            claim="Observed due patterns suggest revised-term alignment.",
            value="revised",
        ),
        EvidenceClaim(
            key="days_late_schedule_provenance",
            level=AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
            claim="No. The database cannot prove the schedule used for days_late.",
            value=None,
        ),
    ]


@pytest.mark.parametrize(
    ("sub_intent", "target"),
    [
        ("par_inclusion", "late_rescheduled_loans_are_included_in_par"),
        ("schedule_alignment", "observed_schedule_alignment"),
        ("days_late_schedule_provenance", "days_late_schedule_provenance"),
    ],
)
def test_q3_focus_combinations_are_registered(sub_intent, target) -> None:
    normalized = SemanticRouter().normalize(
        semantic_plan(sub_intent=sub_intent, answer_target=target)
    )
    assert normalized.sub_intent.value == sub_intent
    assert normalized.answer_target.value == target


def test_golden_focus_paraphrases_map_to_valid_response_contracts() -> None:
    cases = json.loads(
        (Path(__file__).parent / "golden_response_focus.json").read_text(encoding="utf-8")
    )
    for case in cases:
        normalized = SemanticRouter().normalize(semantic_plan(
            analysis=case["analysis"],
            sub_intent=case["sub_intent"],
            answer_target=case["answer_target"],
            interpretation=case["question"],
        ))
        capability = RESPONSE_CAPABILITIES.capability(normalized)
        assert capability.sub_intent.value == case["sub_intent"]
        assert capability.answer_target.value == case["answer_target"]


def test_cross_analysis_answer_target_is_rejected() -> None:
    plan = SemanticPlan(
        route="governed_metric",
        analysis="par_trend",
        sub_intent="historical_trend",
        answer_target="days_late_schedule_provenance",
        interpretation="Invalid cross-analysis target.",
        time_scope={"type": "history"},
    )
    with pytest.raises(SemanticFocusError):
        SemanticRouter().normalize(plan)


def test_ambiguous_q3_focus_is_rejected() -> None:
    with pytest.raises(SemanticFocusError):
        SemanticRouter().normalize(
            semantic_plan(sub_intent=None, answer_target=None)
        )


def test_claim_resolver_leads_provenance_question_with_no() -> None:
    plan = SemanticRouter().normalize(semantic_plan(
        sub_intent="days_late_schedule_provenance",
        answer_target="days_late_schedule_provenance",
    ))
    capability = RESPONSE_CAPABILITIES.capability(plan)
    resolved = CLAIM_RESOLVER.resolve(plan, q3_claims(), capability)
    assert resolved.primary.key == "days_late_schedule_provenance"
    assert [item.key for item in resolved.supporting] == ["observed_schedule_alignment"]
    assert [item.key for item in resolved.omitted] == [
        "late_rescheduled_loans_are_included_in_par"
    ]
    answer_plan = build_claim_answer_plan(
        plan,
        resolved,
        title="Schedule provenance",
        workflow_summary="unused",
        limitations=[],
        allow_model_verbalization=False,
    )
    answer = render_grounded_answer(answer_plan)
    assert answer.answer.startswith("**Direct answer:** No.")
    assert "Late active rescheduled loans are included" not in answer.answer

    response = VerbalizedResponse(
        title="Schedule provenance",
        summary=SupportedStatement(
            text="No. The database cannot prove the schedule used for days_late.",
            supported_by=["claim.days_late_schedule_provenance"],
        ),
        supporting_points=[SupportedStatement(
            text="Observed due patterns suggest revised-term alignment.",
            supported_by=["claim.observed_schedule_alignment"],
        )],
    )
    validate_verbalized_response(response, answer_plan)


@pytest.mark.parametrize(
    ("values", "shape", "direction", "monotonic"),
    [
        ([1, 2, 3], TrendShape.MONOTONIC_UP, TrendDirection.UP, True),
        ([3, 2, 1], TrendShape.MONOTONIC_DOWN, TrendDirection.DOWN, True),
        ([1, 3, 2, 4], TrendShape.FLUCTUATING_NET_UP, TrendDirection.UP, False),
        ([4, 2, 3, 1], TrendShape.FLUCTUATING_NET_DOWN, TrendDirection.DOWN, False),
        ([1, 2, 0, 1], TrendShape.FLUCTUATING_FLAT, TrendDirection.FLAT, False),
        ([1, 1.001, 0.999], TrendShape.FLAT, TrendDirection.FLAT, True),
        ([1], TrendShape.INSUFFICIENT_DATA, TrendDirection.UNKNOWN, None),
    ],
)
def test_generic_trend_shapes(values, shape, direction, monotonic) -> None:
    facts = analyze_trend(
        fact_id="trend.test",
        metric="Test metric",
        dates=[f"2025-{index + 1:02d}-01" for index in range(len(values))],
        values=values,
        epsilon=0.01,
        unit="pct",
    )
    assert facts.shape == shape
    assert facts.overall_direction == direction
    assert facts.monotonic is monotonic


@pytest.mark.parametrize(
    "values",
    [
        [1, 3, 2],
        [3, 1, 2],
        [1, 4, 2, 5, 3],
        [5, 3, 4, 2, 3],
    ],
)
def test_any_material_up_and_down_period_is_not_monotonic(values) -> None:
    facts = analyze_trend(
        fact_id="trend.property",
        metric="Property series",
        dates=list(range(len(values))),
        values=values,
        epsilon=0.01,
    )
    assert facts.up_periods > 0
    assert facts.down_periods > 0
    assert facts.monotonic is False


def test_multi_series_keep_independent_classifications() -> None:
    down = analyze_trend(
        fact_id="trend.par30",
        metric="PAR30",
        dates=[1, 2, 3, 4, 5, 6],
        values=[12, 10, 11, 9, 10, 8],
        epsilon=0.01,
        unit="pct",
    )
    up = analyze_trend(
        fact_id="trend.par60",
        metric="PAR60",
        dates=[1, 2, 3, 4],
        values=[3, 5, 4, 6],
        epsilon=0.01,
        unit="pct",
    )
    assert down.shape == TrendShape.FLUCTUATING_NET_DOWN
    assert up.shape == TrendShape.FLUCTUATING_NET_UP


def test_percentage_trend_facts_are_display_safe_and_use_percentage_points() -> None:
    facts = analyze_trend(
        fact_id="trend.par30",
        metric="PAR30 exposure",
        dates=["2024-12-01", "2025-12-01"],
        values=[47.34, 50.0],
        epsilon=0.005,
        scope="comparison",
        unit="pct",
    )
    assert facts.net_change == 2.66
    assert facts.change_unit == "percentage_points"
    assert facts.formatted_start == "47.34%"
    assert facts.formatted_end == "50.00%"
    assert facts.formatted_change == "+2.66 percentage points"
    assert str(facts.signed_change) == "2.66"
    assert str(facts.change_magnitude) == "2.66"
    assert facts.formatted_natural_change == "increased by 2.66 percentage points"


def test_verbalizer_must_cite_known_fact_ids() -> None:
    plan = GroundedAnswerPlan(
        title="Driver analysis",
        answer_type=GroundedAnswerType.MULTI_EVIDENCE,
        answer_target="reconciled_driver_contributions",
        facts=[GroundedFact(fact_id="workflow.verified_summary", text="Verified result")],
    )
    invalid = VerbalizedResponse(
        title="Driver analysis",
        summary=SupportedStatement(
            text="Unsupported synthesis",
            supported_by=["invented.fact"],
        ),
    )
    with pytest.raises(VerbalizationValidationError):
        validate_verbalized_response(invalid, plan)


def test_verbalizer_cannot_introduce_unsupported_numbers() -> None:
    fact = GroundedFact(
        fact_id="workflow.verified_summary",
        text="Verified contribution increased by 2.26 percentage points.",
    )
    claim = EvidenceClaim(
        key="workflow.verified_summary",
        level=AnswerabilityLevel.PROVEN_FROM_DATA,
        claim=fact.text,
        dependency_fact_ids=[fact.fact_id],
    )
    plan = GroundedAnswerPlan(
        title="Driver analysis",
        answer_type=GroundedAnswerType.MULTI_EVIDENCE,
        answer_target="reconciled_driver_contributions",
        facts=[fact],
        claims=[claim],
    )
    invalid = VerbalizedResponse(
        title="Driver analysis",
        summary=SupportedStatement(
            text="The contribution increased by 9.99 percentage points.",
            supported_by=[claim.claim_id],
        ),
    )
    with pytest.raises(VerbalizationValidationError, match="unsupported number"):
        validate_verbalized_response(invalid, plan)


def test_verbalizer_must_cover_every_required_fact() -> None:
    facts = [
        GroundedFact(fact_id="F1", text="PAR30 moved up."),
        GroundedFact(fact_id="F2", text="PAR60 moved down."),
    ]
    claims = [
        EvidenceClaim(
            key=fact.fact_id,
            level=AnswerabilityLevel.PROVEN_FROM_DATA,
            claim=fact.text,
            dependency_fact_ids=[fact.fact_id],
        )
        for fact in facts
    ]
    plan = GroundedAnswerPlan(
        title="Threshold comparison",
        answer_type=GroundedAnswerType.COMPARISON,
        answer_target="requested_series_trend",
        facts=facts,
        claims=claims,
        required_claim_ids=[claim.claim_id for claim in claims],
        primary_claim_ids=[claims[0].claim_id],
        presentation_options=["line_chart", "table"],
        presentation_recommendation="line_chart",
    )
    incomplete = VerbalizedResponse(
        title="Threshold comparison",
        summary=SupportedStatement(
            text="PAR30 moved up.", supported_by=[claims[0].claim_id]
        ),
        presentation_recommendation="line_chart",
    )
    with pytest.raises(VerbalizationValidationError, match="omitted required semantic claims"):
        validate_verbalized_response(incomplete, plan)


def test_verbalizer_cannot_upgrade_inferred_evidence() -> None:
    inferred = EvidenceClaim(
        key="observed_schedule_alignment",
        level=AnswerabilityLevel.INFERRED_FROM_DATA,
        claim="Observed patterns suggest revised-term alignment.",
    )
    plan = GroundedAnswerPlan(
        title="Schedule alignment",
        answer_type=GroundedAnswerType.DIRECT_CLAIM,
        answer_target="observed_schedule_alignment",
        claims=[inferred],
        required_claim_ids=["claim.observed_schedule_alignment"],
        primary_claim_ids=["claim.observed_schedule_alignment"],
        presentation_options=["table"],
    )
    upgraded = VerbalizedResponse(
        title="Schedule alignment",
        summary=SupportedStatement(
            text="Observed patterns prove revised-term alignment.",
            supported_by=["claim.observed_schedule_alignment"],
        ),
    )
    with pytest.raises(VerbalizationValidationError, match="must remain explicitly qualified"):
        validate_verbalized_response(upgraded, plan)


def test_response_registry_separates_required_and_optional_q3_evidence() -> None:
    normalized = SemanticRouter().normalize(semantic_plan())
    capability = RESPONSE_CAPABILITIES.capability(normalized)
    assert capability.required_supporting_targets == (
        AnswerTarget.DAYS_LATE_SCHEDULE_PROVENANCE,
    )
    assert capability.optional_supporting_targets == (
        AnswerTarget.OBSERVED_SCHEDULE_ALIGNMENT,
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("PAR30 increased by 2.66%.", "percentage points"),
        ("PAR30 decreased by -2.66 percentage points.", "positive magnitude"),
    ],
)
def test_trend_verbalizer_rejects_incorrect_change_units_and_signs(text, message) -> None:
    trend = analyze_trend(
        fact_id="trend.comparison.par30",
        metric="PAR30",
        dates=["2024-12-01", "2025-12-01"],
        values=[47.34, 50.0],
        epsilon=0.005,
        scope="comparison",
        unit="pct",
    )
    claim = EvidenceClaim(
        key=trend.fact_id,
        level=AnswerabilityLevel.PROVEN_FROM_DATA,
        claim=(
            f"PAR30 increased by {trend.change_magnitude} percentage points from "
            f"{trend.formatted_start} to {trend.formatted_end}."
        ),
        claim_type=ClaimType.TREND_CHANGE,
        dependency_fact_ids=[trend.fact_id],
        semantics={
            "direction": trend.overall_direction.value,
            "magnitude": str(trend.change_magnitude),
            "signed_change": str(trend.signed_change),
            "unit": trend.change_unit,
        },
    )
    plan = GroundedAnswerPlan(
        title="PAR trend",
        answer_type=GroundedAnswerType.TREND,
        answer_target="requested_series_trend",
        claims=[claim],
        comparison_trends=[trend],
        required_claim_ids=[claim.claim_id],
        primary_claim_ids=[claim.claim_id],
        presentation_options=["table"],
    )
    response = VerbalizedResponse(
        title="PAR trend",
        summary=SupportedStatement(text=text, supported_by=[claim.claim_id]),
    )
    with pytest.raises(VerbalizationValidationError, match=message):
        validate_verbalized_response(response, plan)


def _downward_comparison_plan() -> tuple[GroundedAnswerPlan, EvidenceClaim]:
    trend = analyze_trend(
        fact_id="trend.comparison.par60_exposure_pct",
        metric="PAR60+ Exposure",
        dates=["2024-12-01", "2025-12-01"],
        values=[10.60, 9.83],
        epsilon=0.005,
        scope="comparison",
        unit="pct",
    )
    window = GroundedFact(
        fact_id="comparison.window",
        text="The comparison window is 12 months.",
        values={"months": 12},
    )
    claim = EvidenceClaim(
        key=trend.fact_id,
        level=AnswerabilityLevel.PROVEN_FROM_DATA,
        claim=(
            "Over 12 months, PAR60+ exposure decreased from 10.60% to 9.83%; "
            "the signed change is -0.77 percentage points."
        ),
        claim_type=ClaimType.TREND_CHANGE,
        dependency_fact_ids=[trend.fact_id, window.fact_id],
        semantics={
            "window_months": 12,
            "direction": "DOWN",
            "signed_change": "-0.77",
            "magnitude": "0.77",
            "unit": "percentage_points",
            "precision": 2,
        },
    )
    plan = GroundedAnswerPlan(
        title="PAR60 comparison",
        answer_type=GroundedAnswerType.TREND,
        answer_target="requested_series_trend",
        claims=[claim],
        facts=[window],
        comparison_trends=[trend],
        required_claim_ids=[claim.claim_id],
        primary_claim_ids=[claim.claim_id],
        presentation_options=["line_chart", "table"],
        presentation_recommendation="line_chart",
    )
    return plan, claim


def test_direction_aware_change_and_claim_window_are_semantically_equivalent() -> None:
    plan, claim = _downward_comparison_plan()
    response = VerbalizedResponse(
        title="PAR60 comparison",
        summary=SupportedStatement(
            text=(
                "Over the 12-month comparison period, PAR60+ exposure decreased by "
                "0.77 percentage points."
            ),
            supported_by=[claim.claim_id],
        ),
        presentation_recommendation="line_chart",
    )
    validate_verbalized_response(response, plan)


def test_direction_aware_change_rejects_opposite_direction() -> None:
    plan, claim = _downward_comparison_plan()
    response = VerbalizedResponse(
        title="PAR60 comparison",
        summary=SupportedStatement(
            text=(
                "Over the 12-month comparison period, PAR60+ exposure increased by "
                "0.77 percentage points."
            ),
            supported_by=[claim.claim_id],
        ),
        presentation_recommendation="line_chart",
    )
    with pytest.raises(VerbalizationValidationError, match="contradicts"):
        validate_verbalized_response(response, plan)


def test_claim_scoped_window_rejects_wrong_period() -> None:
    plan, claim = _downward_comparison_plan()
    response = VerbalizedResponse(
        title="PAR60 comparison",
        summary=SupportedStatement(
            text="Over 24 months, PAR60+ exposure decreased by 0.77 percentage points.",
            supported_by=[claim.claim_id],
        ),
        presentation_recommendation="line_chart",
    )
    with pytest.raises(VerbalizationValidationError, match="unsupported number"):
        validate_verbalized_response(response, plan)


def test_backend_owned_proven_level_rejects_unanswerable_wording() -> None:
    claim = EvidenceClaim(
        key="par30.current",
        level=AnswerabilityLevel.PROVEN_FROM_DATA,
        claim="PAR30 exposure is 32.64%.",
    )
    plan = GroundedAnswerPlan(
        title="PAR30",
        answer_type=GroundedAnswerType.DIRECT_CLAIM,
        answer_target="current_par_comparison",
        claims=[claim],
        required_claim_ids=[claim.claim_id],
        primary_claim_ids=[claim.claim_id],
    )
    response = VerbalizedResponse(
        title="PAR30",
        summary=SupportedStatement(
            text="The database cannot determine PAR30 exposure.",
            supported_by=[claim.claim_id],
        ),
    )
    with pytest.raises(VerbalizationValidationError, match="described as unavailable"):
        validate_verbalized_response(response, plan)


def test_not_answerable_level_accepts_limitation_without_model_certainty() -> None:
    claim = EvidenceClaim(
        key="days_late.schedule_provenance",
        level=AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
        claim="The database cannot establish which schedule calculated days_late.",
    )
    plan = GroundedAnswerPlan(
        title="Schedule provenance",
        answer_type=GroundedAnswerType.DIRECT_CLAIM,
        answer_target="days_late_schedule_provenance",
        claims=[claim],
        required_claim_ids=[claim.claim_id],
        primary_claim_ids=[claim.claim_id],
    )
    response = VerbalizedResponse(
        title="Schedule provenance",
        summary=SupportedStatement(
            text="The database cannot establish which schedule calculated days_late.",
            supported_by=[claim.claim_id],
        ),
    )
    validate_verbalized_response(response, plan)


def test_mixed_assertion_modes_require_separate_statements() -> None:
    proven = EvidenceClaim(
        key="rescheduled.inclusion",
        level=AnswerabilityLevel.PROVEN_FROM_DATA,
        claim="Late rescheduled loans are included in PAR.",
    )
    unavailable = EvidenceClaim(
        key="days_late.provenance",
        level=AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
        claim="The database cannot establish the source schedule for days_late.",
    )
    plan = GroundedAnswerPlan(
        title="Rescheduled lateness",
        answer_type=GroundedAnswerType.DIRECT_CLAIM,
        answer_target="late_rescheduled_loans_are_included_in_par",
        claims=[proven, unavailable],
        required_claim_ids=[proven.claim_id, unavailable.claim_id],
        primary_claim_ids=[proven.claim_id],
    )
    response = VerbalizedResponse(
        title="Rescheduled lateness",
        summary=SupportedStatement(
            text=(
                "Late rescheduled loans are included in PAR, but the database cannot "
                "establish the source schedule for days_late."
            ),
            supported_by=[proven.claim_id, unavailable.claim_id],
        ),
    )
    with pytest.raises(VerbalizationValidationError, match="different evidence modes"):
        validate_verbalized_response(response, plan)


def test_model_cannot_redeclare_backend_certainty() -> None:
    with pytest.raises(ValidationError):
        SupportedStatement.model_validate({
            "text": "PAR30 exposure is 32.64%.",
            "supported_by": ["claim.par30.current"],
            "certainty": "PROVEN_FROM_DATA",
        })
