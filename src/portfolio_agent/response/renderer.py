from __future__ import annotations

from portfolio_agent.analytics import TrendDirection, TrendFacts, TrendShape
from portfolio_agent.models import AnswerSpec, AnswerabilityLevel, PresentationSpec

from .models import GroundedAnswerPlan, VerbalizedResponse


CLAIM_LABELS = {
    AnswerabilityLevel.PROVEN_FROM_DATA: "What the data shows",
    AnswerabilityLevel.INFERRED_FROM_DATA: "Supporting inference",
    AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA: "Data limitation",
}


def _value(value: float | None, unit: str) -> str:
    if value is None:
        return "unknown"
    if unit == "pct":
        return f"{value:.2f}%"
    if unit == "currency":
        return f"KES {value:,.0f}"
    if unit == "count":
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def _change(value: float, unit: str) -> str:
    if unit == "pct":
        return f"{value:.2f} percentage points"
    return _value(value, unit)


def _full_history_sentence(facts: TrendFacts) -> str:
    if facts.shape == TrendShape.INSUFFICIENT_DATA:
        return f"{facts.metric} has insufficient history for a trend classification."
    movement = {
        TrendShape.MONOTONIC_UP: "increased throughout the observed period without a material reversal",
        TrendShape.MONOTONIC_DOWN: "declined throughout the observed period without a material reversal",
        TrendShape.FLUCTUATING_NET_UP: "ended higher overall, with fluctuations and interim reversals",
        TrendShape.FLUCTUATING_NET_DOWN: "ended lower overall, with fluctuations and interim reversals",
        TrendShape.FLUCTUATING_FLAT: "fluctuated but ended near its starting level",
        TrendShape.FLAT: "was effectively flat throughout the observed period",
    }[facts.shape]
    return (
        f"{facts.metric} {movement}: {_value(facts.start_value, facts.unit)} on "
        f"{facts.start_date} versus {_value(facts.end_value, facts.unit)} on {facts.end_date}."
    )


def _comparison_sentence(facts: TrendFacts) -> str:
    direction = {
        TrendDirection.UP: "increased",
        TrendDirection.DOWN: "decreased",
        TrendDirection.FLAT: "was effectively unchanged",
        TrendDirection.UNKNOWN: "could not be compared",
    }[facts.overall_direction]
    change = abs(facts.net_change or 0.0)
    return (
        f"Over the comparison window, {facts.metric} {direction} by "
        f"{_change(change, facts.unit)} from {_value(facts.start_value, facts.unit)} on "
        f"{facts.start_date} to {_value(facts.end_value, facts.unit)} on {facts.end_date}."
    )


def render_grounded_answer(
    plan: GroundedAnswerPlan,
    verbalized: VerbalizedResponse | None = None,
) -> AnswerSpec:
    paragraphs: list[str] = []
    if verbalized is not None:
        paragraphs.append(verbalized.summary.text)
        if verbalized.supporting_points:
            paragraphs.append("\n".join(f"- {item.text}" for item in verbalized.supporting_points))
        if verbalized.limitations:
            paragraphs.append("\n".join(f"- {item.text}" for item in verbalized.limitations))
    elif plan.comparison_trends or plan.full_history_trends:
        summary = next((fact.text for fact in plan.facts if fact.fact_id == "governed.verified_summary"), None)
        if summary:
            paragraphs.append(summary)
        required_dependencies = {
            dependency
            for claim_id in plan.required_claim_ids
            for dependency in plan.claim_for(claim_id).dependency_fact_ids
        }
        required_comparisons = [
            item for item in plan.comparison_trends if item.fact_id in required_dependencies
        ]
        if required_comparisons:
            paragraphs.append("\n".join(_comparison_sentence(item) for item in required_comparisons))
            if plan.full_history_trends:
                paragraphs.append(
                    "Across the full available history: "
                    + " ".join(_full_history_sentence(item) for item in plan.full_history_trends)
                )
        elif plan.full_history_trends:
            paragraphs.append("\n".join(_full_history_sentence(item) for item in plan.full_history_trends))
    elif plan.claims:
        ordered_ids = list(dict.fromkeys([
            *plan.primary_claim_ids,
            *plan.required_claim_ids,
            *plan.optional_claim_ids,
        ]))
        for claim_id in ordered_ids:
            claim = plan.claim_for(claim_id)
            label = (
                "Direct answer"
                if claim_id in plan.primary_claim_ids
                and claim.level == AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA
                else CLAIM_LABELS[claim.level]
            )
            paragraphs.append(f"**{label}:** {claim.claim}")
    else:
        paragraphs.extend(
            fact.text for fact in plan.facts if fact.kind != "methodology"
        )

    presentation_name = (
        verbalized.presentation_recommendation
        if verbalized is not None
        else plan.presentation_recommendation
    )
    presentation = {
        "line_chart": PresentationSpec(display="chart", chart_type="line"),
        "bar_chart": PresentationSpec(display="chart", chart_type="bar"),
        "stacked_bar": PresentationSpec(display="chart", chart_type="stacked_bar"),
        "kpi": PresentationSpec(display="kpi"),
        "table": PresentationSpec(display="table"),
        "summary": PresentationSpec(display="table"),
    }[presentation_name]

    return AnswerSpec(
        title=verbalized.title if verbalized is not None else plan.title,
        answer="\n\n".join(dict.fromkeys(paragraphs)),
        presentation=presentation,
        caveats=plan.methodology,
    )
