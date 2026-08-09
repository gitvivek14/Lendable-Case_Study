from __future__ import annotations

import re

from portfolio_agent.models import AnswerabilityLevel

from .models import GroundedAnswerPlan, VerbalizedResponse


class VerbalizationValidationError(ValueError):
    pass


_CERTAINTY_RANK = {
    AnswerabilityLevel.PROVEN_FROM_DATA: 0,
    AnswerabilityLevel.INFERRED_FROM_DATA: 1,
    AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA: 2,
}


def validate_verbalized_response(
    response: VerbalizedResponse,
    plan: GroundedAnswerPlan,
) -> None:
    allowed = plan.fact_ids
    if response.presentation_recommendation not in plan.presentation_options:
        raise VerbalizationValidationError(
            f"Presentation {response.presentation_recommendation} is not allowed for this result."
        )

    statements = [response.summary, *response.supporting_points, *response.limitations]
    cited: set[str] = set()
    for statement in statements:
        lowered = f" {statement.text.lower()} "
        if re.search(r"\bdecreased\s+by\s+-", lowered):
            raise VerbalizationValidationError(
                "A decrease must use a positive magnitude or be stated as a signed change, not both."
            )
        unknown = set(statement.supported_by) - allowed
        if unknown:
            raise VerbalizationValidationError(
                "Verbalized statement cites unknown fact IDs: " + ", ".join(sorted(unknown))
            )
        cited.update(statement.supported_by)
        source_text = " ".join(plan.source_text_for(item) for item in statement.supported_by)
        allowed_numbers = {_normalize_number(item) for item in _numbers(source_text)}
        introduced = {
            _normalize_number(item) for item in _numbers(statement.text)
        } - allowed_numbers
        if introduced:
            raise VerbalizationValidationError(
                "Verbalized statement introduced unsupported number(s): "
                + ", ".join(sorted(introduced))
            )

        levels = [plan.level_for(item) for item in statement.supported_by]
        expected = max(levels, key=lambda item: _CERTAINTY_RANK[item])
        if statement.certainty != expected:
            raise VerbalizationValidationError(
                f"Statement certainty {statement.certainty.value} does not preserve cited "
                f"evidence level {expected.value}."
            )

        causal_phrases = (" caused ", " causes ", " because of ", " resulted in ")
        if any(phrase in lowered for phrase in causal_phrases):
            raise VerbalizationValidationError(
                "Verbalized statement upgraded observational evidence to causality."
            )

        cited_trends = [
            trend
            for trend in [*plan.full_history_trends, *plan.comparison_trends]
            if trend.fact_id in statement.supported_by
        ]
        if any(trend.monotonic is False for trend in cited_trends):
            incompatible = ("steadily", "continuously", "consistently", "without reversal")
            if any(term in lowered for term in incompatible):
                raise VerbalizationValidationError(
                    "Trend language contradicts a non-monotonic verified series."
                )
        if any(trend.unit == "pct" for trend in cited_trends):
            if re.search(
                r"\b(?:increased|decreased|changed|rose|fell)\b[^.]{0,80}\bby\s+[-+]?\d[\d,]*(?:\.\d+)?%",
                lowered,
            ):
                raise VerbalizationValidationError(
                    "A change between percentage rates must use percentage points, not percent."
                )

    missing = set(plan.required_fact_ids) - cited
    if missing:
        raise VerbalizationValidationError(
            "The response omitted required evidence: " + ", ".join(sorted(missing))
        )
    if plan.primary_fact_ids and not set(response.summary.supported_by).intersection(plan.primary_fact_ids):
        raise VerbalizationValidationError(
            "The direct summary does not cite the primary answer-target evidence."
        )


def _numbers(text: str) -> list[str]:
    return re.findall(r"(?<![A-Za-z_])[-+]?\d[\d,]*(?:\.\d+)?%?", text)


def _normalize_number(value: str) -> str:
    return value.replace(",", "").rstrip("%").lstrip("+")
