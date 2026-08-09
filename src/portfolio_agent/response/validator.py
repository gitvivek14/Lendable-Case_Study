from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from portfolio_agent.models import AssertionMode, ClaimType

from .models import GroundedAnswerPlan, SupportedStatement, VerbalizedResponse


class VerbalizationValidationError(ValueError):
    def __init__(self, message: str, category: str = "GROUNDING_ERROR"):
        super().__init__(message)
        self.category = category


_UP_VERBS = ("increased", "rose", "grew", "climbed")
_DOWN_VERBS = ("decreased", "declined", "fell", "dropped")
_QUALIFIERS = (
    "suggests", "suggest", "indicates", "indicate", "appears", "appear",
    "is consistent with", "are consistent with", "more consistent with",
    "supports the inference", "may", "might",
)
_LIMITATION_PATTERNS = (
    r"\bcannot\s+(?:determine|establish|prove|confirm|reconstruct|identify)\b",
    r"\bcan't\s+(?:determine|establish|prove|confirm|reconstruct|identify)\b",
    r"\bdoes\s+not\s+(?:determine|establish|prove|confirm|show)\b",
    r"\bdo\s+not\s+(?:determine|establish|prove|confirm|show)\b",
    r"\binsufficient\s+(?:data|evidence|information)\b",
    r"\bnot\s+(?:answerable|available|provable|determinable)\b",
    r"\b(?:data|database|evidence)\s+(?:is|are)\s+unavailable\b",
    r"\blacks?\b",
)
_PROOF_PATTERN = re.compile(
    r"\b(?:proves?|proven|conclusively\s+confirms?|definitively\s+confirms?|"
    r"establishes?|definitely|certainly)\b",
    re.IGNORECASE,
)


def validate_verbalized_response(
    response: VerbalizedResponse,
    plan: GroundedAnswerPlan,
) -> None:
    """Validate model prose against only the semantic claims it cites."""

    if response.presentation_recommendation not in plan.presentation_options:
        raise VerbalizationValidationError(
            f"Presentation {response.presentation_recommendation} is not allowed for this result.",
            "PRESENTATION_MISMATCH",
        )

    statements = [response.summary, *response.supporting_points, *response.limitations]
    cited: set[str] = set()
    for statement in statements:
        unknown = set(statement.supported_by) - plan.claim_ids
        if unknown:
            raise VerbalizationValidationError(
                "Verbalized statement cites unknown claim IDs: "
                + ", ".join(sorted(unknown)),
                "UNKNOWN_CLAIM_ID",
            )
        cited.update(statement.supported_by)
        claims = [plan.claim_for(item) for item in statement.supported_by]
        modes = {claim.assertion_mode for claim in claims}
        if len(modes) != 1:
            raise VerbalizationValidationError(
                "A statement combines materially different evidence modes; split direct facts, "
                "inferences, and data limitations into separate statements.",
                "MIXED_ASSERTION_MODES",
            )

        _validate_change_semantics(statement, claims)
        _validate_claim_scoped_numbers(statement, plan)
        _validate_assertion_language(statement.text, next(iter(modes)))
        _validate_observational_language(statement.text)
        _validate_trend_shape(statement, claims, plan)

    missing = set(plan.required_claim_ids) - cited
    if missing:
        raise VerbalizationValidationError(
            "The response omitted required semantic claims: " + ", ".join(sorted(missing)),
            "MISSING_REQUIRED_CLAIM",
        )
    if plan.primary_claim_ids and not set(response.summary.supported_by).intersection(
        plan.primary_claim_ids
    ):
        raise VerbalizationValidationError(
            "The direct summary does not cite the primary answer-target claim.",
            "MISSING_REQUIRED_CLAIM",
        )


def _validate_claim_scoped_numbers(
    statement: SupportedStatement,
    plan: GroundedAnswerPlan,
) -> None:
    source_text = " ".join(plan.source_text_for(item) for item in statement.supported_by)
    allowed_numbers = {_normalize_number(item) for item in _numbers(source_text)}
    introduced = {
        _normalize_number(item) for item in _numbers(statement.text)
    } - allowed_numbers
    if introduced:
        raise VerbalizationValidationError(
            "Verbalized statement introduced unsupported number(s): "
            + ", ".join(sorted(introduced)),
            "UNSUPPORTED_NUMBER",
        )


def _validate_change_semantics(statement: SupportedStatement, claims: list) -> None:
    lowered = statement.text.lower()
    if re.search(r"\b(?:decreased|declined|fell|dropped)\s+by\s+-", lowered):
        raise VerbalizationValidationError(
            "A decrease must use a positive magnitude or be stated as a signed change, not both.",
            "SEMANTIC_CONTRADICTION",
        )

    change_claims = [claim for claim in claims if claim.claim_type == ClaimType.TREND_CHANGE]
    if not change_claims:
        return

    actual_directions: set[str] = set()
    if re.search(r"\b(?:" + "|".join(_UP_VERBS) + r")\b", lowered):
        actual_directions.add("UP")
    if re.search(r"\b(?:" + "|".join(_DOWN_VERBS) + r")\b", lowered):
        actual_directions.add("DOWN")
    expected_directions = {
        str(claim.semantics.get("direction"))
        for claim in change_claims
        if claim.semantics.get("direction") in {"UP", "DOWN"}
    }
    if actual_directions and actual_directions != expected_directions:
        raise VerbalizationValidationError(
            "Trend direction in the response contradicts the cited claim semantics: expected "
            f"{', '.join(sorted(expected_directions)) or 'no directional assertion'}, got "
            f"{', '.join(sorted(actual_directions))}.",
            "SEMANTIC_CONTRADICTION",
        )

    if any(claim.semantics.get("unit") == "percentage_points" for claim in change_claims):
        if re.search(
            r"\b(?:increased|decreased|changed|rose|fell|grew|declined|climbed|dropped)\b"
            r"[^.]{0,80}\bby\s+[-+]?\d[\d,]*(?:\.\d+)?\s*(?:%|percent\b)",
            lowered,
        ):
            raise VerbalizationValidationError(
                "A change between percentage rates must use percentage points, not percent.",
                "UNIT_MISMATCH",
            )


def _validate_assertion_language(text: str, mode: AssertionMode | None) -> None:
    lowered = text.lower()
    limitation = any(re.search(pattern, lowered) for pattern in _LIMITATION_PATTERNS)
    unnegated_proof = _contains_unnegated_proof(lowered)

    if mode == AssertionMode.DIRECT_ASSERTION:
        if limitation:
            raise VerbalizationValidationError(
                "A proven claim was described as unavailable or not answerable.",
                "EPISTEMIC_LANGUAGE_MISMATCH",
            )
        return
    if mode == AssertionMode.QUALIFIED_INFERENCE:
        qualified = any(item in lowered for item in _QUALIFIERS)
        negated_proof = bool(re.search(r"\b(?:does|do|did)\s+not\s+prove\b", lowered))
        if unnegated_proof or not (qualified or negated_proof):
            raise VerbalizationValidationError(
                "An inferred claim must remain explicitly qualified and must not be stated as proof.",
                "EVIDENCE_LEVEL_UPGRADE",
            )
        return
    if mode == AssertionMode.LIMITATION:
        if not limitation or unnegated_proof:
            raise VerbalizationValidationError(
                "A not-answerable claim must state what the available evidence cannot establish.",
                "EPISTEMIC_LANGUAGE_MISMATCH",
            )


def _contains_unnegated_proof(text: str) -> bool:
    for match in _PROOF_PATTERN.finditer(text):
        prefix = text[max(0, match.start() - 24):match.start()]
        if re.search(r"(?:\bnot\b|\bcannot\b|\bcan't\b)\s*$", prefix):
            continue
        return True
    return False


def _validate_observational_language(text: str) -> None:
    lowered = f" {text.lower()} "
    causal_phrases = (" caused ", " causes ", " because of ", " resulted in ")
    if any(phrase in lowered for phrase in causal_phrases):
        raise VerbalizationValidationError(
            "Verbalized statement upgraded observational evidence to causality.",
            "SEMANTIC_CONTRADICTION",
        )


def _validate_trend_shape(statement: SupportedStatement, claims: list, plan: GroundedAnswerPlan) -> None:
    dependency_ids = {
        dependency for claim in claims for dependency in claim.dependency_fact_ids
    }
    cited_trends = [
        trend
        for trend in [*plan.full_history_trends, *plan.comparison_trends]
        if trend.fact_id in dependency_ids
    ]
    if any(trend.monotonic is False for trend in cited_trends):
        lowered = statement.text.lower()
        incompatible = ("steadily", "continuously", "consistently", "without reversal")
        if any(term in lowered for term in incompatible):
            raise VerbalizationValidationError(
                "Trend language contradicts a non-monotonic verified series.",
                "SEMANTIC_CONTRADICTION",
            )


def _numbers(text: str) -> list[str]:
    return re.findall(r"(?<![A-Za-z_])[-+]?\d[\d,]*(?:\.\d+)?%?", text)


def _normalize_number(value: str) -> str:
    cleaned = value.replace(",", "").rstrip("%").lstrip("+")
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return cleaned
    if number == 0:
        return "0"
    return format(number.normalize(), "f")
