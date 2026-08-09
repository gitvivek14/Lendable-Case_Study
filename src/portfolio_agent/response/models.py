from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from portfolio_agent.analytics import TrendFacts
from portfolio_agent.models import AnswerTarget, AnswerabilityLevel, EvidenceClaim
from portfolio_agent.semantic.response_registry import GroundedAnswerType


class GroundedFact(BaseModel):
    fact_id: str
    text: str
    level: AnswerabilityLevel = AnswerabilityLevel.PROVEN_FROM_DATA
    kind: Literal["metric", "trend", "claim", "limitation", "methodology"] = "metric"
    values: dict[str, Any] = Field(default_factory=dict)


class GroundedAnswerPlan(BaseModel):
    """Deterministic factual contract consumed by rendering/verbalization."""

    title: str
    answer_type: GroundedAnswerType
    answer_target: AnswerTarget
    claims: list[EvidenceClaim] = Field(default_factory=list)
    facts: list[GroundedFact] = Field(default_factory=list)
    full_history_trends: list[TrendFacts] = Field(default_factory=list)
    comparison_trends: list[TrendFacts] = Field(default_factory=list)
    limitation_facts: list[GroundedFact] = Field(default_factory=list)
    methodology: list[str] = Field(default_factory=list)
    required_claim_ids: list[str] = Field(default_factory=list)
    optional_claim_ids: list[str] = Field(default_factory=list)
    primary_claim_ids: list[str] = Field(default_factory=list)
    presentation_options: list[Literal[
        "line_chart", "bar_chart", "stacked_bar", "table", "kpi", "summary"
    ]] = Field(default_factory=lambda: ["table"])
    presentation_recommendation: Literal[
        "line_chart", "bar_chart", "stacked_bar", "table", "kpi", "summary"
    ] = "table"
    allow_model_verbalization: bool = True

    @model_validator(mode="after")
    def validate_fact_roles(self) -> "GroundedAnswerPlan":
        known = self.fact_ids
        required = set(self.required_claim_ids)
        optional = set(self.optional_claim_ids)
        primary = set(self.primary_claim_ids)
        unknown = (required | optional | primary) - known
        if unknown:
            raise ValueError("Response plan references unknown fact IDs: " + ", ".join(sorted(unknown)))
        if required & optional:
            raise ValueError("A response fact cannot be both required and optional.")
        if not primary.issubset(required):
            raise ValueError("Primary fact IDs must also be required.")
        if self.presentation_recommendation not in self.presentation_options:
            raise ValueError("Presentation recommendation is not an allowed option.")
        claim_ids = self.claim_ids
        if any(not item.startswith("claim.") for item in required | optional | primary):
            raise ValueError("Model-citable response IDs must be semantic claim IDs.")
        if (required | optional | primary) - claim_ids:
            raise ValueError("Response plan references a claim that is not available.")
        duplicates = [
            item for item in claim_ids
            if sum(claim.claim_id == item for claim in self.claims) > 1
        ]
        if duplicates:
            raise ValueError("Duplicate semantic claim IDs: " + ", ".join(sorted(set(duplicates))))
        atomic = self.atomic_fact_ids
        missing_dependencies = {
            dependency
            for claim in self.claims
            for dependency in claim.dependency_fact_ids
            if dependency not in atomic
        }
        if missing_dependencies:
            raise ValueError(
                "Semantic claims reference unknown atomic facts: "
                + ", ".join(sorted(missing_dependencies))
            )
        return self

    @property
    def atomic_fact_ids(self) -> set[str]:
        identifiers = {fact.fact_id for fact in self.facts}
        identifiers.update(item.fact_id for item in self.full_history_trends)
        identifiers.update(item.fact_id for item in self.comparison_trends)
        identifiers.update(item.fact_id for item in self.limitation_facts)
        return identifiers

    @property
    def claim_ids(self) -> set[str]:
        return {claim.claim_id for claim in self.claims}

    @property
    def fact_ids(self) -> set[str]:
        """All auditable IDs; model output is restricted to ``claim_ids``."""

        return self.atomic_fact_ids | self.claim_ids

    def claim_for(self, claim_id: str) -> EvidenceClaim:
        for claim in self.claims:
            if claim.claim_id == claim_id:
                return claim
        raise KeyError(claim_id)

    def composition_contract(self) -> dict[str, Any]:
        """Bounded provider view; atomic provenance remains backend-only."""

        selected_ids = list(dict.fromkeys([
            *self.required_claim_ids,
            *self.optional_claim_ids,
        ]))
        return {
            "title": self.title,
            "answer_type": self.answer_type.value,
            "answer_target": self.answer_target.value,
            "primary_claim_ids": self.primary_claim_ids,
            "required_claim_ids": self.required_claim_ids,
            "optional_claim_ids": self.optional_claim_ids,
            "available_claims": {
                claim_id: self.claim_for(claim_id).model_dump(
                    mode="json",
                    exclude={"dependency_fact_ids", "supporting_fields"},
                )
                for claim_id in selected_ids
            },
            "presentation_options": self.presentation_options,
            "presentation_recommendation": self.presentation_recommendation,
        }

    def level_for(self, fact_id: str) -> AnswerabilityLevel:
        for claim in self.claims:
            if fact_id == claim.claim_id:
                return claim.level
        for fact in [*self.facts, *self.limitation_facts]:
            if fact.fact_id == fact_id:
                return fact.level
        if any(item.fact_id == fact_id for item in [*self.full_history_trends, *self.comparison_trends]):
            return AnswerabilityLevel.PROVEN_FROM_DATA
        raise KeyError(fact_id)

    def source_text_for(self, fact_id: str) -> str:
        for claim in self.claims:
            if fact_id == claim.claim_id:
                dependencies = " ".join(
                    self.source_text_for(item) for item in claim.dependency_fact_ids
                )
                return " ".join(
                    item for item in [
                        claim.claim,
                        str(claim.value) if claim.value is not None else "",
                        str(claim.semantics),
                        dependencies,
                    ] if item
                )
        for fact in [*self.facts, *self.limitation_facts]:
            if fact.fact_id == fact_id:
                return fact.text
        for trend in [*self.full_history_trends, *self.comparison_trends]:
            if trend.fact_id == fact_id:
                return trend.model_dump_json()
        raise KeyError(fact_id)


class SupportedStatement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    supported_by: list[str]

    @field_validator("supported_by")
    @classmethod
    def require_support(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Every verbalized statement requires at least one supporting fact ID.")
        return value


class VerbalizedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    summary: SupportedStatement
    supporting_points: list[SupportedStatement] = Field(default_factory=list)
    limitations: list[SupportedStatement] = Field(default_factory=list)
    presentation_recommendation: Literal[
        "line_chart", "bar_chart", "stacked_bar", "table", "kpi", "summary"
    ] = "table"
