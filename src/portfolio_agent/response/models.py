from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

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
    primary_claim: EvidenceClaim | None = None
    supporting_claims: list[EvidenceClaim] = Field(default_factory=list)
    facts: list[GroundedFact] = Field(default_factory=list)
    full_history_trends: list[TrendFacts] = Field(default_factory=list)
    comparison_trends: list[TrendFacts] = Field(default_factory=list)
    limitation_facts: list[GroundedFact] = Field(default_factory=list)
    methodology: list[str] = Field(default_factory=list)
    required_fact_ids: list[str] = Field(default_factory=list)
    optional_fact_ids: list[str] = Field(default_factory=list)
    primary_fact_ids: list[str] = Field(default_factory=list)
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
        required = set(self.required_fact_ids)
        optional = set(self.optional_fact_ids)
        primary = set(self.primary_fact_ids)
        unknown = (required | optional | primary) - known
        if unknown:
            raise ValueError("Response plan references unknown fact IDs: " + ", ".join(sorted(unknown)))
        if required & optional:
            raise ValueError("A response fact cannot be both required and optional.")
        if not primary.issubset(required):
            raise ValueError("Primary fact IDs must also be required.")
        if self.presentation_recommendation not in self.presentation_options:
            raise ValueError("Presentation recommendation is not an allowed option.")
        return self

    @property
    def fact_ids(self) -> set[str]:
        identifiers = {fact.fact_id for fact in self.facts}
        identifiers.update(f"claim.{self.primary_claim.key}" for _ in [0] if self.primary_claim)
        identifiers.update(f"claim.{claim.key}" for claim in self.supporting_claims)
        identifiers.update(item.fact_id for item in self.full_history_trends)
        identifiers.update(item.fact_id for item in self.comparison_trends)
        identifiers.update(item.fact_id for item in self.limitation_facts)
        return identifiers

    def level_for(self, fact_id: str) -> AnswerabilityLevel:
        if self.primary_claim and fact_id == f"claim.{self.primary_claim.key}":
            return self.primary_claim.level
        for claim in self.supporting_claims:
            if fact_id == f"claim.{claim.key}":
                return claim.level
        for fact in [*self.facts, *self.limitation_facts]:
            if fact.fact_id == fact_id:
                return fact.level
        if any(item.fact_id == fact_id for item in [*self.full_history_trends, *self.comparison_trends]):
            return AnswerabilityLevel.PROVEN_FROM_DATA
        raise KeyError(fact_id)

    def source_text_for(self, fact_id: str) -> str:
        if self.primary_claim and fact_id == f"claim.{self.primary_claim.key}":
            return self.primary_claim.claim
        for claim in self.supporting_claims:
            if fact_id == f"claim.{claim.key}":
                return claim.claim
        for fact in [*self.facts, *self.limitation_facts]:
            if fact.fact_id == fact_id:
                return fact.text
        for trend in [*self.full_history_trends, *self.comparison_trends]:
            if trend.fact_id == fact_id:
                return trend.model_dump_json()
        raise KeyError(fact_id)


class SupportedStatement(BaseModel):
    text: str
    supported_by: list[str]
    certainty: AnswerabilityLevel = AnswerabilityLevel.PROVEN_FROM_DATA

    @field_validator("supported_by")
    @classmethod
    def require_support(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Every verbalized statement requires at least one supporting fact ID.")
        return value


class VerbalizedResponse(BaseModel):
    title: str
    summary: SupportedStatement
    supporting_points: list[SupportedStatement] = Field(default_factory=list)
    limitations: list[SupportedStatement] = Field(default_factory=list)
    presentation_recommendation: Literal[
        "line_chart", "bar_chart", "stacked_bar", "table", "kpi", "summary"
    ] = "table"
