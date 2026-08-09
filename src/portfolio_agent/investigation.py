from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class InvestigationStopReason(str, Enum):
    SUFFICIENT_EVIDENCE = "sufficient_evidence"
    BUDGET_EXHAUSTED = "budget_exhausted"
    DATA_LIMITATION = "data_limitation"
    SAFETY_BOUNDARY = "safety_boundary"


class InvestigationAction(BaseModel):
    step: int
    tool: str
    objective: str
    observation: str
    evidence_ids: list[str] = Field(default_factory=list)


class InvestigationState(BaseModel):
    """Auditable state for bounded plan-act-observe-replan investigations."""

    objective: str
    allowed_tools: list[str]
    max_steps: int = Field(ge=1, le=12)
    actions: list[InvestigationAction] = Field(default_factory=list)
    stop_reason: InvestigationStopReason | None = None

    def record(
        self,
        *,
        tool: str,
        objective: str,
        observation: str,
        evidence_ids: list[str],
    ) -> None:
        if self.stop_reason is not None:
            raise RuntimeError("Investigation is already stopped.")
        if tool not in self.allowed_tools:
            raise ValueError(f"Investigation tool is not allowed: {tool}.")
        if len(self.actions) >= self.max_steps:
            self.stop_reason = InvestigationStopReason.BUDGET_EXHAUSTED
            raise RuntimeError("Investigation step budget exhausted.")
        signature = (tool, objective.strip().lower())
        if any((item.tool, item.objective.strip().lower()) == signature for item in self.actions):
            raise ValueError("Duplicate investigation action rejected.")
        self.actions.append(InvestigationAction(
            step=len(self.actions) + 1,
            tool=tool,
            objective=objective,
            observation=observation,
            evidence_ids=evidence_ids,
        ))

    def stop(self, reason: InvestigationStopReason) -> None:
        self.stop_reason = reason
