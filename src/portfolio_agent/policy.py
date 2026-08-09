from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PARThreshold(BaseModel):
    operator: str
    days_late: int

    @field_validator("operator")
    @classmethod
    def supported_operator(cls, value: str) -> str:
        if value not in {">", ">="}:
            raise ValueError("PAR threshold operator must be > or >=")
        return value


class SemanticPolicy(BaseModel):
    """Versioned, typed source of truth for portfolio metric semantics."""

    model_config = ConfigDict(frozen=True)

    version: str
    effective_date: str
    currency: str = "KES"
    reporting_date: str
    active_status_exclusions: tuple[str, ...]
    par_thresholds: dict[str, PARThreshold]
    exposure_sql: str
    latest_snapshot_order: tuple[str, ...]
    default_par_basis: str
    row_limit: int = Field(gt=0, le=5_000)
    rules: tuple[str, ...]
    glossary: dict[str, str]

    def prompt_contract(self) -> str:
        numbered = "\n".join(f"{index}. {rule}" for index, rule in enumerate(self.rules, 1))
        return (
            "Portfolio semantic policy\n"
            "-------------------------\n"
            f"Policy version: {self.version} (effective {self.effective_date})\n"
            f"Currency: {self.currency}\n"
            f"Default PAR basis: {self.default_par_basis}\n"
            f"Maximum returned rows: {self.row_limit}\n"
            f"{numbered}"
        )

    @property
    def active_definition(self) -> str:
        values = " and ".join(self.active_status_exclusions)
        return f"Active portfolio excludes {values} at each reporting snapshot."

    @property
    def exposure_definition(self) -> str:
        return "Outstanding exposure is floored at zero: principal minus cumulative amount paid."


@lru_cache(maxsize=1)
def get_policy() -> SemanticPolicy:
    path = Path(__file__).with_name("policies") / "portfolio_metrics.v1.json"
    return SemanticPolicy.model_validate(json.loads(path.read_text(encoding="utf-8")))


POLICY = get_policy()
