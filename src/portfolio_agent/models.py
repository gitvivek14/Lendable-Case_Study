from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator


ToolName = Literal[
    "par_trend",
    "par_drivers",
    "schedule_validation",
    "rescheduled_par_share",
    "lifetime_performance",
    "custom_sql",
    "unsupported",
]
OutputMode = Literal["auto", "table", "line", "bar"]


class AnalysisRoute(str, Enum):
    GOVERNED_METRIC = "governed_metric"
    TRUSTED_ANALYSIS = "trusted_analysis"
    AD_HOC_SQL = "ad_hoc_sql"


class ExecutionMode(str, Enum):
    DIRECT = "direct"
    INVESTIGATIVE = "investigative"
    AD_HOC = "ad_hoc"


class AnalysisKind(str, Enum):
    PAR_TREND = "par_trend"
    PAR_COMPARISON = "par_comparison"
    RESCHEDULED_PAR_CONTRIBUTION = "rescheduled_par_contribution"
    PAR_DRIVER = "par_driver"
    RESCHEDULE_LATENESS = "reschedule_lateness"
    RESCHEDULE_PERFORMANCE = "reschedule_performance"
    GENERIC = "generic"


class MetricBasis(str, Enum):
    EXPOSURE = "exposure"
    LOAN_COUNT = "loan_count"
    CUSTOMER_COUNT = "customer_count"


class SemanticDimension(str, Enum):
    RECORD_DATE = "record_date"
    ORIGINATOR = "originator"
    PRODUCT_TYPE = "product_type"
    RESCHEDULED = "rescheduled"
    MONTH_ON_BOOK = "month_on_book"
    AGING_BAND = "aging_band"
    VINTAGE = "vintage"


class TimeScopeType(str, Enum):
    CURRENT = "current"
    HISTORY = "history"
    EXPLICIT_RANGE = "explicit_range"
    TRAILING_MONTHS = "trailing_months"


class AnswerabilityLevel(str, Enum):
    PROVEN_FROM_DATA = "PROVEN_FROM_DATA"
    INFERRED_FROM_DATA = "INFERRED_FROM_DATA"
    NOT_ANSWERABLE_FROM_AVAILABLE_DATA = "NOT_ANSWERABLE_FROM_AVAILABLE_DATA"


class AssertionMode(str, Enum):
    """Backend-owned rules for how a supported proposition may be stated."""

    DIRECT_ASSERTION = "DIRECT_ASSERTION"
    QUALIFIED_INFERENCE = "QUALIFIED_INFERENCE"
    LIMITATION = "LIMITATION"


class ClaimType(str, Enum):
    FACT = "FACT"
    SNAPSHOT = "SNAPSHOT"
    TREND_CHANGE = "TREND_CHANGE"
    TREND_HISTORY = "TREND_HISTORY"
    COMPARISON = "COMPARISON"
    CONTRIBUTION = "CONTRIBUTION"
    ANALYSIS_FINDING = "ANALYSIS_FINDING"
    LIMITATION = "LIMITATION"
    AD_HOC_RESULT = "AD_HOC_RESULT"


class SubIntent(str, Enum):
    HISTORICAL_TREND = "historical_trend"
    CURRENT_COMPARISON = "current_comparison"
    RESCHEDULED_PAR_CONTRIBUTION = "rescheduled_par_contribution"
    DRIVER_ATTRIBUTION = "driver_attribution"
    PAR_INCLUSION = "par_inclusion"
    SCHEDULE_ALIGNMENT = "schedule_alignment"
    DAYS_LATE_SCHEDULE_PROVENANCE = "days_late_schedule_provenance"
    COHORT_PERFORMANCE = "cohort_performance"
    AD_HOC_QUERY = "ad_hoc_query"


class AnswerTarget(str, Enum):
    REQUESTED_SERIES_TREND = "requested_series_trend"
    CURRENT_PAR_COMPARISON = "current_par_comparison"
    RESCHEDULED_PAR_CONTRIBUTION = "rescheduled_par_contribution"
    RECONCILED_DRIVER_CONTRIBUTIONS = "reconciled_driver_contributions"
    RESCHEDULED_LOANS_IN_PAR = "late_rescheduled_loans_are_included_in_par"
    OBSERVED_SCHEDULE_ALIGNMENT = "observed_schedule_alignment"
    DAYS_LATE_SCHEDULE_PROVENANCE = "days_late_schedule_provenance"
    RESCHEDULED_PERFORMANCE = "observed_reschedule_performance_difference"
    AD_HOC_RESULT = "ad_hoc_result"


class SemanticFilters(BaseModel):
    originator: str | None = None
    product_type: str | None = None
    rescheduled: bool | None = None


class TimeScope(BaseModel):
    type: TimeScopeType
    start: str | None = None
    end: str | None = None
    value: int | None = Field(default=None, ge=1, le=120)

    @model_validator(mode="after")
    def validate_range(self) -> "TimeScope":
        if self.type == TimeScopeType.EXPLICIT_RANGE and not (self.start or self.end):
            raise ValueError("An explicit range requires start and/or end.")
        if self.type == TimeScopeType.TRAILING_MONTHS and self.value is None:
            raise ValueError("A trailing-month scope requires value.")
        return self


class SemanticPlan(BaseModel):
    """Provider-neutral analytical intent; SQL is deliberately excluded."""

    route: AnalysisRoute
    analysis: AnalysisKind
    mode: ExecutionMode | None = None
    sub_intent: SubIntent | None = None
    answer_target: AnswerTarget | None = None
    interpretation: str
    metric: Literal["par", "collection_rate", "writeoff_rate", "generic"] = "generic"
    thresholds: list[int] = Field(default_factory=list)
    thresholds_explicit: bool = False
    bases: list[MetricBasis] = Field(default_factory=list)
    bases_explicit: bool = False
    dimensions: list[SemanticDimension] = Field(default_factory=list)
    filters: SemanticFilters = Field(default_factory=SemanticFilters)
    time_scope: TimeScope
    comparison_months: int = Field(default=12, ge=1, le=60)
    presentation: Literal["auto", "line", "bar", "stacked_bar", "table", "kpi"] = "auto"
    needs_clarification: bool = False
    clarification_question: str | None = None
    assumptions: list[str] = Field(default_factory=list)
    defaults_applied: list[str] = Field(default_factory=list)

    @field_validator("thresholds", mode="before")
    @classmethod
    def normalize_thresholds(cls, value: Any) -> list[int]:
        if value is None:
            return []
        values = value if isinstance(value, list) else [value]
        normalized: list[int] = []
        for item in values:
            text = str(item).lower().replace("par", "").replace("+", "").strip()
            normalized.append(int(text))
        return normalized

    @field_validator("thresholds")
    @classmethod
    def supported_thresholds(cls, value: list[int]) -> list[int]:
        unsupported = set(value) - {0, 30, 60}
        if unsupported:
            raise ValueError(f"Unsupported PAR threshold(s): {sorted(unsupported)}")
        return list(dict.fromkeys(value))

    @field_validator("bases", "dimensions", "assumptions", "defaults_applied", mode="before")
    @classmethod
    def normalize_semantic_lists(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]


class EvidenceClaim(BaseModel):
    key: str
    level: AnswerabilityLevel
    claim: str
    value: Any = None
    supporting_fields: list[str] = Field(default_factory=list)
    claim_type: ClaimType = ClaimType.FACT
    dependency_fact_ids: list[str] = Field(default_factory=list)
    semantics: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    assertion_mode: AssertionMode | None = None

    @model_validator(mode="after")
    def derive_assertion_mode(self) -> "EvidenceClaim":
        expected = {
            AnswerabilityLevel.PROVEN_FROM_DATA: AssertionMode.DIRECT_ASSERTION,
            AnswerabilityLevel.INFERRED_FROM_DATA: AssertionMode.QUALIFIED_INFERENCE,
            AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA: AssertionMode.LIMITATION,
        }[self.level]
        if self.assertion_mode is None:
            self.assertion_mode = expected
        elif self.assertion_mode != expected:
            raise ValueError(
                f"Claim {self.key} assertion mode {self.assertion_mode.value} does not match "
                f"evidence level {self.level.value}."
            )
        return self

    @property
    def claim_id(self) -> str:
        return self.key if self.key.startswith("claim.") else f"claim.{self.key}"


class AgentPlan(BaseModel):
    """Strict contract returned by the language-model planner."""

    intent: str = Field(description="Brief interpretation of the user's question")
    tool: ToolName
    filters: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    group_by: str | None = None
    comparison_date: str | None = None
    output_mode: OutputMode = "auto"
    custom_sql: str | None = None


class AnalysisPlan(BaseModel):
    """Business-level plan produced before any SQL is written."""

    interpretation: str = Field(description="What the user is asking, in portfolio-risk language")
    metrics: list[str] = Field(description="Metrics required to answer the question")
    dimensions: list[str] = Field(default_factory=list, description="Required groupings such as date or originator")
    filters: list[str] = Field(default_factory=list, description="Filters that must be represented in SQL")
    time_window: str = Field(description="Date/as-of/comparison window to use")
    grain: str = Field(description="One row per what in the desired result")
    assumptions: list[str] = Field(default_factory=list)
    expected_shape: Literal["single_value", "time_series", "category_comparison", "detail_rows"]
    needs_clarification: bool = False
    clarification_question: str | None = None

    @field_validator("metrics", "dimensions", "filters", "assumptions", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    @field_validator("expected_shape", mode="before")
    @classmethod
    def normalize_shape(cls, value: Any) -> Any:
        aliases = {
            "scalar": "single_value",
            "kpi": "single_value",
            "trend": "time_series",
            "line": "time_series",
            "category": "category_comparison",
            "categorical": "category_comparison",
            "bar": "category_comparison",
            "table": "detail_rows",
            "details": "detail_rows",
        }
        return aliases.get(str(value).lower(), value)


class SQLDraft(BaseModel):
    """SQL proposed by the generator stage."""

    sql: str
    purpose: str = "Retrieve the evidence required by the analysis plan."


class QueryProposal(BaseModel):
    """Combined planning/generation output used to reduce normal-path latency."""

    plan: AnalysisPlan
    sql: SQLDraft | None = None

    @field_validator("sql", mode="before")
    @classmethod
    def normalize_sql(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"sql": value, "purpose": "Retrieve the planned portfolio evidence."}
        return value


class SQLReview(BaseModel):
    """Semantic review of generated SQL before execution."""

    approved: bool
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""

    @field_validator("issues", mode="before")
    @classmethod
    def normalize_issues(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]


class ResultReview(BaseModel):
    """Checks whether returned evidence can answer the original plan."""

    approved: bool
    requires_requery: bool = False
    issues: list[str] = Field(default_factory=list)
    feedback: str = ""

    @field_validator("issues", mode="before")
    @classmethod
    def normalize_issues(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]


class KPIValue(BaseModel):
    label: str
    value: str
    help: str | None = None

    @field_validator("label", "value", mode="before")
    @classmethod
    def normalize_text(cls, value: Any) -> str:
        return str(value)


class PresentationSpec(BaseModel):
    """Frontend-neutral presentation decision made after SQL execution."""

    display: Literal["table", "chart", "kpi"]
    chart_type: Literal["line", "bar", "stacked_bar"] | None = None
    x_column: str | None = None
    y_columns: list[str] = Field(default_factory=list)
    series_column: str | None = None
    rationale: str = "Presentation selected from the returned evidence shape."

    @model_validator(mode="before")
    @classmethod
    def normalize_presentation(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        display = str(normalized.get("display", "table")).lower()
        chart_type = normalized.get("chart_type")
        if display in {"line", "bar", "stacked", "stacked_bar", "column"}:
            chart_type = display
            display = "chart"
        chart_aliases = {
            "stacked": "stacked_bar",
            "100% stacked": "stacked_bar",
            "100%_stacked": "stacked_bar",
            "column": "bar",
            "area": "line",
        }
        normalized["display"] = display
        if chart_type is not None:
            normalized["chart_type"] = chart_aliases.get(str(chart_type).lower(), chart_type)
        y_columns = normalized.get("y_columns")
        if y_columns is None:
            normalized["y_columns"] = []
        elif isinstance(y_columns, str):
            normalized["y_columns"] = [y_columns]
        return normalized


class AnswerSpec(BaseModel):
    """Grounded final response contract."""

    title: str
    answer: str
    kpis: list[KPIValue] = Field(default_factory=list)
    presentation: PresentationSpec
    caveats: list[str] = Field(default_factory=list)


class GroundedResponse(BaseModel):
    """Result critic and final answer share one grounded model turn."""

    review: ResultReview
    answer: AnswerSpec | None = None


@dataclass(slots=True)
class Metric:
    label: str
    value: str
    help: str | None = None


@dataclass(slots=True)
class ResultSection:
    title: str
    data: pd.DataFrame
    display: Literal["line", "bar", "stacked", "table"] = "table"
    x: str | None = None
    y: list[str] = field(default_factory=list)
    color: str | None = None
    value_label: str | None = None
    note: str | None = None


@dataclass(slots=True)
class AnalysisResult:
    question: str
    tool: ToolName
    title: str
    takeaway: str
    interpretation: str
    data_cutoff: str
    metrics: list[Metric] = field(default_factory=list)
    sections: list[ResultSection] = field(default_factory=list)
    sql: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    route: str = "verified local analysis"
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
