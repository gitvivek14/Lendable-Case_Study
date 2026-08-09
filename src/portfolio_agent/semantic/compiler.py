from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from portfolio_agent.models import (
    AnalysisKind,
    MetricBasis,
    PresentationSpec,
    SemanticDimension,
    SemanticPlan,
    TimeScopeType,
)
from portfolio_agent.safety import validate_readonly_sql

from .registry import REGISTRY


class SemanticCompilationError(ValueError):
    pass


@dataclass(slots=True)
class CompiledQuery:
    sql: str
    params: dict[str, Any]
    contract: str
    required_columns: set[str]
    presentation: PresentationSpec
    title: str
    assumptions: list[str] = field(default_factory=list)

    def validate_result(self, data: pd.DataFrame) -> None:
        if data.empty:
            raise SemanticCompilationError("The governed query returned no evidence.")
        missing = self.required_columns - {str(column) for column in data.columns}
        if missing:
            raise SemanticCompilationError(
                f"Governed result is missing compiler-owned columns: {', '.join(sorted(missing))}."
            )
        percentage_columns = [
            column for column in data.columns if str(column).endswith("_pct")
        ]
        for column in percentage_columns:
            values = pd.to_numeric(data[column], errors="coerce").dropna()
            if ((values < 0) | (values > 100)).any():
                raise SemanticCompilationError(
                    f"Governed percentage column {column} is outside 0..100."
                )
        if self.contract == "rescheduled_par_contribution":
            for column in ("share_late_loans_pct", "share_late_exposure_pct"):
                values = pd.to_numeric(data[column], errors="coerce")
                if values.isna().any() or abs(float(values.sum()) - 100.0) > 0.2:
                    raise SemanticCompilationError(
                        f"{column} does not reconcile to 100%."
                    )


class SemanticCompiler:
    """Build canonical SQL from metric, basis, dimensions, filters, and time scope."""

    def compile(self, plan: SemanticPlan, data_cutoff: str) -> CompiledQuery:
        if plan.analysis == AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION:
            return self._compile_rescheduled_contribution(plan, data_cutoff)
        if plan.analysis in {AnalysisKind.PAR_TREND, AnalysisKind.PAR_COMPARISON}:
            return self._compile_par(plan, data_cutoff)
        raise SemanticCompilationError(
            f"Analysis {plan.analysis.value} is not supported by the governed compiler."
        )

    def _base_ctes(
        self, plan: SemanticPlan, data_cutoff: str
    ) -> tuple[str, dict[str, Any]]:
        params: dict[str, Any] = {}
        filter_sql: list[str] = []
        if plan.filters.originator is not None:
            filter_sql.append("l.originator_name = :originator")
            params["originator"] = plan.filters.originator
        if plan.filters.product_type is not None:
            filter_sql.append("l.product_type = :product_type")
            params["product_type"] = plan.filters.product_type
        if plan.filters.rescheduled is not None:
            filter_sql.append("COALESCE(l.reschedule_flag, 0) = :rescheduled")
            params["rescheduled"] = int(plan.filters.rescheduled)

        if plan.time_scope.type == TimeScopeType.CURRENT:
            params["as_of"] = plan.time_scope.end or data_cutoff
            history_filter = "WHERE h.record_date <= :as_of"
            base_conditions = [
                "h.rn = 1",
                "h.status NOT IN ('Paid-off', 'Write-off')",
                *filter_sql,
            ]
            prefix = f"""
ranked AS (
    SELECT h.*,
           ROW_NUMBER() OVER (
               PARTITION BY h.loan_id
               ORDER BY h.record_date DESC, h.month_on_book DESC
           ) AS rn
    FROM history h
    {history_filter}
),
base AS (
    SELECT
        h.loan_id,
        h.record_date,
        h.month_on_book,
        h.amount_due,
        h.amount_paid,
        h.days_late,
        h.status,
        l.customer_id,
        l.originator_name AS originator,
        l.product_type,
        COALESCE(l.reschedule_flag, 0) AS rescheduled,
        CASE COALESCE(l.reschedule_flag, 0)
            WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule'
        END AS schedule,
        SUBSTR(l.begin_date, 1, 7) AS vintage,
        CASE
            WHEN h.days_late >= 60 THEN '60+ days'
            WHEN h.days_late >= 30 THEN '30-59 days'
            WHEN h.days_late > 0 THEN '1-29 days'
            ELSE 'Current'
        END AS aging_band,
        MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM ranked h
    JOIN loans l ON l.loan_id = h.loan_id
    WHERE {' AND '.join(base_conditions)}
)
"""
            return prefix, params

        conditions = ["h.status NOT IN ('Paid-off', 'Write-off')", *filter_sql]
        if plan.time_scope.type == TimeScopeType.TRAILING_MONTHS:
            cutoff = pd.Timestamp(plan.time_scope.end or data_cutoff)
            start = cutoff - pd.DateOffset(months=int(plan.time_scope.value or 12))
            conditions.append("h.record_date >= :start_date")
            conditions.append("h.record_date <= :end_date")
            params["start_date"] = start.strftime("%Y-%m-%d")
            params["end_date"] = cutoff.strftime("%Y-%m-%d")
        if plan.time_scope.start:
            conditions.append("h.record_date >= :start_date")
            params["start_date"] = plan.time_scope.start
        if plan.time_scope.end:
            conditions.append("h.record_date <= :end_date")
            params["end_date"] = plan.time_scope.end
        prefix = f"""
base AS (
    SELECT
        h.loan_id,
        h.record_date,
        h.month_on_book,
        h.amount_due,
        h.amount_paid,
        h.days_late,
        h.status,
        l.customer_id,
        l.originator_name AS originator,
        l.product_type,
        COALESCE(l.reschedule_flag, 0) AS rescheduled,
        CASE COALESCE(l.reschedule_flag, 0)
            WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule'
        END AS schedule,
        SUBSTR(l.begin_date, 1, 7) AS vintage,
        CASE
            WHEN h.days_late >= 60 THEN '60+ days'
            WHEN h.days_late >= 30 THEN '30-59 days'
            WHEN h.days_late > 0 THEN '1-29 days'
            ELSE 'Current'
        END AS aging_band,
        MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
    WHERE {' AND '.join(conditions)}
)
"""
        return prefix, params

    def _compile_par(self, plan: SemanticPlan, data_cutoff: str) -> CompiledQuery:
        prefix, params = self._base_ctes(plan, data_cutoff)
        dimensions = plan.dimensions or [SemanticDimension.RECORD_DATE]
        dimension_columns = [REGISTRY.dimensions[item].column for item in dimensions]
        selects = [*dimension_columns, "COUNT(*) AS active_loans",
                   "COUNT(DISTINCT customer_id) AS active_customers",
                   "ROUND(SUM(exposure), 2) AS active_exposure"]
        required = {*dimension_columns, "active_loans", "active_customers", "active_exposure"}
        bases = plan.bases or [MetricBasis.EXPOSURE]
        thresholds = plan.thresholds or [0]
        for threshold in thresholds:
            condition = REGISTRY.thresholds[threshold]
            label = f"par{threshold}"
            if MetricBasis.LOAN_COUNT in bases:
                column = f"{label}_loan_pct"
                selects.append(
                    f"ROUND(100.0 * SUM({condition}) / NULLIF(COUNT(*), 0), 2) AS {column}"
                )
                required.add(column)
            if MetricBasis.CUSTOMER_COUNT in bases:
                column = f"{label}_customer_pct"
                selects.append(
                    "ROUND(100.0 * COUNT(DISTINCT CASE WHEN "
                    f"{condition} THEN customer_id END) / "
                    f"NULLIF(COUNT(DISTINCT customer_id), 0), 2) AS {column}"
                )
                required.add(column)
            if MetricBasis.EXPOSURE in bases:
                column = f"{label}_exposure_pct"
                selects.append(
                    "ROUND(100.0 * SUM(CASE WHEN "
                    f"{condition} THEN exposure ELSE 0 END) / "
                    f"NULLIF(SUM(exposure), 0), 2) AS {column}"
                )
                required.add(column)

        group_sql = f"GROUP BY {', '.join(dimension_columns)}" if dimension_columns else ""
        order_sql = f"ORDER BY {', '.join(dimension_columns)}" if dimension_columns else ""
        sql = f"""
WITH {prefix}
SELECT
    {', '.join(selects)}
FROM base
{group_sql}
{order_sql}
"""
        safe_sql = validate_readonly_sql(sql)
        y_columns = [
            column for column in required if column.endswith("_pct")
        ]
        presentation = PresentationSpec(
            display="chart" if dimension_columns else "table",
            chart_type="line" if SemanticDimension.RECORD_DATE in dimensions else "bar",
            x_column=dimension_columns[0] if dimension_columns else None,
            y_columns=sorted(y_columns),
            rationale="Deterministic presentation for a governed PAR metric result.",
        )
        return CompiledQuery(
            sql=safe_sql,
            params=params,
            contract="par_metric",
            required_columns=required,
            presentation=presentation,
            title="Portfolio at risk trend" if plan.analysis == AnalysisKind.PAR_TREND
            else "Portfolio at risk comparison",
            assumptions=[
                "PAR and active-portfolio formulas were compiled from the versioned semantic registry.",
                "Historical trends calculate the active population independently at each reporting date.",
            ],
        )

    def _compile_rescheduled_contribution(
        self, plan: SemanticPlan, data_cutoff: str
    ) -> CompiledQuery:
        prefix, params = self._base_ctes(plan, data_cutoff)
        sql = f"""
WITH {prefix},
grouped AS (
    SELECT
        schedule,
        COUNT(*) AS active_loans,
        ROUND(SUM(exposure), 2) AS active_exposure,
        SUM(days_late > 0) AS late_loans,
        ROUND(SUM(CASE WHEN days_late > 0 THEN exposure ELSE 0 END), 2)
            AS late_exposure
    FROM base
    GROUP BY schedule
)
SELECT
    schedule,
    active_loans,
    active_exposure,
    late_loans,
    late_exposure,
    ROUND(100.0 * active_loans / NULLIF(SUM(active_loans) OVER (), 0), 2)
        AS active_loan_share_pct,
    ROUND(100.0 * active_exposure / NULLIF(SUM(active_exposure) OVER (), 0), 2)
        AS active_exposure_share_pct,
    ROUND(100.0 * late_loans / NULLIF(SUM(late_loans) OVER (), 0), 2)
        AS share_late_loans_pct,
    ROUND(100.0 * late_exposure / NULLIF(SUM(late_exposure) OVER (), 0), 2)
        AS share_late_exposure_pct
FROM grouped
ORDER BY schedule DESC
"""
        required = {
            "schedule", "active_loans", "active_exposure", "late_loans",
            "late_exposure", "active_loan_share_pct", "active_exposure_share_pct",
            "share_late_loans_pct", "share_late_exposure_pct",
        }
        return CompiledQuery(
            sql=validate_readonly_sql(sql),
            params=params,
            contract="rescheduled_par_contribution",
            required_columns=required,
            presentation=PresentationSpec(
                display="chart",
                chart_type="stacked_bar",
                x_column="basis",
                y_columns=["share_pct"],
                series_column="schedule",
                rationale="A 100% stacked contribution view shows count and exposure shares.",
            ),
            title="Rescheduled contribution to current PAR",
            assumptions=[
                "Currently late means days_late > 0 after latest-per-loan snapshot selection.",
                "Both loan-count and exposure contribution are compiler-owned required outputs.",
            ],
        )
