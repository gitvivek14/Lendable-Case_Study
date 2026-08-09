from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from portfolio_agent.models import (
    AnalysisKind,
    AnswerabilityLevel,
    EvidenceClaim,
    SemanticPlan,
)


LABELS = {
    AnswerabilityLevel.PROVEN_FROM_DATA: "What the data shows",
    AnswerabilityLevel.INFERRED_FROM_DATA: "Supporting inference",
    AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA: "Data limitation",
}


def render_evidence_claims(claims: Iterable[EvidenceClaim]) -> str:
    """Render backend-owned claims with wording determined by provenance level."""

    paragraphs: list[str] = []
    for claim in claims:
        paragraphs.append(f"**{LABELS[claim.level]}:** {claim.claim}")
    return "\n\n".join(paragraphs)


def render_governed_summary(
    plan: SemanticPlan,
    data: pd.DataFrame,
    data_cutoff: str,
) -> str:
    """Inject required governed facts from result columns, never from model prose."""

    if data.empty:
        return f"**Verified evidence:** Data through {data_cutoff}."

    if plan.analysis == AnalysisKind.PAR_TREND:
        latest = data.iloc[-1]
        reporting_date = str(latest.get("record_date", data_cutoff))
        metrics: list[str] = []
        for threshold in plan.thresholds:
            values: list[str] = []
            loan_column = f"par{threshold}_loan_pct"
            customer_column = f"par{threshold}_customer_pct"
            exposure_column = f"par{threshold}_exposure_pct"
            if loan_column in data.columns:
                values.append(f"{float(latest[loan_column]):.1f}% by loan count")
            if customer_column in data.columns:
                values.append(f"{float(latest[customer_column]):.1f}% by customer count")
            if exposure_column in data.columns:
                values.append(f"{float(latest[exposure_column]):.1f}% by exposure")
            if values:
                metrics.append(f"PAR{threshold}+ is " + " and ".join(values))
        detail = "; ".join(metrics) or "the requested governed PAR series was returned"
        return f"**Verified snapshot ({reporting_date}):** {detail}."

    if plan.analysis == AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION:
        rescheduled = data[data["schedule"] == "Rescheduled"].iloc[0]
        total_loans = int(data["late_loans"].sum())
        total_exposure = float(data["late_exposure"].sum())
        return (
            f"**Verified snapshot ({data_cutoff}):** Rescheduled loans are "
            f"{int(rescheduled['late_loans'])} of {total_loans} currently late loans "
            f"({float(rescheduled['share_late_loans_pct']):.1f}%) and KES "
            f"{float(rescheduled['late_exposure']):,.0f} of KES {total_exposure:,.0f} "
            f"late exposure ({float(rescheduled['share_late_exposure_pct']):.1f}%)."
        )

    return f"**Verified governed evidence:** Results use data through {data_cutoff}."
