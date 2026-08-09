from __future__ import annotations

import pandas as pd

from portfolio_agent.analytics import TrendDirection, TrendFacts, analyze_trend
from portfolio_agent.evidence.resolver import ResolvedClaims
from portfolio_agent.models import (
    AnalysisKind,
    AnalysisResult,
    AnswerabilityLevel,
    ClaimType,
    EvidenceClaim,
    SemanticPlan,
)
from portfolio_agent.semantic.response_registry import RESPONSE_CAPABILITIES

from .models import GroundedAnswerPlan, GroundedFact


def _claim_from_fact(
    fact: GroundedFact,
    *,
    route: str,
    claim_type: ClaimType = ClaimType.ANALYSIS_FINDING,
) -> EvidenceClaim:
    if fact.kind == "limitation":
        claim_type = ClaimType.LIMITATION
    return EvidenceClaim(
        key=fact.fact_id,
        level=fact.level,
        claim=fact.text,
        value=fact.values or None,
        claim_type=claim_type,
        dependency_fact_ids=[fact.fact_id],
        semantics=dict(fact.values),
        provenance={"route": route},
    )


def _trend_claim(
    trend: TrendFacts,
    *,
    route: str,
    window_months: int | None = None,
) -> EvidenceClaim:
    dependencies = [trend.fact_id]
    semantics = {
        "metric": trend.metric,
        "scope": trend.scope,
        "start_date": trend.start_date,
        "end_date": trend.end_date,
        "start_value": trend.start_value,
        "end_value": trend.end_value,
        "signed_change": str(trend.signed_change) if trend.signed_change is not None else None,
        "magnitude": str(trend.change_magnitude) if trend.change_magnitude is not None else None,
        "direction": trend.overall_direction.value,
        "unit": trend.change_unit,
        "precision": trend.display_precision,
        "formatted_start": trend.formatted_start,
        "formatted_end": trend.formatted_end,
        "formatted_signed": trend.formatted_change,
        "formatted_natural": trend.formatted_natural_change,
        "shape": trend.shape.value,
        "monotonic": trend.monotonic,
    }
    if window_months is not None:
        semantics["window_months"] = window_months
        dependencies.append("comparison.window")
    direction = {
        TrendDirection.UP: "increased",
        TrendDirection.DOWN: "decreased",
        TrendDirection.FLAT: "was effectively unchanged",
        TrendDirection.UNKNOWN: "could not be compared",
    }[trend.overall_direction]
    if trend.scope == "comparison":
        claim_text = (
            f"Over the {window_months}-month comparison window, {trend.metric} {direction} "
            f"from {trend.formatted_start} on {trend.start_date} to {trend.formatted_end} "
            f"on {trend.end_date}; the signed change is {trend.formatted_change}."
        )
        claim_type = ClaimType.TREND_CHANGE
    else:
        claim_text = (
            f"Across the available history, {trend.metric} has shape {trend.shape.value}, "
            f"from {trend.formatted_start} on {trend.start_date} to {trend.formatted_end} "
            f"on {trend.end_date}."
        )
        claim_type = ClaimType.TREND_HISTORY
    return EvidenceClaim(
        key=trend.fact_id,
        level=AnswerabilityLevel.PROVEN_FROM_DATA,
        claim=claim_text,
        claim_type=claim_type,
        dependency_fact_ids=dependencies,
        semantics=semantics,
        provenance={"route": route},
    )


def _enrich_claim(claim: EvidenceClaim, *, route: str) -> EvidenceClaim:
    semantics = dict(claim.semantics)
    if not semantics and isinstance(claim.value, dict):
        semantics = dict(claim.value)
    return claim.model_copy(update={
        "semantics": semantics,
        "provenance": {**claim.provenance, "route": route},
    })


def _metric_label(column: str) -> str:
    label = column.replace("_pct", "").replace("_", " ")
    return (
        label.replace("par0", "PAR0+")
        .replace("par30", "PAR30+")
        .replace("par60", "PAR60+")
        .replace("loan", "loan-count")
        .title()
        .replace("Par", "PAR")
    )


def _presentation(plan: SemanticPlan, allowed: tuple[str, ...]) -> str:
    requested = {
        "line": "line_chart",
        "bar": "bar_chart",
        "stacked_bar": "stacked_bar",
        "table": "table",
        "kpi": "kpi",
        "auto": "summary",
    }[plan.presentation]
    return requested if requested in allowed else allowed[0]


def _governed_metric_facts(data: pd.DataFrame, data_cutoff: str) -> list[GroundedFact]:
    latest = data.iloc[-1]
    facts = [GroundedFact(
        fact_id="snapshot.date",
        text=f"The latest verified reporting date is {data_cutoff}.",
        values={"date": data_cutoff},
    )]
    for column in data.columns:
        name = str(column)
        if not name.endswith("_pct"):
            continue
        value = float(latest[column])
        facts.append(GroundedFact(
            fact_id=f"snapshot.{name}",
            text=f"{_metric_label(name)} is {value:.2f}% as of {data_cutoff}.",
            values={"metric": name, "value": value, "unit": "pct", "date": data_cutoff},
        ))
    return facts


def _contribution_facts(data: pd.DataFrame, data_cutoff: str) -> list[GroundedFact]:
    rescheduled = data[data["schedule"] == "Rescheduled"].iloc[0]
    total_late_loans = int(data["late_loans"].sum())
    total_late_exposure = float(data["late_exposure"].sum())
    return [
        GroundedFact(
            fact_id="contribution.loan_count",
            text=(
                f"Rescheduled loans account for {int(rescheduled['late_loans'])} of "
                f"{total_late_loans} currently late loans, or "
                f"{float(rescheduled['share_late_loans_pct']):.2f}%."
            ),
            values={
                "rescheduled_late_loans": int(rescheduled["late_loans"]),
                "total_late_loans": total_late_loans,
                "share_pct": float(rescheduled["share_late_loans_pct"]),
                "date": data_cutoff,
            },
        ),
        GroundedFact(
            fact_id="contribution.exposure",
            text=(
                f"Rescheduled loans contribute KES {float(rescheduled['late_exposure']):,.0f} of "
                f"KES {total_late_exposure:,.0f} currently late exposure, or "
                f"{float(rescheduled['share_late_exposure_pct']):.2f}%."
            ),
            values={
                "rescheduled_late_exposure": float(rescheduled["late_exposure"]),
                "total_late_exposure": total_late_exposure,
                "share_pct": float(rescheduled["share_late_exposure_pct"]),
                "currency": "KES",
                "date": data_cutoff,
            },
        ),
        GroundedFact(
            fact_id="contribution.noncausal",
            text="These figures measure observed contribution to PAR, not causal impact.",
            kind="limitation",
        ),
    ]


def build_governed_answer_plan(
    semantic_plan: SemanticPlan,
    data: pd.DataFrame,
    data_cutoff: str,
    title: str,
    verified_summary: str,
) -> GroundedAnswerPlan:
    capability = RESPONSE_CAPABILITIES.capability(semantic_plan)
    facts = [GroundedFact(
        fact_id="governed.verified_summary",
        text=verified_summary,
        values={"date": data_cutoff},
    )]
    full_history = []
    comparisons = []

    if semantic_plan.analysis == AnalysisKind.RESCHEDULED_PAR_CONTRIBUTION:
        facts.extend(_contribution_facts(data, data_cutoff))
        required = ["contribution.loan_count", "contribution.exposure"]
        optional = ["contribution.noncausal", "governed.verified_summary"]
    elif semantic_plan.analysis == AnalysisKind.PAR_TREND and "record_date" in data.columns:
        facts.extend(_governed_metric_facts(data, data_cutoff))
        facts.append(GroundedFact(
            fact_id="comparison.window",
            text=f"The documented comparison window is {semantic_plan.comparison_months} months.",
            values={"months": semantic_plan.comparison_months},
        ))
        metric_columns = [str(column) for column in data.columns if str(column).endswith("_pct")]
        dates = data["record_date"].astype(str).tolist()
        latest_date = pd.Timestamp(dates[-1])
        prior_date = (latest_date - pd.DateOffset(months=semantic_plan.comparison_months)).strftime("%Y-%m-%d")
        prior_rows = data[data["record_date"].astype(str) == prior_date]
        for column in metric_columns:
            full_history.append(analyze_trend(
                fact_id=f"trend.full.{column}",
                metric=_metric_label(column),
                dates=dates,
                values=data[column].tolist(),
                epsilon=0.005,
                scope="full_history",
                unit="pct",
            ))
            if not prior_rows.empty:
                comparisons.append(analyze_trend(
                    fact_id=f"trend.comparison.{column}",
                    metric=_metric_label(column),
                    dates=[prior_date, dates[-1]],
                    values=[prior_rows.iloc[0][column], data.iloc[-1][column]],
                    epsilon=0.005,
                    scope="comparison",
                    unit="pct",
                ))
        required = [item.fact_id for item in comparisons] or [item.fact_id for item in full_history]
        optional = [
            "governed.verified_summary",
            "snapshot.date",
            "comparison.window",
            *[item.fact_id for item in facts if item.fact_id.startswith("snapshot.") and item.fact_id != "snapshot.date"],
            *[item.fact_id for item in full_history if item.fact_id not in required],
        ]
    else:
        required = ["governed.verified_summary"]
        optional = []

    route = "GOVERNED_METRIC"
    fact_claims = [
        _claim_from_fact(
            fact,
            route=route,
            claim_type=(
                ClaimType.CONTRIBUTION
                if fact.fact_id.startswith("contribution.")
                else ClaimType.SNAPSHOT
                if fact.fact_id.startswith("snapshot.")
                else ClaimType.FACT
            ),
        )
        for fact in facts
    ]
    trend_claims = [
        *[_trend_claim(item, route=route) for item in full_history],
        *[
            _trend_claim(
                item,
                route=route,
                window_months=semantic_plan.comparison_months,
            )
            for item in comparisons
        ],
    ]
    claims = [*fact_claims, *trend_claims]
    claim_by_dependency = {
        dependency: claim.claim_id
        for claim in claims
        for dependency in claim.dependency_fact_ids
        if dependency != "comparison.window" or claim.key == "comparison.window"
    }
    required_claim_ids = [
        claim_by_dependency[item]
        for item in required
        if item in claim_by_dependency
    ]
    optional_claim_ids = [
        claim_by_dependency[item]
        for item in optional
        if item in claim_by_dependency and claim_by_dependency[item] not in required_claim_ids
    ]

    return GroundedAnswerPlan(
        title=title,
        answer_type=capability.answer_type,
        answer_target=capability.answer_target,
        claims=claims,
        facts=facts,
        full_history_trends=full_history,
        comparison_trends=comparisons,
        required_claim_ids=list(dict.fromkeys(required_claim_ids)),
        optional_claim_ids=list(dict.fromkeys(optional_claim_ids)),
        primary_claim_ids=list(dict.fromkeys(required_claim_ids)),
        presentation_options=list(capability.presentation_options),
        presentation_recommendation=_presentation(semantic_plan, capability.presentation_options),
        allow_model_verbalization=True,
    )


def _section(result: AnalysisResult, title: str) -> pd.DataFrame:
    return next(section.data for section in result.sections if section.title == title)


def _trusted_facts(plan: SemanticPlan, result: AnalysisResult) -> tuple[list[GroundedFact], list[str]]:
    facts = [GroundedFact(fact_id="workflow.verified_summary", text=result.takeaway)]
    required: list[str] = []
    if plan.analysis == AnalysisKind.PAR_DRIVER:
        overview = _section(result, "Portfolio comparison").sort_values("record_date")
        prior, current = overview.iloc[0], overview.iloc[-1]
        impacts = _section(result, "Reconciled driver impact")
        originators = impacts[impacts["dimension"] == "Originator"]
        top = originators.sort_values("driver_impact_pp", ascending=False).iloc[0]
        audit = _section(result, "Contribution audit")
        portfolio_rates = (
            audit[["record_date", "portfolio_par0_exposure_pct"]]
            .drop_duplicates()
            .sort_values("record_date")
        )
        prior_exposure_par = float(portfolio_rates.iloc[0]["portfolio_par0_exposure_pct"])
        current_exposure_par = float(portfolio_rates.iloc[-1]["portfolio_par0_exposure_pct"])
        branch = audit[(audit["dimension"] == "Originator") & (audit["segment"] == "Branch Kenya")].sort_values("record_date")
        branch_prior, branch_current = branch.iloc[0], branch.iloc[-1]
        portfolio_change = current_exposure_par - prior_exposure_par
        facts.extend([
            GroundedFact(
                fact_id="driver.portfolio_movement",
                text=(f"Between {prior['record_date']} and {current['record_date']}, active loans fell from "
                      f"{int(prior['active_loans'])} to {int(current['active_loans'])}; loan-count PAR0+ moved "
                      f"from {float(prior['par0_loan_pct']):.1f}% to {float(current['par0_loan_pct']):.1f}% and "
                      f"exposure PAR0+ moved from {prior_exposure_par:.2f}% to "
                      f"{current_exposure_par:.2f}% ({portfolio_change:+.2f} percentage points)."),
                values={
                    "start_date": str(prior["record_date"]),
                    "end_date": str(current["record_date"]),
                    "active_loans_start": int(prior["active_loans"]),
                    "active_loans_end": int(current["active_loans"]),
                    "par0_loan_start_pct": float(prior["par0_loan_pct"]),
                    "par0_loan_end_pct": float(current["par0_loan_pct"]),
                    "par0_exposure_start_pct": prior_exposure_par,
                    "par0_exposure_end_pct": current_exposure_par,
                    "par0_exposure_change_pp": round(portfolio_change, 2),
                },
            ),
            GroundedFact(
                fact_id="driver.top_originator",
                text=(f"{top['segment']} had the largest positive originator contribution change at "
                      f"{float(top['driver_impact_pp']):+.2f} percentage points."),
                values={
                    "segment": str(top["segment"]),
                    "driver_impact_pp": round(float(top["driver_impact_pp"]), 2),
                },
            ),
            GroundedFact(
                fact_id="driver.branch_kenya",
                text=(f"Branch Kenya's loan-count PAR0+ increased from "
                      f"{float(branch_prior['par0_loan_pct']):.1f}% to {float(branch_current['par0_loan_pct']):.1f}%, "
                      f"while its reconciled exposure contribution changed by "
                      f"{float(impacts[(impacts['dimension']=='Originator') & (impacts['segment']=='Branch Kenya')].iloc[0]['driver_impact_pp']):+.2f} percentage points."),
                values={
                    "segment": "Branch Kenya",
                    "par0_loan_start_pct": float(branch_prior["par0_loan_pct"]),
                    "par0_loan_end_pct": float(branch_current["par0_loan_pct"]),
                    "driver_impact_pp": round(float(
                        impacts[(impacts["dimension"] == "Originator") &
                                (impacts["segment"] == "Branch Kenya")]
                        .iloc[0]["driver_impact_pp"]
                    ), 2),
                },
            ),
            GroundedFact(
                fact_id="driver.rescheduled_mix",
                text=(f"The active rescheduled-loan mix increased from "
                      f"{float(prior['rescheduled_active_pct']):.1f}% to {float(current['rescheduled_active_pct']):.1f}%."),
                values={
                    "start_pct": float(prior["rescheduled_active_pct"]),
                    "end_pct": float(current["rescheduled_active_pct"]),
                },
            ),
        ])
        required = [
            "driver.portfolio_movement", "driver.top_originator",
            "driver.branch_kenya", "driver.rescheduled_mix",
        ]
    elif plan.analysis == AnalysisKind.RESCHEDULE_PERFORMANCE:
        terminal = _section(result, "Resolved-loan outcomes").set_index("schedule")
        original = terminal.loc["Original schedule"]
        rescheduled = terminal.loc["Rescheduled"]
        facts.extend([
            GroundedFact(
                fact_id="performance.writeoff",
                text=(f"Among resolved loans, the write-off rate is "
                      f"{float(rescheduled['writeoff_rate_pct']):.1f}% for rescheduled loans versus "
                      f"{float(original['writeoff_rate_pct']):.1f}% for original-schedule loans."),
                values={
                    "rescheduled_writeoff_rate_pct": float(rescheduled["writeoff_rate_pct"]),
                    "original_writeoff_rate_pct": float(original["writeoff_rate_pct"]),
                },
            ),
            GroundedFact(
                fact_id="performance.paid_due",
                text=(f"Weighted paid-to-due is {float(rescheduled['weighted_paid_due_pct']):.1f}% for "
                      f"rescheduled loans versus {float(original['weighted_paid_due_pct']):.1f}% for "
                      "original-schedule loans."),
                values={
                    "rescheduled_weighted_paid_due_pct": float(rescheduled["weighted_paid_due_pct"]),
                    "original_weighted_paid_due_pct": float(original["weighted_paid_due_pct"]),
                },
            ),
            GroundedFact(
                fact_id="performance.longitudinal_support",
                text="Month-on-book collection and lateness evidence is available alongside terminal outcomes to reduce right-censoring bias.",
            ),
        ])
        required = ["performance.writeoff", "performance.paid_due"]
    return facts, required


def _material_limitations(items: list[str]) -> list[GroundedFact]:
    markers = ("causal", "cannot", "lacks", "no effective date", "look-ahead", "right-censor")
    selected = [item for item in items if any(marker in item.lower() for marker in markers)]
    return [GroundedFact(
        fact_id=f"limitation.{index}",
        text=text,
        level=AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
        kind="limitation",
    ) for index, text in enumerate(selected, start=1)]


def build_claim_answer_plan(
    semantic_plan: SemanticPlan,
    resolved: ResolvedClaims,
    *,
    title: str,
    workflow_summary: str,
    limitations: list[str],
    allow_model_verbalization: bool,
    analysis_result: AnalysisResult | None = None,
) -> GroundedAnswerPlan:
    capability = RESPONSE_CAPABILITIES.capability(semantic_plan)
    if analysis_result is None:
        facts = [GroundedFact(fact_id="workflow.verified_summary", text=workflow_summary)]
        workflow_required: list[str] = []
    else:
        facts, workflow_required = _trusted_facts(semantic_plan, analysis_result)
    limitation_facts = _material_limitations(limitations)
    route = "TRUSTED_ANALYSIS"
    resolved_claims = [
        _enrich_claim(claim, route=route)
        for claim in [resolved.primary, *resolved.supporting]
    ]
    generated_claims = [
        *[_claim_from_fact(fact, route=route) for fact in facts],
        *[_claim_from_fact(fact, route=route) for fact in limitation_facts],
    ]
    claims = [*resolved_claims, *generated_claims]
    primary_id = resolved.primary.claim_id
    required = [
        primary_id,
        *[claim.claim_id for claim in resolved.required_supporting],
        *[f"claim.{fact_id}" for fact_id in workflow_required],
    ]
    optional = [
        *[claim.claim_id for claim in resolved.optional_supporting],
        *[
            f"claim.{fact.fact_id}"
            for fact in facts
            if fact.fact_id not in workflow_required
        ],
        *[f"claim.{fact.fact_id}" for fact in limitation_facts],
    ]
    return GroundedAnswerPlan(
        title=title,
        answer_type=capability.answer_type,
        answer_target=capability.answer_target,
        claims=claims,
        facts=facts,
        limitation_facts=limitation_facts,
        methodology=limitations,
        required_claim_ids=list(dict.fromkeys(required)),
        optional_claim_ids=list(dict.fromkeys(item for item in optional if item not in required)),
        primary_claim_ids=[primary_id],
        presentation_options=list(capability.presentation_options),
        presentation_recommendation=_presentation(semantic_plan, capability.presentation_options),
        allow_model_verbalization=allow_model_verbalization,
    )
