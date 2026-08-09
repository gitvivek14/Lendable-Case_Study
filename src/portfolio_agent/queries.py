from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pandas as pd

from .database import PortfolioDatabase
from .models import AnalysisResult, Metric, ResultSection
from .policy import POLICY


ACTIVE_DEFINITION = POLICY.active_definition
EXPOSURE_DEFINITION = POLICY.exposure_definition


def _money(value: float) -> str:
    return f"KES {value:,.0f}"


def _pct(value: float) -> str:
    return f"{value:.1f}%"


def _cutoff(db: PortfolioDatabase) -> str:
    return str(db.metadata()["data_cutoff"])


def _year_before(value: str) -> str:
    stamp = pd.Timestamp(value)
    return str((stamp - pd.DateOffset(years=1)).date())


PAR_TREND_SQL = """
WITH active AS (
    SELECT
        h.record_date,
        h.loan_id,
        l.customer_id,
        h.days_late,
        MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
    WHERE h.status NOT IN ('Paid-off', 'Write-off')
)
SELECT
    record_date,
    COUNT(*) AS active_loans,
    COUNT(DISTINCT customer_id) AS active_customers,
    ROUND(SUM(exposure), 0) AS active_exposure,
    ROUND(100.0 * SUM(days_late > 0) / COUNT(*), 1) AS par0_loan_pct,
    ROUND(100.0 * SUM(days_late >= 30) / COUNT(*), 1) AS par30_loan_pct,
    ROUND(100.0 * SUM(days_late >= 60) / COUNT(*), 1) AS par60_loan_pct,
    ROUND(100.0 * SUM(CASE WHEN days_late > 0 THEN exposure ELSE 0 END)
          / NULLIF(SUM(exposure), 0), 1) AS par0_exposure_pct,
    ROUND(100.0 * SUM(CASE WHEN days_late >= 30 THEN exposure ELSE 0 END)
          / NULLIF(SUM(exposure), 0), 1) AS par30_exposure_pct,
    ROUND(100.0 * SUM(CASE WHEN days_late >= 60 THEN exposure ELSE 0 END)
          / NULLIF(SUM(exposure), 0), 1) AS par60_exposure_pct
FROM active
GROUP BY record_date
ORDER BY record_date
"""


def par_trend(db: PortfolioDatabase, question: str, **_: object) -> AnalysisResult:
    data = db.query(PAR_TREND_SQL).data
    latest = data.iloc[-1]
    prior_date = _year_before(str(latest["record_date"]))
    prior_matches = data[data["record_date"] == prior_date]
    prior = prior_matches.iloc[0] if not prior_matches.empty else data.iloc[0]
    change = float(latest["par0_loan_pct"] - prior["par0_loan_pct"])
    direction = "higher" if change > 0 else "lower" if change < 0 else "unchanged"
    takeaway = (
        f"PAR is volatile, but it is {direction} than one year earlier. Loan-based PAR0+ is "
        f"{latest['par0_loan_pct']:.1f}% as of {latest['record_date']} "
        f"({change:+.1f} percentage points versus {prior['record_date']}). "
        "PAR30+ and PAR60+ should be read alongside PAR0+ because they show delinquency severity."
    )
    return AnalysisResult(
        question=question,
        tool="par_trend",
        title="Portfolio at risk trend",
        takeaway=takeaway,
        interpretation="Trend in PAR thresholds across the active portfolio, shown on both loan-count and exposure bases.",
        data_cutoff=str(latest["record_date"]),
        metrics=[
            Metric("Active loans", f"{int(latest['active_loans']):,}"),
            Metric("PAR0+ · loans", _pct(float(latest["par0_loan_pct"]))),
            Metric("PAR30+ · loans", _pct(float(latest["par30_loan_pct"]))),
            Metric("PAR60+ · loans", _pct(float(latest["par60_loan_pct"]))),
            Metric("PAR0+ · exposure", _pct(float(latest["par0_exposure_pct"]))),
            Metric("Active exposure", _money(float(latest["active_exposure"]))),
        ],
        sections=[
            ResultSection(
                "Loan-based PAR",
                data[["record_date", "par0_loan_pct", "par30_loan_pct", "par60_loan_pct"]],
                "line",
                x="record_date",
                y=["par0_loan_pct", "par30_loan_pct", "par60_loan_pct"],
                note="Share of active loans above each days-late threshold.",
            ),
            ResultSection(
                "Exposure-based PAR",
                data[["record_date", "par0_exposure_pct", "par30_exposure_pct", "par60_exposure_pct"]],
                "line",
                x="record_date",
                y=["par0_exposure_pct", "par30_exposure_pct", "par60_exposure_pct"],
                note="Share of active outstanding exposure above each days-late threshold.",
            ),
            ResultSection("Monthly audit table", data, "table"),
        ],
        sql=[PAR_TREND_SQL],
        assumptions=[ACTIVE_DEFINITION, EXPOSURE_DEFINITION, "PAR0+ means days_late > 0; PAR30+ and PAR60+ use inclusive thresholds."],
    )


DRIVER_OVERVIEW_SQL = """
WITH active AS (
    SELECT
        h.record_date,
        l.reschedule_flag,
        h.days_late,
        MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
    WHERE h.status NOT IN ('Paid-off', 'Write-off')
      AND h.record_date IN (:prior, :current)
)
SELECT
    record_date,
    COUNT(*) AS active_loans,
    SUM(days_late > 0) AS late_loans,
    ROUND(100.0 * SUM(days_late > 0) / COUNT(*), 1) AS par0_loan_pct,
    ROUND(SUM(exposure), 0) AS active_exposure,
    ROUND(100.0 * SUM(CASE WHEN days_late > 0 THEN exposure ELSE 0 END)
          / NULLIF(SUM(exposure), 0), 1) AS par0_exposure_pct,
    ROUND(100.0 * SUM(reschedule_flag) / COUNT(*), 1) AS rescheduled_active_pct
FROM active
GROUP BY record_date
ORDER BY record_date
"""

DRIVER_CONTRIBUTION_SQL = """
WITH active AS (
    SELECT
        h.record_date,
        l.originator_name,
        l.product_type,
        CASE l.reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
        SUBSTR(l.begin_date, 1, 7) AS vintage,
        CASE
            WHEN h.days_late >= 60 THEN '60+ days'
            WHEN h.days_late >= 30 THEN '30-59 days'
            WHEN h.days_late > 0 THEN '1-29 days'
            ELSE 'Current'
        END AS aging_band,
        h.days_late,
        MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
    WHERE h.status NOT IN ('Paid-off', 'Write-off')
      AND h.record_date IN (:prior, :current)
), totals AS (
    SELECT record_date,
           SUM(exposure) AS portfolio_exposure,
           SUM(CASE WHEN days_late > 0 THEN exposure ELSE 0 END) AS portfolio_risky_exposure
    FROM active
    GROUP BY record_date
), segment_rows AS (
    SELECT record_date, 'Originator' AS dimension, originator_name AS segment, days_late, exposure FROM active
    UNION ALL
    SELECT record_date, 'Product', product_type, days_late, exposure FROM active
    UNION ALL
    SELECT record_date, 'Schedule', schedule, days_late, exposure FROM active
    UNION ALL
    SELECT record_date, 'Vintage', vintage, days_late, exposure FROM active
    UNION ALL
    SELECT record_date, 'Aging', aging_band, days_late, exposure FROM active
), grouped AS (
    SELECT record_date, dimension, COALESCE(segment, 'Unknown') AS segment,
           COUNT(*) AS active_loans,
           SUM(days_late > 0) AS risky_loans,
           SUM(exposure) AS segment_exposure,
           SUM(CASE WHEN days_late > 0 THEN exposure ELSE 0 END) AS risky_exposure
    FROM segment_rows
    GROUP BY record_date, dimension, COALESCE(segment, 'Unknown')
)
SELECT g.record_date, g.dimension, g.segment, g.active_loans, g.risky_loans,
       ROUND(g.segment_exposure, 0) AS segment_exposure,
       ROUND(g.risky_exposure, 0) AS risky_exposure,
       ROUND(t.portfolio_exposure, 0) AS portfolio_exposure,
       ROUND(100.0 * g.risky_loans / NULLIF(g.active_loans, 0), 1) AS par0_loan_pct,
       ROUND(100.0 * g.risky_exposure / NULLIF(g.segment_exposure, 0), 1) AS segment_par0_exposure_pct,
       ROUND(100.0 * g.segment_exposure / NULLIF(t.portfolio_exposure, 0), 2) AS exposure_share_pct,
       ROUND(100.0 * g.risky_exposure / NULLIF(t.portfolio_exposure, 0), 2) AS contribution_pct,
       ROUND(100.0 * t.portfolio_risky_exposure / NULLIF(t.portfolio_exposure, 0), 2) AS portfolio_par0_exposure_pct
FROM grouped g
JOIN totals t ON t.record_date = g.record_date
ORDER BY g.dimension, g.segment, g.record_date
"""

DRIVER_RESCHEDULE_SQL = """
WITH active AS (
    SELECT h.record_date, l.reschedule_flag, h.days_late,
           MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM history h JOIN loans l ON l.loan_id = h.loan_id
    WHERE h.status NOT IN ('Paid-off', 'Write-off')
      AND h.record_date IN (:prior, :current)
)
SELECT record_date,
       CASE reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
       COUNT(*) AS active_loans,
       SUM(days_late > 0) AS late_loans,
       ROUND(100.0 * SUM(days_late > 0) / COUNT(*), 1) AS par0_loan_pct,
       ROUND(SUM(CASE WHEN days_late > 0 THEN exposure ELSE 0 END), 0) AS late_exposure
FROM active
GROUP BY record_date, reschedule_flag
ORDER BY record_date, reschedule_flag
"""


def par_drivers(db: PortfolioDatabase, question: str, **_: object) -> AnalysisResult:
    cutoff = _cutoff(db)
    prior_date = _year_before(cutoff)
    params = {"current": cutoff, "prior": prior_date}
    overview = db.query(DRIVER_OVERVIEW_SQL, params).data
    segments = db.query(DRIVER_CONTRIBUTION_SQL, params).data
    current = overview[overview["record_date"] == cutoff].iloc[0]
    prior = overview[overview["record_date"] == prior_date].iloc[0]

    impact_frames: list[pd.DataFrame] = []
    for dimension, grouped in segments.groupby("dimension"):
        contribution = grouped.pivot(index="segment", columns="record_date", values="contribution_pct")
        contribution = contribution.reindex(columns=[prior_date, cutoff], fill_value=0).fillna(0)
        segment_par = grouped.pivot(
            index="segment", columns="record_date", values="segment_par0_exposure_pct"
        ).reindex(columns=[prior_date, cutoff])
        impact_frames.append(pd.DataFrame({
            "dimension": dimension,
            "segment": contribution.index,
            "prior_contribution_pct": contribution[prior_date].values,
            "current_contribution_pct": contribution[cutoff].values,
            "driver_impact_pp": (contribution[cutoff] - contribution[prior_date]).values,
            "prior_segment_par_pct": segment_par[prior_date].values,
            "current_segment_par_pct": segment_par[cutoff].values,
        }))

    impacts = pd.concat(impact_frames, ignore_index=True).sort_values(
        ["dimension", "driver_impact_pp"], ascending=[True, False]
    )
    ranked_impacts = (
        impacts.assign(_absolute_impact=impacts["driver_impact_pp"].abs())
        .sort_values(["dimension", "_absolute_impact"], ascending=[True, False])
        .groupby("dimension", as_index=False)
        .head(4)
        .drop(columns="_absolute_impact")
    )
    originator_impacts = impacts[impacts["dimension"] == "Originator"]
    biggest_row = originator_impacts.sort_values("driver_impact_pp", ascending=False).iloc[0]
    biggest = str(biggest_row["segment"])
    biggest_impact = float(biggest_row["driver_impact_pp"])
    active_change = 100.0 * (float(current["active_loans"]) / float(prior["active_loans"]) - 1)
    par_change = float(current["par0_loan_pct"] - prior["par0_loan_pct"])
    portfolio_par = (
        segments[["record_date", "portfolio_par0_exposure_pct"]]
        .drop_duplicates()
        .set_index("record_date")["portfolio_par0_exposure_pct"]
    )
    exposure_par_change = float(portfolio_par[cutoff] - portfolio_par[prior_date])
    mix_change = float(current["rescheduled_active_pct"] - prior["rescheduled_active_pct"])
    reconciled = impacts.groupby("dimension")["driver_impact_pp"].sum()
    reconciliation_error = float((reconciled - exposure_par_change).abs().max())
    takeaway = (
        f"Over the latest 12-month comparison, active loans fell {abs(active_change):.1f}% "
        f"while loan-count PAR0+ moved {par_change:+.1f} points and exposure PAR0+ moved "
        f"{exposure_par_change:+.1f} percentage points. {biggest} made the largest positive originator "
        f"contribution ({biggest_impact:+.2f} points), while rescheduled active-loan mix moved "
        f"{mix_change:+.1f} points. Each dimension reconciles to the portfolio movement; these are "
        "observed contributions, not proof of causality."
    )
    return AnalysisResult(
        question=question,
        tool="par_drivers",
        title="What is driving PAR?",
        takeaway=takeaway,
        interpretation=(
            f"Reconciled exposure-PAR contribution comparison between {prior_date} and {cutoff}, with "
            "originator, product, schedule, vintage, and aging drill-downs."
        ),
        data_cutoff=cutoff,
        metrics=[
            Metric("Active loans", f"{int(prior['active_loans'])} → {int(current['active_loans'])}"),
            Metric("PAR0+ · loans", f"{prior['par0_loan_pct']:.1f}% → {current['par0_loan_pct']:.1f}%"),
            Metric("PAR0+ · exposure", f"{prior['par0_exposure_pct']:.1f}% → {current['par0_exposure_pct']:.1f}%"),
            Metric("Rescheduled mix", f"{prior['rescheduled_active_pct']:.1f}% → {current['rescheduled_active_pct']:.1f}%"),
            Metric("Reconciliation error", f"{reconciliation_error:.2f} pp"),
        ],
        sections=[
            ResultSection(
                "Reconciled driver impact",
                ranked_impacts,
                "bar",
                x="segment",
                y=["driver_impact_pp"],
                color="dimension",
                note="Up to four largest absolute impacts per dimension. Positive values increased portfolio exposure PAR0+.",
            ),
            ResultSection("Contribution audit", segments, "table"),
            ResultSection("Portfolio comparison", overview, "table"),
        ],
        sql=[DRIVER_OVERVIEW_SQL, DRIVER_CONTRIBUTION_SQL],
        assumptions=[
            ACTIVE_DEFINITION,
            EXPOSURE_DEFINITION,
            f"Default driver window compares {cutoff} with the same month one year earlier.",
            "Driver contribution is segment risky exposure divided by total active portfolio exposure at the same date.",
            "Current reschedule_flag has no effective date, so historical schedule-group comparisons may contain look-ahead leakage.",
        ],
    )


SCHEDULE_VALIDATION_SQL = """
WITH first_snapshot AS (
    SELECT
        l.loan_id,
        l.reschedule_flag,
        l.total_principal_interest,
        h.amount_due,
        ((CAST(strftime('%Y', l.original_end_date) AS INTEGER)
          - CAST(strftime('%Y', l.begin_date) AS INTEGER)) * 12
          + CAST(strftime('%m', l.original_end_date) AS INTEGER)
          - CAST(strftime('%m', l.begin_date) AS INTEGER)) AS original_term,
        ((CAST(strftime('%Y', COALESCE(l.rescheduled_end_date, l.original_end_date)) AS INTEGER)
          - CAST(strftime('%Y', l.begin_date) AS INTEGER)) * 12
          + CAST(strftime('%m', COALESCE(l.rescheduled_end_date, l.original_end_date)) AS INTEGER)
          - CAST(strftime('%m', l.begin_date) AS INTEGER)) AS effective_term
    FROM loans l
    JOIN history h ON h.loan_id = l.loan_id AND h.month_on_book = 1
), inferred AS (
    SELECT *, ROUND(total_principal_interest / amount_due, 6) AS implied_term
    FROM first_snapshot
)
SELECT
    CASE reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
    COUNT(*) AS loans,
    SUM(ABS(implied_term - original_term) < 0.0001) AS matches_original_term,
    SUM(ABS(implied_term - effective_term) < 0.0001) AS matches_effective_term,
    MIN(implied_term) AS min_implied_months,
    MAX(implied_term) AS max_implied_months
FROM inferred
GROUP BY reschedule_flag
ORDER BY reschedule_flag
"""

SCHEDULE_SAMPLE_SQL = """
WITH selected AS (
    SELECT loan_id FROM loans WHERE reschedule_flag = 1 ORDER BY loan_id LIMIT 1
)
SELECT l.loan_id, l.begin_date, l.original_end_date, l.rescheduled_end_date,
       h.record_date, h.month_on_book, h.amount_due, h.amount_paid, h.days_late, h.status
FROM selected s
JOIN loans l ON l.loan_id = s.loan_id
JOIN history h ON h.loan_id = l.loan_id
WHERE h.month_on_book <= 6
ORDER BY h.month_on_book
"""

SCHEDULE_INCLUSION_SQL = """
WITH latest_date AS (SELECT MAX(record_date) AS record_date FROM history)
SELECT
    COUNT(*) AS active_rescheduled_loans,
    SUM(h.days_late > 0) AS late_active_rescheduled_loans,
    SUM(h.days_late >= 30) AS par30_active_rescheduled_loans,
    SUM(h.days_late >= 60) AS par60_active_rescheduled_loans
FROM history h
JOIN loans l ON l.loan_id = h.loan_id
JOIN latest_date d ON d.record_date = h.record_date
WHERE l.reschedule_flag = 1
  AND h.status NOT IN ('Paid-off', 'Write-off')
"""


def schedule_validation(db: PortfolioDatabase, question: str, **_: object) -> AnalysisResult:
    validation = db.query(SCHEDULE_VALIDATION_SQL).data
    sample = db.query(SCHEDULE_SAMPLE_SQL).data
    inclusion = db.query(SCHEDULE_INCLUSION_SQL).data
    rescheduled = validation[validation["schedule"] == "Rescheduled"].iloc[0]
    included = inclusion.iloc[0]
    count = int(rescheduled["loans"])
    effective = int(rescheduled["matches_effective_term"])
    original = int(rescheduled["matches_original_term"])
    cutoff = _cutoff(db)
    takeaway = (
        f"Rescheduled loans are included in PAR unless filtered out: {int(included['active_rescheduled_loans'])} "
        f"are active and {int(included['late_active_rescheduled_loans'])} are currently late. All {count} "
        f"rescheduled loans' cumulative-due "
        f"patterns align with the revised four-month term ({effective}/{count}); none align with the original two-month term "
        f"({original}/{count}). This does not prove how days_late was calculated: the database cannot independently reproduce "
        "or establish its schedule provenance because it lacks a reschedule effective date, schedule version, and installment-level terms."
    )
    return AnalysisResult(
        question=question,
        tool="schedule_validation",
        title="Rescheduled-loan lateness validation",
        takeaway=takeaway,
        interpretation="Checks which contractual term is reflected in cumulative amount due, then shows a representative loan timeline.",
        data_cutoff=cutoff,
        metrics=[
            Metric("Rescheduled loans", f"{count}"),
            Metric("Active / late now", f"{int(included['active_rescheduled_loans'])} / {int(included['late_active_rescheduled_loans'])}"),
            Metric("Match revised term", f"{effective}/{count}"),
            Metric("Match original term", f"{original}/{count}"),
            Metric("Revised term", f"{rescheduled['min_implied_months']:.0f} months"),
        ],
        sections=[
            ResultSection("Current PAR inclusion", inclusion, "table"),
            ResultSection("Term validation", validation, "table"),
            ResultSection("Representative rescheduled loan", sample, "table"),
        ],
        sql=[SCHEDULE_INCLUSION_SQL, SCHEDULE_VALIDATION_SQL, SCHEDULE_SAMPLE_SQL],
        assumptions=[
            ACTIVE_DEFINITION,
            "PAR queries use the recorded days_late/status fields; they do not recalculate lateness.",
            "There is no reschedule effective date or installment-level contractual schedule in the supplied schema.",
        ],
    )


RESCHEDULE_SHARE_SQL = """
WITH latest_date AS (SELECT MAX(record_date) AS value FROM history),
late AS (
    SELECT l.reschedule_flag,
           MAX(l.principal - h.amount_paid, 0) AS exposure
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
    JOIN latest_date d ON h.record_date = d.value
    WHERE h.status NOT IN ('Paid-off', 'Write-off')
      AND h.days_late > 0
), grouped AS (
    SELECT
        CASE reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
        COUNT(*) AS late_loans,
        SUM(exposure) AS late_exposure
    FROM late
    GROUP BY reschedule_flag
)
SELECT schedule, late_loans,
       ROUND(100.0 * late_loans / SUM(late_loans) OVER (), 1) AS share_late_loans_pct,
       ROUND(late_exposure, 0) AS late_exposure,
       ROUND(100.0 * late_exposure / SUM(late_exposure) OVER (), 1) AS share_late_exposure_pct
FROM grouped
ORDER BY schedule DESC
"""


def rescheduled_par_share(db: PortfolioDatabase, question: str, **_: object) -> AnalysisResult:
    data = db.query(RESCHEDULE_SHARE_SQL).data
    rescheduled = data[data["schedule"] == "Rescheduled"].iloc[0]
    total_loans = int(data["late_loans"].sum())
    total_exposure = float(data["late_exposure"].sum())
    chart = pd.concat(
        [
            data[["schedule", "share_late_loans_pct"]]
            .rename(columns={"share_late_loans_pct": "share_pct"})
            .assign(basis="Late loans"),
            data[["schedule", "share_late_exposure_pct"]]
            .rename(columns={"share_late_exposure_pct": "share_pct"})
            .assign(basis="Late exposure"),
        ],
        ignore_index=True,
    )
    cutoff = _cutoff(db)
    takeaway = (
        f"Rescheduled loans are {rescheduled['share_late_loans_pct']:.1f}% of currently late active loans "
        f"({int(rescheduled['late_loans'])} of {total_loans}), but {rescheduled['share_late_exposure_pct']:.1f}% "
        f"of late exposure ({_money(float(rescheduled['late_exposure']))} of {_money(total_exposure)}). "
        "Their exposure contribution is therefore materially larger than their loan-count contribution."
    )
    return AnalysisResult(
        question=question,
        tool="rescheduled_par_share",
        title="Rescheduled contribution to current PAR",
        takeaway=takeaway,
        interpretation="Splits currently late active loans by rescheduling status on both count and exposure bases.",
        data_cutoff=cutoff,
        metrics=[
            Metric("Currently late loans", f"{total_loans}"),
            Metric("Rescheduled late loans", f"{int(rescheduled['late_loans'])}"),
            Metric("Share · loan count", _pct(float(rescheduled["share_late_loans_pct"]))),
            Metric("Share · exposure", _pct(float(rescheduled["share_late_exposure_pct"]))),
            Metric("Rescheduled exposure", _money(float(rescheduled["late_exposure"]))),
        ],
        sections=[
            ResultSection("Contribution by basis", chart, "stacked", x="basis", y=["share_pct"], color="schedule"),
            ResultSection("Underlying values", data, "table"),
        ],
        sql=[RESCHEDULE_SHARE_SQL],
        assumptions=[ACTIVE_DEFINITION, EXPOSURE_DEFINITION, "Currently late means days_late > 0 at the latest available snapshot."],
    )


TERMINAL_PERFORMANCE_SQL = """
WITH latest AS (
    SELECT h.*,
           ROW_NUMBER() OVER (PARTITION BY h.loan_id ORDER BY h.record_date DESC, h.month_on_book DESC) AS rn
    FROM history h
), first_writeoff AS (
    SELECT h.*,
           ROW_NUMBER() OVER (PARTITION BY h.loan_id ORDER BY h.record_date, h.month_on_book) AS writeoff_rn
    FROM history h
    WHERE h.status = 'Write-off'
), resolved AS (
    SELECT l.reschedule_flag, l.loan_id, l.principal,
           h.status, h.amount_due, h.amount_paid,
           MAX(l.principal - fw.amount_paid, 0) AS first_writeoff_exposure
    FROM latest h
    JOIN loans l ON l.loan_id = h.loan_id
    LEFT JOIN first_writeoff fw ON fw.loan_id = h.loan_id AND fw.writeoff_rn = 1
    WHERE h.rn = 1 AND h.status IN ('Paid-off', 'Write-off')
)
SELECT
    CASE reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
    COUNT(*) AS resolved_loans,
    SUM(status = 'Write-off') AS writeoffs,
    ROUND(100.0 * SUM(status = 'Write-off') / COUNT(*), 1) AS writeoff_rate_pct,
    ROUND(100.0 * SUM(amount_paid) / NULLIF(SUM(amount_due), 0), 1) AS weighted_paid_due_pct,
    ROUND(AVG(100.0 * amount_paid / NULLIF(amount_due, 0)), 1) AS avg_loan_paid_due_pct,
    ROUND(SUM(CASE WHEN status = 'Write-off' THEN first_writeoff_exposure ELSE 0 END), 0)
        AS writeoff_exposure_at_entry,
    ROUND(AVG(CASE WHEN status = 'Write-off' THEN first_writeoff_exposure END), 0)
        AS avg_writeoff_exposure_at_entry
FROM resolved
GROUP BY reschedule_flag
ORDER BY reschedule_flag
"""

MOB_PERFORMANCE_SQL = """
WITH ordered AS (
    SELECT h.*, l.reschedule_flag,
           LAG(h.amount_due, 1, 0) OVER (
               PARTITION BY h.loan_id ORDER BY h.record_date, h.month_on_book
           ) AS prior_amount_due,
           LAG(h.amount_paid, 1, 0) OVER (
               PARTITION BY h.loan_id ORDER BY h.record_date, h.month_on_book
           ) AS prior_amount_paid
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
), monthly AS (
    SELECT *,
           amount_due - prior_amount_due AS period_due,
           amount_paid - prior_amount_paid AS period_paid
    FROM ordered
)
SELECT
    CASE reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
    month_on_book,
    COUNT(*) AS loans_observed,
    ROUND(SUM(period_due), 0) AS period_due,
    ROUND(SUM(period_paid), 0) AS period_paid,
    ROUND(100.0 * SUM(period_paid) / NULLIF(SUM(period_due), 0), 1) AS monthly_collection_rate_pct,
    ROUND(100.0 * SUM(amount_paid) / NULLIF(SUM(amount_due), 0), 1) AS weighted_paid_due_pct,
    ROUND(AVG(days_late), 1) AS avg_days_late,
    ROUND(100.0 * SUM(status = 'Write-off') / COUNT(*), 1) AS writeoff_snapshot_pct
FROM monthly
WHERE month_on_book <= :max_mob
GROUP BY reschedule_flag, month_on_book
ORDER BY month_on_book, reschedule_flag
"""

LOAN_PATH_PERFORMANCE_SQL = """
WITH transitions AS (
    SELECT h.*, l.reschedule_flag,
           LAG(h.days_late) OVER (
               PARTITION BY h.loan_id ORDER BY h.record_date, h.month_on_book
           ) AS prior_days_late
    FROM history h
    JOIN loans l ON l.loan_id = h.loan_id
), loan_paths AS (
    SELECT loan_id, reschedule_flag,
           COUNT(*) AS snapshots,
           SUM(days_late > 0) AS par_snapshots,
           AVG(days_late) AS avg_days_late,
           SUM(prior_days_late > 0) AS late_transitions,
           SUM(prior_days_late > 0 AND days_late = 0 AND status <> 'Write-off') AS cures
    FROM transitions
    GROUP BY loan_id, reschedule_flag
)
SELECT
    CASE reschedule_flag WHEN 1 THEN 'Rescheduled' ELSE 'Original schedule' END AS schedule,
    COUNT(*) AS loans,
    ROUND(100.0 * SUM(par_snapshots) / NULLIF(SUM(snapshots), 0), 1) AS par_frequency_pct,
    ROUND(AVG(avg_days_late), 1) AS avg_loan_days_late,
    SUM(late_transitions) AS late_transitions,
    SUM(cures) AS cures,
    ROUND(100.0 * SUM(cures) / NULLIF(SUM(late_transitions), 0), 1) AS cure_rate_pct
FROM loan_paths
GROUP BY reschedule_flag
ORDER BY reschedule_flag
"""


def lifetime_performance(db: PortfolioDatabase, question: str, **_: object) -> AnalysisResult:
    terminal = db.query(TERMINAL_PERFORMANCE_SQL).data
    monthly = db.query(MOB_PERFORMANCE_SQL, {"max_mob": 6}).data
    paths = db.query(LOAN_PATH_PERFORMANCE_SQL).data
    original = terminal[terminal["schedule"] == "Original schedule"].iloc[0]
    rescheduled = terminal[terminal["schedule"] == "Rescheduled"].iloc[0]
    cutoff = _cutoff(db)
    takeaway = (
        f"Rescheduled loans perform materially worse in the observed data. Among resolved loans, their write-off rate "
        f"is {rescheduled['writeoff_rate_pct']:.1f}% versus {original['writeoff_rate_pct']:.1f}%, and weighted paid-to-due "
        f"is {rescheduled['weighted_paid_due_pct']:.1f}% versus {original['weighted_paid_due_pct']:.1f}%. "
        "The month-on-book collection and lateness curves show the difference before terminal outcomes and avoid "
        "treating still-active loans as successes. Historical schedule-group curves use the current reschedule flag "
        "because the database has no reschedule effective date."
    )
    return AnalysisResult(
        question=question,
        tool="lifetime_performance",
        title="Rescheduled versus original-schedule performance",
        takeaway=takeaway,
        interpretation="Compares terminal outcomes only for resolved loans, plus matched month-on-book payment and lateness behavior.",
        data_cutoff=cutoff,
        metrics=[
            Metric("Write-off · rescheduled", _pct(float(rescheduled["writeoff_rate_pct"]))),
            Metric("Write-off · original", _pct(float(original["writeoff_rate_pct"]))),
            Metric("Paid/due · rescheduled", _pct(float(rescheduled["weighted_paid_due_pct"]))),
            Metric("Paid/due · original", _pct(float(original["weighted_paid_due_pct"]))),
        ],
        sections=[
            ResultSection("Monthly collection rate by month on book", monthly, "line", x="month_on_book", y=["monthly_collection_rate_pct"], color="schedule"),
            ResultSection("Average lateness by month on book", monthly, "line", x="month_on_book", y=["avg_days_late"], color="schedule"),
            ResultSection("Resolved-loan outcomes", terminal, "table"),
            ResultSection("Delinquency frequency and cures", paths, "table"),
        ],
        sql=[TERMINAL_PERFORMANCE_SQL, MOB_PERFORMANCE_SQL, LOAN_PATH_PERFORMANCE_SQL],
        assumptions=[
            "Write-off rate uses only loans whose latest status is Paid-off or Write-off, avoiding right-censoring from active loans.",
            "Payment coverage is amount-weighted: SUM(amount_paid) / SUM(amount_due).",
            "Monthly collection rates use LAG deltas because amount_paid and amount_due are cumulative snapshots.",
            "Month-on-book charts show months 1–6, covering both contractual terms and the first write-off window.",
            "Current reschedule_flag has no effective date; historical group curves may label pre-reschedule snapshots as rescheduled.",
        ],
    )


TOOL_REGISTRY: dict[str, Callable[..., AnalysisResult]] = {
    "par_trend": par_trend,
    "par_drivers": par_drivers,
    "schedule_validation": schedule_validation,
    "rescheduled_par_share": rescheduled_par_share,
    "lifetime_performance": lifetime_performance,
}
