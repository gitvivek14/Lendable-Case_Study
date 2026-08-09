from __future__ import annotations

import pytest

from portfolio_agent.database import PortfolioDatabase
from portfolio_agent.queries import (
    lifetime_performance,
    par_drivers,
    par_trend,
    rescheduled_par_share,
    schedule_validation,
)


def metric_map(result) -> dict[str, str]:
    return {metric.label: metric.value for metric in result.metrics}


def test_par_trend_acceptance_values(database: PortfolioDatabase) -> None:
    result = par_trend(database, "Is PAR going up?")
    metrics = metric_map(result)
    assert metrics["Active loans"] == "60"
    assert metrics["PAR0+ · loans"] == "65.0%"
    assert metrics["PAR30+ · loans"] == "50.0%"
    assert metrics["PAR60+ · loans"] == "25.0%"
    assert metrics["PAR0+ · exposure"] == "59.8%"

    latest = result.sections[2].data.iloc[-1]
    assert latest["par30_exposure_pct"] == pytest.approx(32.6)
    assert latest["par60_exposure_pct"] == pytest.approx(9.8)


def test_driver_acceptance_values(database: PortfolioDatabase) -> None:
    result = par_drivers(database, "What is driving PAR up?")
    metrics = metric_map(result)
    assert metrics["Active loans"] == "169 → 60"
    assert metrics["PAR0+ · loans"] == "63.3% → 65.0%"
    assert metrics["Rescheduled mix"] == "33.1% → 40.0%"

    impacts = result.sections[0].data
    originator_impacts = impacts[impacts["dimension"] == "Originator"].set_index("segment")
    assert originator_impacts.loc["Musoni Kenya", "driver_impact_pp"] == pytest.approx(2.26)
    assert originator_impacts.loc["Branch Kenya", "driver_impact_pp"] == pytest.approx(0.07)
    assert metrics["Reconciliation error"] in {"0.00 pp", "0.01 pp"}

    contribution_audit = result.sections[1].data
    originators = contribution_audit[contribution_audit["dimension"] == "Originator"]
    branch = originators[originators["segment"] == "Branch Kenya"].set_index("record_date")
    assert branch.loc["2024-12-01", "par0_loan_pct"] == pytest.approx(56.9)
    assert branch.loc["2025-12-01", "par0_loan_pct"] == pytest.approx(86.7)

    for _, dimension in contribution_audit.groupby("dimension"):
        reconciled = dimension.groupby("record_date")["contribution_pct"].sum()
        portfolio_par = dimension.groupby("record_date")["portfolio_par0_exposure_pct"].first()
        assert (reconciled - portfolio_par).abs().max() <= 0.05


def test_schedule_validation_acceptance_values(database: PortfolioDatabase) -> None:
    result = schedule_validation(database, "Does PAR include rescheduled lateness?")
    metrics = metric_map(result)
    assert metrics["Rescheduled loans"] == "202"
    assert metrics["Active / late now"] == "24 / 19"
    assert metrics["Match revised term"] == "202/202"
    assert metrics["Match original term"] == "0/202"
    assert "independently reproduce" in result.takeaway


def test_rescheduled_par_share_acceptance_values(database: PortfolioDatabase) -> None:
    result = rescheduled_par_share(database, "How much PAR is rescheduled?")
    metrics = metric_map(result)
    assert metrics["Currently late loans"] == "39"
    assert metrics["Rescheduled late loans"] == "19"
    assert metrics["Share · loan count"] == "48.7%"
    assert metrics["Share · exposure"] == "71.8%"
    assert metrics["Rescheduled exposure"] == "KES 999,885"


def test_lifetime_performance_acceptance_values(database: PortfolioDatabase) -> None:
    result = lifetime_performance(database, "Do rescheduled loans perform differently?")
    metrics = metric_map(result)
    assert metrics["Write-off · rescheduled"] == "86.0%"
    assert metrics["Write-off · original"] == "57.7%"
    assert metrics["Paid/due · rescheduled"] == "74.6%"
    assert metrics["Paid/due · original"] == "95.5%"

    resolved = result.sections[2].data
    assert int(resolved["resolved_loans"].sum()) == 922
    rescheduled = resolved[resolved["schedule"] == "Rescheduled"].iloc[0]
    assert rescheduled["writeoff_exposure_at_entry"] == pytest.approx(4_478_082)
    assert result.sections[0].data["month_on_book"].max() == 6
    assert "monthly_collection_rate_pct" in result.sections[0].data
    paths = result.sections[3].data.set_index("schedule")
    assert paths.loc["Rescheduled", "par_frequency_pct"] == pytest.approx(83.8)
    assert paths.loc["Original schedule", "par_frequency_pct"] == pytest.approx(51.8)
    assert any("effective date" in item for item in result.assumptions)
