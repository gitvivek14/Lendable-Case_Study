from __future__ import annotations

from portfolio_agent.database import PortfolioDatabase
from portfolio_agent.integrity import run_integrity_checks


def test_supplied_database_shape(database: PortfolioDatabase) -> None:
    assert database.metadata() == {
        "loan_count": 994,
        "snapshot_count": 14289,
        "data_cutoff": "2025-12-01",
        "loans_without_history": 12,
    }


def test_latest_active_population_excludes_terminal_statuses(database: PortfolioDatabase) -> None:
    sql = """
    WITH latest_date AS (SELECT MAX(record_date) AS value FROM history)
    SELECT COUNT(*) AS active_loans
    FROM history h JOIN latest_date d ON h.record_date = d.value
    WHERE h.status NOT IN ('Paid-off', 'Write-off')
    """
    assert int(database.query(sql).data.iloc[0]["active_loans"]) == 60


def test_cumulative_amount_due_uses_effective_term(database: PortfolioDatabase) -> None:
    sql = """
    SELECT l.loan_id, l.total_principal_interest, h.amount_due
    FROM loans l JOIN history h ON h.loan_id = l.loan_id
    WHERE l.reschedule_flag = 1 AND h.month_on_book = 1
    ORDER BY l.loan_id LIMIT 1
    """
    row = database.query(sql).data.iloc[0]
    assert row["total_principal_interest"] / row["amount_due"] == 4


def test_connection_uses_query_only_defense_in_depth(database: PortfolioDatabase) -> None:
    with database.connect() as connection:
        assert int(connection.execute("PRAGMA query_only").fetchone()[0]) == 1


def test_query_output_contains_bounded_execution_audit(database: PortfolioDatabase) -> None:
    output = database.query("SELECT loan_id FROM loans ORDER BY loan_id", max_rows=3)
    assert len(output.data) == 3
    assert output.truncated is True
    assert output.latency_ms >= 0
    assert output.row_limit == 3
    assert output.executed_sql == "SELECT loan_id FROM loans ORDER BY loan_id"


def test_supplied_dataset_passes_integrity_contract(database: PortfolioDatabase) -> None:
    checks = run_integrity_checks(database)
    assert len(checks) == 6
    assert set(checks["status"]) == {"pass"}
    assert int(checks["failing_rows"].sum()) == 0
