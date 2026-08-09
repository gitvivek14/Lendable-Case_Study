from __future__ import annotations

import pytest

from portfolio_agent.safety import UnsafeSQLError, validate_readonly_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM loans",
        "WITH latest AS (SELECT MAX(record_date) d FROM history) SELECT * FROM latest",
        "SELECT l.originator_name, COUNT(*) FROM loans l GROUP BY l.originator_name",
    ],
)
def test_safe_selects_are_allowed(sql: str) -> None:
    assert validate_readonly_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE loans",
        "DELETE FROM history",
        "SELECT * FROM loans; SELECT * FROM history",
        "ATTACH DATABASE 'other.db' AS other",
        "PRAGMA table_info(loans)",
        "SELECT * FROM secrets",
        "SELECT readfile('secret.txt')",
        "SELECT * FROM loans -- bypass",
    ],
)
def test_unsafe_sql_is_rejected(sql: str) -> None:
    with pytest.raises(UnsafeSQLError):
        validate_readonly_sql(sql)

