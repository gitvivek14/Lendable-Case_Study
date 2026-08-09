from __future__ import annotations

import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import pandas as pd

from .safety import validate_readonly_sql


@dataclass(slots=True)
class QueryOutput:
    data: pd.DataFrame
    truncated: bool = False
    latency_ms: float = 0.0
    executed_sql: str = ""
    row_limit: int = 500


def locate_database(project_root: Path | None = None) -> Path:
    configured = os.getenv("PORTFOLIO_DB_PATH", "").strip()
    if configured:
        path = Path(configured).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PORTFOLIO_DB_PATH does not exist: {path}")
        return path

    root = (project_root or Path.cwd()).resolve()
    candidates = sorted(root.glob("*.db"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one .db file in {root}; found {len(candidates)}. "
            "Set PORTFOLIO_DB_PATH explicitly."
        )
    return candidates[0]


class PortfolioDatabase:
    def __init__(self, path: Path, timeout_seconds: float = 3.0):
        self.path = Path(path).resolve()
        self.timeout_seconds = timeout_seconds

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        uri = f"{self.path.as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        # mode=ro is the primary boundary. query_only and disabled extensions are
        # independent defense-in-depth controls for every connection.
        connection.execute("PRAGMA query_only = ON")
        if hasattr(connection, "enable_load_extension"):
            connection.enable_load_extension(False)
        deadline = time.monotonic() + self.timeout_seconds
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        try:
            yield connection
        finally:
            connection.close()

    def query(
        self,
        sql: str,
        params: Sequence[Any] | dict[str, Any] = (),
        *,
        max_rows: int = 500,
        validate: bool = True,
    ) -> QueryOutput:
        safe_sql = validate_readonly_sql(sql) if validate else sql.strip().rstrip(";")
        started = time.perf_counter()
        with self.connect() as connection:
            cursor = connection.execute(safe_sql, params)
            rows = cursor.fetchmany(max_rows + 1)
            columns = [item[0] for item in cursor.description or []]
        latency_ms = (time.perf_counter() - started) * 1_000
        truncated = len(rows) > max_rows
        visible = rows[:max_rows]
        return QueryOutput(
            pd.DataFrame.from_records(visible, columns=columns),
            truncated,
            latency_ms=round(latency_ms, 2),
            executed_sql=safe_sql,
            row_limit=max_rows,
        )

    def metadata(self) -> dict[str, Any]:
        sql = """
        SELECT
            (SELECT COUNT(*) FROM loans) AS loan_count,
            (SELECT COUNT(*) FROM history) AS snapshot_count,
            (SELECT MAX(record_date) FROM history) AS data_cutoff,
            (SELECT COUNT(*) FROM loans l
             WHERE NOT EXISTS (SELECT 1 FROM history h WHERE h.loan_id = l.loan_id)) AS loans_without_history
        """
        row = self.query(sql, validate=False).data.iloc[0]
        return row.to_dict()
