from __future__ import annotations

import re

try:
    from sqlglot import exp, parse
except ImportError:  # pragma: no cover - requirements install sqlglot
    exp = None
    parse = None


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a safe read-only query."""


ALLOWED_TABLES = {"loans", "history"}
FORBIDDEN_PATTERN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum|reindex|analyze|load_extension|writefile|readfile)\b",
    re.IGNORECASE,
)


def validate_readonly_sql(sql: str) -> str:
    cleaned = sql.strip()
    if not cleaned:
        raise UnsafeSQLError("The generated SQL is empty.")
    if len(cleaned) > 20_000:
        raise UnsafeSQLError("The generated SQL is too large.")
    if "--" in cleaned or "/*" in cleaned:
        raise UnsafeSQLError("SQL comments are not allowed.")
    if FORBIDDEN_PATTERN.search(cleaned):
        raise UnsafeSQLError("Only read-only SELECT queries are allowed.")

    if parse is None:
        if cleaned.rstrip(";").count(";") or not re.match(r"^(select|with)\b", cleaned, re.I):
            raise UnsafeSQLError("Only one SELECT/WITH statement is allowed.")
        return cleaned.rstrip(";")

    try:
        statements = parse(cleaned, read="sqlite")
    except Exception as exc:
        raise UnsafeSQLError(f"SQL could not be parsed: {exc}") from exc

    if len(statements) != 1:
        raise UnsafeSQLError("Only one SQL statement is allowed.")
    statement = statements[0]
    if statement.find(exp.Select) is None:
        raise UnsafeSQLError("The statement must be a SELECT query.")

    forbidden_nodes = (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Create,
        exp.Drop,
        exp.Alter,
        exp.Command,
        exp.Transaction,
    )
    if any(statement.find(node) is not None for node in forbidden_nodes):
        raise UnsafeSQLError("The statement contains a write or administrative operation.")

    cte_names = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    tables = {table.name.lower() for table in statement.find_all(exp.Table)}
    unauthorized = tables - ALLOWED_TABLES - cte_names
    if unauthorized:
        raise UnsafeSQLError(f"Unauthorized table(s): {', '.join(sorted(unauthorized))}.")
    return cleaned.rstrip(";")

