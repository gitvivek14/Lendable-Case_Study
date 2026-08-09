from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from portfolio_agent.database import PortfolioDatabase, locate_database  # noqa: E402
from portfolio_agent.queries import TOOL_REGISTRY  # noqa: E402


REPORTS = {
    "par-trend": ("par_trend", "Is PAR going up?"),
    "par-drivers": ("par_drivers", "What is driving PAR?"),
    "schedule-validation": (
        "schedule_validation",
        "Does PAR include lateness from rescheduled loans?",
    ),
    "rescheduled-par-share": (
        "rescheduled_par_share",
        "How much of PAR is driven by rescheduled loans?",
    ),
    "lifetime-performance": (
        "lifetime_performance",
        "Do rescheduled loans perform differently?",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an audited portfolio report without invoking a model provider."
    )
    parser.add_argument("report", choices=sorted(REPORTS), help="Audited report to execute.")
    parser.add_argument(
        "--show-sql",
        action="store_true",
        help="Print the SQL statements after the result summary.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    tool_name, question = REPORTS[args.report]
    database = PortfolioDatabase(locate_database(PROJECT_ROOT))
    result = TOOL_REGISTRY[tool_name](database, question)

    print(result.title)
    print(f"Data through {result.data_cutoff}")
    print()
    print(result.takeaway)
    if result.metrics:
        print("\nMetrics")
        for metric in result.metrics:
            print(f"- {metric.label}: {metric.value}")
    if result.assumptions:
        print("\nAssumptions")
        for assumption in result.assumptions:
            print(f"- {assumption}")
    if args.show_sql:
        print("\nExecuted SQL")
        for index, statement in enumerate(result.sql, start=1):
            print(f"\n-- SQL {index}\n{statement.strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
