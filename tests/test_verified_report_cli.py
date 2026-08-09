from __future__ import annotations

import subprocess
import sys


def test_verified_report_cli_runs_without_a_provider(project_root) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "run_verified_report.py"),
            "rescheduled-par-share",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "Rescheduled" in completed.stdout
    assert "71.8%" in completed.stdout
