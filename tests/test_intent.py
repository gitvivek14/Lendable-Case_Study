from __future__ import annotations

import pytest

from portfolio_agent.intent import classify_local_intent


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Is PAR going up?", "par_trend"),
        ("Show me the PAR trend over time", "par_trend"),
        ("What is the direction of PAR?", "par_trend"),
        ("What is driving PAR up?", "par_drivers"),
        ("Why is portfolio risk worsening? Show PAR drivers", "par_drivers"),
        ("Investigate what is behind PAR", "par_drivers"),
        ("Does PAR include lateness from rescheduled loans?", "schedule_validation"),
        ("Are days late calculated on the original date for restructured accounts?", "schedule_validation"),
        ("Validate the revised date for rescheduled loan lateness", "schedule_validation"),
        ("How much PAR is rescheduled?", "rescheduled_par_share"),
        ("What percentage of current PAR comes from restructured loans?", "rescheduled_par_share"),
        ("Show the rescheduled share of PAR", "rescheduled_par_share"),
        ("Do rescheduled loans perform differently?", "lifetime_performance"),
        ("Compare payment behavior for restructured loans", "lifetime_performance"),
        ("What is the write-off performance of rescheduled loans?", "lifetime_performance"),
    ],
)
def test_required_question_paraphrases(question: str, expected: str) -> None:
    assert classify_local_intent(question).tool == expected


def test_unknown_question_is_not_guessed() -> None:
    assert classify_local_intent("Which customer should we call tomorrow?").tool == "unsupported"

