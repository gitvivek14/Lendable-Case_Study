from __future__ import annotations

import re

from .models import AgentPlan


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9+% ]+", " ", text.lower()).strip()


def classify_local_intent(question: str) -> AgentPlan:
    """High-precision router for the separate audited-report workspace."""

    text = _normalize(question)
    has_reschedule = "resched" in text or "restructur" in text

    if has_reschedule and (
        "days late" in text
        or "lateness" in text
        or "original date" in text
        or "revised date" in text
        or "calculated" in text
        or ("include" in text and "par" in text)
    ):
        return AgentPlan(
            intent="Validate whether rescheduled-loan lateness is reflected in PAR and which term drives amount due.",
            tool="schedule_validation",
            output_mode="table",
        )

    if has_reschedule and any(
        phrase in text
        for phrase in ("perform", "performance", "differ", "behaviour", "behavior", "write off", "paid vs due", "payment")
    ):
        return AgentPlan(
            intent="Compare lifetime performance of rescheduled and original-schedule loans.",
            tool="lifetime_performance",
            output_mode="line",
        )

    if has_reschedule and (
        any(phrase in text for phrase in ("how much", "what percent", "percentage", "share", "contribution"))
        or ("driven" in text and "par" in text)
    ):
        return AgentPlan(
            intent="Quantify how much current PAR is contributed by rescheduled loans.",
            tool="rescheduled_par_share",
            output_mode="bar",
        )

    if "par" in text and any(
        phrase in text for phrase in ("driv", "why", "cause", "worsen", "behind", "investigate")
    ):
        return AgentPlan(
            intent="Investigate recent changes in PAR by portfolio mix and performance segments.",
            tool="par_drivers",
            output_mode="bar",
        )

    if "par" in text and any(
        phrase in text for phrase in ("going up", "trend", "increas", "rising", "over time", "evolution", "direction")
    ):
        return AgentPlan(
            intent="Measure whether PAR is changing over time across standard thresholds.",
            tool="par_trend",
            output_mode="line",
        )

    return AgentPlan(
        intent="The selection does not match an audited report.",
        tool="unsupported",
        output_mode="auto",
    )
