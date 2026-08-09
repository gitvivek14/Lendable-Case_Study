from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from portfolio_agent.database import PortfolioDatabase
from portfolio_agent.models import (
    AnalysisKind,
    AnalysisResult,
    AnswerabilityLevel,
    EvidenceClaim,
    SemanticPlan,
)
from portfolio_agent.queries import lifetime_performance, par_drivers, schedule_validation


class TrustedAnalysisError(ValueError):
    pass


@dataclass(slots=True)
class TrustedEvidence:
    contract: str
    result: AnalysisResult
    claims: list[EvidenceClaim]

    def validate(self) -> None:
        validators = {
            "par_driver": self._validate_driver,
            "reschedule_lateness": self._validate_reschedule_lateness,
            "reschedule_performance": self._validate_performance,
        }
        try:
            validators[self.contract]()
        except KeyError as exc:
            raise TrustedAnalysisError(f"Unknown trusted contract: {self.contract}") from exc

    def _section(self, title: str) -> pd.DataFrame:
        for section in self.result.sections:
            if section.title == title:
                return section.data
        raise TrustedAnalysisError(f"Trusted evidence is missing section: {title}.")

    @staticmethod
    def _require(data: pd.DataFrame, columns: set[str], label: str) -> None:
        missing = columns - {str(column) for column in data.columns}
        if data.empty or missing:
            detail = f" missing {', '.join(sorted(missing))}" if missing else " returned no rows"
            raise TrustedAnalysisError(f"{label}{detail}.")

    def _validate_driver(self) -> None:
        audit = self._section("Contribution audit")
        required = {
            "record_date", "dimension", "segment", "risky_exposure",
            "portfolio_exposure", "contribution_pct", "portfolio_par0_exposure_pct",
        }
        self._require(audit, required, "Driver contribution evidence")
        expected = {"Originator", "Product", "Schedule", "Vintage", "Aging"}
        actual = {str(value) for value in audit["dimension"].dropna().unique()}
        if not expected.issubset(actual):
            raise TrustedAnalysisError(
                "Driver evidence is missing dimensions: " + ", ".join(sorted(expected - actual))
            )
        grouped = audit.groupby(["dimension", "record_date"], dropna=False).agg(
            contribution=("contribution_pct", "sum"),
            portfolio_par=("portfolio_par0_exposure_pct", "first"),
        )
        error = (grouped["contribution"] - grouped["portfolio_par"]).abs().max()
        if pd.isna(error) or float(error) > 0.1:
            raise TrustedAnalysisError("Driver contributions do not reconcile to portfolio PAR.")

    def _validate_reschedule_lateness(self) -> None:
        inclusion = self._section("Current PAR inclusion")
        validation = self._section("Term validation")
        self._require(
            inclusion,
            {"active_rescheduled_loans", "late_active_rescheduled_loans"},
            "Current rescheduled inclusion evidence",
        )
        self._require(
            validation,
            {"schedule", "loans", "matches_original_term", "matches_effective_term"},
            "Rescheduled term-alignment evidence",
        )
        claims = {claim.key: claim for claim in self.claims}
        required_claims = {
            "late_rescheduled_loans_are_included_in_par": AnswerabilityLevel.PROVEN_FROM_DATA,
            "observed_schedule_alignment": AnswerabilityLevel.INFERRED_FROM_DATA,
            "days_late_schedule_provenance": AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
        }
        missing = required_claims.keys() - claims.keys()
        if missing:
            raise TrustedAnalysisError(
                "Reschedule-lateness evidence is missing structural claims: "
                + ", ".join(sorted(missing))
            )
        wrong_levels = [
            key for key, level in required_claims.items() if claims[key].level != level
        ]
        if wrong_levels:
            raise TrustedAnalysisError(
                "Reschedule-lateness claim levels are invalid: "
                + ", ".join(sorted(wrong_levels))
            )

    def _validate_performance(self) -> None:
        terminal = self._section("Resolved-loan outcomes")
        monthly = self._section("Monthly collection rate by month on book")
        paths = self._section("Delinquency frequency and cures")
        self._require(
            terminal,
            {"schedule", "writeoff_rate_pct", "weighted_paid_due_pct"},
            "Resolved performance evidence",
        )
        self._require(
            monthly,
            {"schedule", "month_on_book", "monthly_collection_rate_pct", "avg_days_late"},
            "Month-on-book performance evidence",
        )
        self._require(
            paths,
            {"schedule", "par_frequency_pct", "cure_rate_pct"},
            "Loan-path performance evidence",
        )


def run_trusted_analysis(
    db: PortfolioDatabase,
    question: str,
    plan: SemanticPlan,
) -> TrustedEvidence:
    if plan.analysis == AnalysisKind.PAR_DRIVER:
        evidence = TrustedEvidence(
            contract="par_driver",
            result=par_drivers(db, question),
            claims=[EvidenceClaim(
                key="reconciled_driver_contributions",
                level=AnswerabilityLevel.PROVEN_FROM_DATA,
                claim="Segment contribution changes reconcile to the observed portfolio exposure-PAR movement.",
                supporting_fields=["dimension", "segment", "contribution_pct", "driver_impact_pp"],
            )],
        )
    elif plan.analysis == AnalysisKind.RESCHEDULE_LATENESS:
        result = schedule_validation(db, question)
        inclusion = next(
            section.data for section in result.sections if section.title == "Current PAR inclusion"
        ).iloc[0]
        validation = next(
            section.data for section in result.sections if section.title == "Term validation"
        )
        rescheduled = validation[validation["schedule"] == "Rescheduled"].iloc[0]
        active = int(inclusion["active_rescheduled_loans"])
        late = int(inclusion["late_active_rescheduled_loans"])
        total = int(rescheduled["loans"])
        revised = int(rescheduled["matches_effective_term"])
        original = int(rescheduled["matches_original_term"])
        evidence = TrustedEvidence(
            contract="reschedule_lateness",
            result=result,
            claims=[
                EvidenceClaim(
                    key="late_rescheduled_loans_are_included_in_par",
                    level=AnswerabilityLevel.PROVEN_FROM_DATA,
                    claim=(
                        f"Yes. {active} rescheduled loans are currently active and {late} are late. "
                        "The application's PAR definition includes these late active rescheduled loans."
                    ),
                    value={"included": True, "active_rescheduled_loans": active,
                           "late_active_rescheduled_loans": late},
                    supporting_fields=["active_rescheduled_loans", "late_active_rescheduled_loans"],
                ),
                EvidenceClaim(
                    key="observed_schedule_alignment",
                    level=AnswerabilityLevel.INFERRED_FROM_DATA,
                    claim=(
                        f"Observed first-month cumulative-due patterns suggest alignment with revised term lengths: "
                        f"{revised} of {total} match the revised term and {original} of {total} match the original term. "
                        "This alignment is supporting evidence, not proof of how lateness was calculated."
                    ),
                    value={"alignment": "revised", "rescheduled_loans": total,
                           "matches_revised_term": revised, "matches_original_term": original},
                    supporting_fields=["matches_effective_term", "matches_original_term"],
                ),
                EvidenceClaim(
                    key="days_late_schedule_provenance",
                    level=AnswerabilityLevel.NOT_ANSWERABLE_FROM_AVAILABLE_DATA,
                    claim=(
                        "No. The available database cannot determine which contractual schedule was used to calculate "
                        "stored days_late because it lacks the reschedule effective date, installment due dates, "
                        "schedule version, and due date used for lateness."
                    ),
                    value=None,
                    supporting_fields=[
                        "missing:reschedule_effective_date", "missing:installment_due_dates",
                        "missing:schedule_version", "missing:due_date_used_for_days_late",
                    ],
                ),
            ],
        )
    elif plan.analysis == AnalysisKind.RESCHEDULE_PERFORMANCE:
        evidence = TrustedEvidence(
            contract="reschedule_performance",
            result=lifetime_performance(db, question),
            claims=[EvidenceClaim(
                key="observed_reschedule_performance_difference",
                level=AnswerabilityLevel.PROVEN_FROM_DATA,
                claim="The two observed cohorts have different resolved outcomes and month-on-book behavior.",
                supporting_fields=[
                    "writeoff_rate_pct", "weighted_paid_due_pct",
                    "monthly_collection_rate_pct", "avg_days_late",
                ],
            )],
        )
    else:
        raise TrustedAnalysisError(
            f"Analysis {plan.analysis.value} is not a registered trusted workflow."
        )
    evidence.validate()
    return evidence
