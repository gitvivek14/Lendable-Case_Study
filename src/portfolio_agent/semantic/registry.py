from __future__ import annotations

from dataclasses import dataclass

from portfolio_agent.models import SemanticDimension
from portfolio_agent.policy import POLICY


@dataclass(frozen=True, slots=True)
class MeasureDefinition:
    name: str
    expression: str
    description: str


@dataclass(frozen=True, slots=True)
class DimensionDefinition:
    name: SemanticDimension
    column: str
    label: str


class SemanticRegistry:
    """Compiler-facing registry derived from the versioned policy contract."""

    version = POLICY.version
    active_status_exclusions = POLICY.active_status_exclusions
    row_limit = POLICY.row_limit

    measures = {
        "outstanding": MeasureDefinition(
            "outstanding",
            "MAX(l.principal - h.amount_paid, 0)",
            POLICY.exposure_definition,
        ),
        "loan_count": MeasureDefinition("loan_count", "COUNT(*)", "Number of loans."),
        "customer_count": MeasureDefinition(
            "customer_count", "COUNT(DISTINCT customer_id)", "Number of customers."
        ),
    }

    thresholds = {
        int(definition.days_late): f"days_late {definition.operator} {definition.days_late}"
        for definition in POLICY.par_thresholds.values()
    }

    dimensions = {
        SemanticDimension.RECORD_DATE: DimensionDefinition(
            SemanticDimension.RECORD_DATE, "record_date", "Reporting date"
        ),
        SemanticDimension.ORIGINATOR: DimensionDefinition(
            SemanticDimension.ORIGINATOR, "originator", "Originator"
        ),
        SemanticDimension.PRODUCT_TYPE: DimensionDefinition(
            SemanticDimension.PRODUCT_TYPE, "product_type", "Product"
        ),
        SemanticDimension.RESCHEDULED: DimensionDefinition(
            SemanticDimension.RESCHEDULED, "schedule", "Schedule"
        ),
        SemanticDimension.MONTH_ON_BOOK: DimensionDefinition(
            SemanticDimension.MONTH_ON_BOOK, "month_on_book", "Month on book"
        ),
        SemanticDimension.AGING_BAND: DimensionDefinition(
            SemanticDimension.AGING_BAND, "aging_band", "Aging band"
        ),
        SemanticDimension.VINTAGE: DimensionDefinition(
            SemanticDimension.VINTAGE, "vintage", "Origination vintage"
        ),
    }


REGISTRY = SemanticRegistry()
