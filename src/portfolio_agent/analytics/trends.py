from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from typing import Literal, Sequence

from pydantic import BaseModel


class TrendDirection(str, Enum):
    UP = "UP"
    DOWN = "DOWN"
    FLAT = "FLAT"
    UNKNOWN = "UNKNOWN"


class TrendShape(str, Enum):
    MONOTONIC_UP = "MONOTONIC_UP"
    MONOTONIC_DOWN = "MONOTONIC_DOWN"
    FLUCTUATING_NET_UP = "FLUCTUATING_NET_UP"
    FLUCTUATING_NET_DOWN = "FLUCTUATING_NET_DOWN"
    FLUCTUATING_FLAT = "FLUCTUATING_FLAT"
    FLAT = "FLAT"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class TrendFacts(BaseModel):
    fact_id: str
    metric: str
    scope: Literal["full_history", "comparison", "recent"]
    unit: Literal["pct", "currency", "count", "number"] = "number"
    change_unit: Literal["percentage_points", "currency", "count", "number"] = "number"
    display_precision: int = 2
    epsilon: float
    point_count: int
    start_date: str | None = None
    end_date: str | None = None
    start_value: float | None = None
    end_value: float | None = None
    net_change: float | None = None
    overall_direction: TrendDirection = TrendDirection.UNKNOWN
    monotonic: bool | None = None
    shape: TrendShape
    up_periods: int = 0
    down_periods: int = 0
    flat_periods: int = 0
    direction_changes: int = 0
    min_value: float | None = None
    min_date: str | None = None
    max_value: float | None = None
    max_date: str | None = None
    largest_period_increase: float | None = None
    largest_period_decrease: float | None = None
    recent_direction: TrendDirection = TrendDirection.UNKNOWN
    formatted_start: str | None = None
    formatted_end: str | None = None
    formatted_change: str | None = None
    signed_change: Decimal | None = None
    change_magnitude: Decimal | None = None
    formatted_natural_change: str | None = None


def _precision(unit: str) -> int:
    return {"pct": 2, "currency": 2, "count": 0, "number": 4}[unit]


def _reported(value: float | None, precision: int) -> float | None:
    if value is None:
        return None
    quantum = Decimal("1").scaleb(-precision)
    rounded = float(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))
    return 0.0 if rounded == 0 else rounded


def _reported_decimal(value: float | None, precision: int) -> Decimal | None:
    if value is None:
        return None
    quantum = Decimal("1").scaleb(-precision)
    rounded = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    return Decimal("0").quantize(quantum) if rounded == 0 else rounded


def _formatted_value(value: float | None, unit: str, precision: int) -> str | None:
    if value is None:
        return None
    if unit == "pct":
        return f"{value:.{precision}f}%"
    if unit == "currency":
        return f"KES {value:,.{precision}f}"
    if unit == "count":
        return f"{value:,.0f}"
    return f"{value:,.{precision}f}"


def _formatted_change(value: float | None, unit: str, precision: int) -> str | None:
    if value is None:
        return None
    if unit == "pct":
        return f"{value:+.{precision}f} percentage points"
    formatted = _formatted_value(abs(value), unit, precision)
    sign = "+" if value > 0 else "-" if value < 0 else ""
    return f"{sign}{formatted}"


def _formatted_natural_change(
    value: Decimal | None,
    direction: TrendDirection,
    unit: str,
    precision: int,
) -> str | None:
    if value is None:
        return None
    magnitude = abs(value)
    if unit == "pct":
        amount = f"{magnitude:.{precision}f} percentage points"
    elif unit == "currency":
        amount = f"KES {magnitude:,.{precision}f}"
    elif unit == "count":
        amount = f"{magnitude:,.0f}"
    else:
        amount = f"{magnitude:,.{precision}f}"
    verb = {
        TrendDirection.UP: "increased by",
        TrendDirection.DOWN: "decreased by",
        TrendDirection.FLAT: "was effectively unchanged at",
        TrendDirection.UNKNOWN: "changed by",
    }[direction]
    return f"{verb} {amount}"


def _direction(value: float, epsilon: float) -> TrendDirection:
    if value > epsilon:
        return TrendDirection.UP
    if value < -epsilon:
        return TrendDirection.DOWN
    return TrendDirection.FLAT


def analyze_trend(
    *,
    fact_id: str,
    metric: str,
    dates: Sequence[object],
    values: Sequence[object],
    epsilon: float,
    scope: Literal["full_history", "comparison", "recent"] = "full_history",
    unit: Literal["pct", "currency", "count", "number"] = "number",
) -> TrendFacts:
    """Calculate tolerance-aware facts for any ordered numerical series."""

    if len(dates) != len(values):
        raise ValueError("Trend dates and values must have the same length.")
    clean: list[tuple[str, float]] = []
    for raw_date, raw_value in zip(dates, values):
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value):
            continue
        clean.append((str(raw_date), value))

    precision = _precision(unit)
    change_unit = "percentage_points" if unit == "pct" else unit

    if len(clean) < 2:
        only_value = _reported(clean[0][1], precision) if clean else None
        return TrendFacts(
            fact_id=fact_id,
            metric=metric,
            scope=scope,
            unit=unit,
            change_unit=change_unit,
            display_precision=precision,
            epsilon=epsilon,
            point_count=len(clean),
            start_date=clean[0][0] if clean else None,
            end_date=clean[-1][0] if clean else None,
            start_value=only_value,
            end_value=only_value,
            shape=TrendShape.INSUFFICIENT_DATA,
            formatted_start=_formatted_value(only_value, unit, precision),
            formatted_end=_formatted_value(only_value, unit, precision),
        )

    clean_dates = [item[0] for item in clean]
    clean_values = [item[1] for item in clean]
    diffs = [clean_values[index] - clean_values[index - 1] for index in range(1, len(clean))]
    directions = [_direction(diff, epsilon) for diff in diffs]
    up_periods = directions.count(TrendDirection.UP)
    down_periods = directions.count(TrendDirection.DOWN)
    flat_periods = directions.count(TrendDirection.FLAT)
    net_change = clean_values[-1] - clean_values[0]
    overall = _direction(net_change, epsilon)

    if up_periods == 0 and down_periods == 0:
        shape = TrendShape.FLAT
    elif down_periods == 0:
        shape = TrendShape.MONOTONIC_UP
    elif up_periods == 0:
        shape = TrendShape.MONOTONIC_DOWN
    elif overall == TrendDirection.UP:
        shape = TrendShape.FLUCTUATING_NET_UP
    elif overall == TrendDirection.DOWN:
        shape = TrendShape.FLUCTUATING_NET_DOWN
    else:
        shape = TrendShape.FLUCTUATING_FLAT

    material_directions = [item for item in directions if item != TrendDirection.FLAT]
    direction_changes = sum(
        material_directions[index] != material_directions[index - 1]
        for index in range(1, len(material_directions))
    )
    minimum = min(clean_values)
    maximum = max(clean_values)
    min_index = clean_values.index(minimum)
    max_index = clean_values.index(maximum)
    recent = material_directions[-1] if material_directions else TrendDirection.FLAT
    reported_start = _reported(clean_values[0], precision)
    reported_end = _reported(clean_values[-1], precision)
    reported_change = _reported(net_change, precision)
    signed_change = _reported_decimal(net_change, precision)

    return TrendFacts(
        fact_id=fact_id,
        metric=metric,
        scope=scope,
        unit=unit,
        change_unit=change_unit,
        display_precision=precision,
        epsilon=epsilon,
        point_count=len(clean),
        start_date=clean_dates[0],
        end_date=clean_dates[-1],
        start_value=reported_start,
        end_value=reported_end,
        net_change=reported_change,
        overall_direction=overall,
        monotonic=shape in {
            TrendShape.MONOTONIC_UP,
            TrendShape.MONOTONIC_DOWN,
            TrendShape.FLAT,
        },
        shape=shape,
        up_periods=up_periods,
        down_periods=down_periods,
        flat_periods=flat_periods,
        direction_changes=direction_changes,
        min_value=_reported(minimum, precision),
        min_date=clean_dates[min_index],
        max_value=_reported(maximum, precision),
        max_date=clean_dates[max_index],
        largest_period_increase=_reported(
            max([diff for diff in diffs if diff > epsilon], default=0.0), precision
        ),
        largest_period_decrease=_reported(
            min([diff for diff in diffs if diff < -epsilon], default=0.0), precision
        ),
        recent_direction=recent,
        formatted_start=_formatted_value(reported_start, unit, precision),
        formatted_end=_formatted_value(reported_end, unit, precision),
        formatted_change=_formatted_change(reported_change, unit, precision),
        signed_change=signed_change,
        change_magnitude=abs(signed_change) if signed_change is not None else None,
        formatted_natural_change=_formatted_natural_change(
            signed_change, overall, unit, precision
        ),
    )
