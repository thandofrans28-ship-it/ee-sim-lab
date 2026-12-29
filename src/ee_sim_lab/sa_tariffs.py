"""South African Residential IBT & Eskom-Style Seasonal TOU Tariff Calculator.

Models simplified research representations of South African electricity tariffs:
- Inclining Block Tariff (IBT) residential blocks (e.g. Block 1: 0-600 kWh,
  Block 2: >600 kWh) plus fixed daily/monthly network capacity charges.
- Time-of-Use (TOU) weekday Peak / Standard / Off-Peak energy schedules for
  High-Demand (winter: Jun-Aug) vs Low-Demand (summer: Sep-May) seasons.

Note: Tariff rates are parameterized inputs so researchers can supply exact
NERSA-approved municipal or Eskom schedule rates for any tariff year.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IBTBlock:
    upper_kwh: float | None  # None for unbounded top block
    rate_zar_per_kwh: float


@dataclass(frozen=True)
class TOUSchedule:
    peak_zar_per_kwh: float
    standard_zar_per_kwh: float
    offpeak_zar_per_kwh: float
    fixed_monthly_zar: float = 0.0
    # Standard Eskom weekday TOU hours (0..23)
    peak_hours: tuple[int, ...] = (7, 8, 9, 18, 19)
    offpeak_hours: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 22, 23)

    def rate_for_hour(self, hour: int, is_weekend: bool = False) -> float:
        h = hour % 24
        if is_weekend:
            return self.offpeak_zar_per_kwh if h in self.offpeak_hours or h in (6, 12, 13, 14, 15, 16, 17, 20, 21) else self.standard_zar_per_kwh
        if h in self.peak_hours:
            return self.peak_zar_per_kwh
        if h in self.offpeak_hours:
            return self.offpeak_zar_per_kwh
        return self.standard_zar_per_kwh


def calculate_ibt_bill_zar(
    monthly_kwh: float,
    blocks: list[IBTBlock],
    fixed_monthly_zar: float = 0.0,
    vat_rate: float = 0.15,
) -> dict[str, float]:
    """Compute monthly Inclining Block Tariff bill (ex-VAT, VAT, and inc-VAT ZAR)."""
    if monthly_kwh < 0:
        raise ValueError("monthly_kwh must be non-negative")
    if not blocks:
        raise ValueError("At least one IBT block is required")

    remaining = monthly_kwh
    prev_upper = 0.0
    energy_zar = 0.0

    for blk in blocks:
        if remaining <= 0:
            break
        if blk.upper_kwh is None:
            tier_kwh = remaining
        else:
            width = max(0.0, blk.upper_kwh - prev_upper)
            tier_kwh = min(remaining, width)
            prev_upper = blk.upper_kwh
        energy_zar += tier_kwh * blk.rate_zar_per_kwh
        remaining -= tier_kwh

    ex_vat = energy_zar + fixed_monthly_zar
    vat = ex_vat * vat_rate
    return {
        "energy_zar": round(energy_zar, 2),
        "fixed_zar": round(fixed_monthly_zar, 2),
        "ex_vat_zar": round(ex_vat, 2),
        "vat_zar": round(vat, 2),
        "total_inc_vat_zar": round(ex_vat + vat, 2),
    }


def calculate_tou_daily_bill_zar(
    hourly_kwh: list[float],
    schedule: TOUSchedule,
    is_weekend: bool = False,
) -> dict[str, float]:
    """Compute 24-hour TOU energy cost broken down by Peak, Standard, and Off-Peak."""
    if len(hourly_kwh) != 24:
        raise ValueError("hourly_kwh must contain exactly 24 hourly values")

    peak_zar = 0.0
    std_zar = 0.0
    off_zar = 0.0

    for h, kwh in enumerate(hourly_kwh):
        if kwh < 0:
            raise ValueError("hourly_kwh values must be non-negative")
        rate = schedule.rate_for_hour(h, is_weekend=is_weekend)
        cost = kwh * rate
        if rate == schedule.peak_zar_per_kwh:
            peak_zar += cost
        elif rate == schedule.offpeak_zar_per_kwh:
            off_zar += cost
        else:
            std_zar += cost

    return {
        "peak_zar": round(peak_zar, 2),
        "standard_zar": round(std_zar, 2),
        "offpeak_zar": round(off_zar, 2),
        "total_energy_zar": round(peak_zar + std_zar + off_zar, 2),
    }
