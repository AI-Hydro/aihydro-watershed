"""
Rational Method peak discharge and printed-number interval checking.

Pure-compute, no I/O. Two uses:

* ``rational_peak`` evaluates Q = C·i·A (Kuichling 1889; see e.g. Chow, Maidment &
  Mays 1988, *Applied Hydrology*, ch. 15) with the unit constant for the area unit:

      km2:  Q [m3/s] = C · i [mm/h] · A [km2] / 3.6
      ha:   Q [m3/s] = C · i [mm/h] · A [ha]  / 360
      m2:   Q [m3/s] = C · i [mm/h] · A [m2]  / 3 600 000

* ``check_reported`` re-derives a peak from *printed* inputs and compares it with a
  *printed* result. A printed decimal is not an exact number: "0.35" stands for any
  value in [0.345, 0.355]. ``printed_interval`` makes that explicit and
  ``rational_peak_interval`` propagates it through the (monotone) product, so a
  discrepancy can be separated from rounding noise.

Rounding assumption (stated in every ``RationalCheck``): a printed decimal is
the true value rounded to nearest at its last printed digit, so the half-unit
of that digit bounds the error. Trailing zeros of a bare integer ("1200") are
treated as printed digits; if they are placeholders the interval is too narrow.
Decimal arithmetic is used throughout so interval endpoints are exact.
"""
from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Tuple

__all__ = [
    "AREA_UNIT_DIVISORS",
    "RationalCheck",
    "check_reported",
    "printed_interval",
    "rational_peak",
    "rational_peak_interval",
]

# Q [m3/s] = C * i [mm/h] * A [unit] / divisor
AREA_UNIT_DIVISORS = {
    "km2": Decimal("3.6"),
    "ha": Decimal("360"),
    "m2": Decimal("3600000"),
}

_NUMBER_RE = re.compile(r"^[+]?(\d+)(?:\.(\d+))?$", re.ASCII)

ROUNDING_ASSUMPTION = (
    "each printed decimal is the true value rounded to nearest at its last printed "
    "digit (half-unit of that digit); integers are taken at their last printed digit"
)


def _divisor(area_unit: str) -> Decimal:
    try:
        return AREA_UNIT_DIVISORS[area_unit]
    except (KeyError, TypeError):
        raise ValueError(
            f"unknown area_unit {area_unit!r}; expected one of {sorted(AREA_UNIT_DIVISORS)}"
        ) from None


def _positive_finite(name: str, value: float) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        fv = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large, got {value!r}") from None
    if not math.isfinite(fv) or fv <= 0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value)) if isinstance(value, (int, float)) else Decimal(repr(fv))


def _validate(c, intensity_mm_h, area, area_unit) -> Tuple[Decimal, Decimal, Decimal, Decimal]:
    div = _divisor(area_unit)
    dc = _positive_finite("c", c)
    if dc > 1:
        raise ValueError(f"c must satisfy 0 < c <= 1, got {c!r}")
    di = _positive_finite("intensity_mm_h", intensity_mm_h)
    da = _positive_finite("area", area)
    return dc, di, da, div


def rational_peak(c: float, intensity_mm_h: float, area: float, area_unit: str) -> float:
    """Rational Method peak discharge in m3/s.

    ``c`` runoff coefficient (0 < c <= 1); ``intensity_mm_h`` rainfall intensity in
    mm/h at the time of concentration; ``area`` in ``area_unit`` in
    {"km2", "ha", "m2"}. Raises ``ValueError`` on non-positive/non-finite inputs,
    c outside (0, 1], or an unknown unit.
    """
    dc, di, da, div = _validate(c, intensity_mm_h, area, area_unit)
    return float(dc * di * da / div)


def printed_interval(text: str) -> Tuple[Decimal, Decimal, int]:
    """Interval implied by a printed decimal string: ``(lo, hi, decimals)``.

    ``lo``/``hi`` are ``value -/+ 0.5 * 10**-decimals`` (``Decimal``); ``decimals`` is
    the number of digits after the point. Only plain ``123`` / ``12.50`` strings
    are accepted: thousands separators, decimal commas, exponents, signs other
    than a leading ``+``, and surrounding text raise ``ValueError`` (a comma is
    ambiguous between a thousands separator and a decimal mark).
    """
    if not isinstance(text, str):
        raise TypeError(f"printed number must be a str, got {type(text).__name__}")
    s = text.strip()
    if "," in s:
        raise ValueError(f"ambiguous comma in {text!r}; use a plain decimal point, no separators")
    m = _NUMBER_RE.match(s)
    if not m:
        raise ValueError(f"not a plain printed decimal: {text!r}")
    decimals = len(m.group(2) or "")
    value = Decimal(s)
    half = Decimal(5).scaleb(-decimals - 1)  # 0.5 * 10**-decimals
    return value - half, value + half, decimals


def _interval_inputs(c_text, i_text, area_text, area_unit):
    div = _divisor(area_unit)
    ivs = [printed_interval(t) for t in (c_text, i_text, area_text)]
    for name, (lo, hi, _), t in zip(("c", "intensity", "area"), ivs, (c_text, i_text, area_text)):
        nominal = Decimal(t.strip())
        if nominal <= 0:
            raise ValueError(f"{name} must be positive, got {t!r}")
    if Decimal(c_text.strip()) > 1:
        raise ValueError(f"c must satisfy 0 < c <= 1, got {c_text!r}")
    return ivs, div


def rational_peak_interval(
    c_text: str, i_text: str, area_text: str, area_unit: str
) -> Tuple[Decimal, Decimal]:
    """Interval ``(q_lo, q_hi)`` in m3/s for Q = C·i·A from printed inputs.

    The product of positive factors is monotone in each, so the bounds are the
    products of the lower and of the upper endpoints. A lower endpoint at or
    below zero (e.g. "0.0") is rejected. The upper endpoint of C is not clipped
    at 1: the interval is what the printed digits allow.
    """
    ivs, div = _interval_inputs(c_text, i_text, area_text, area_unit)
    lo = Decimal(1)
    hi = Decimal(1)
    for a, b, _ in ivs:
        if a <= 0:
            raise ValueError("printed interval reaches zero; input too coarse for a product bound")
        lo *= a
        hi *= b
    return lo / div, hi / div


@dataclass(frozen=True)
class RationalCheck:
    """Result of comparing a printed peak with one recomputed from printed inputs."""

    computed_q: float  # from the printed (nominal) inputs, m3/s
    reported_q: float  # nominal printed value, m3/s
    abs_diff: float  # computed - reported
    rel_diff: float  # (computed - reported) / reported
    computed_interval: Tuple[Decimal, Decimal]
    reported_interval: Tuple[Decimal, Decimal]
    overlap: bool  # the two intervals intersect: consistent within rounding
    assumption: str = ROUNDING_ASSUMPTION


def check_reported(
    c_text: str,
    i_text: str,
    area_text: str,
    area_unit: str,
    q_reported_text: str,
) -> RationalCheck:
    """Compare a printed peak discharge with Q recomputed from printed C, i, A.

    ``overlap`` is True when the computed interval (inputs' rounding) and the
    reported interval (the printed Q's rounding) intersect, i.e. the printed
    figures are consistent given rounding alone. ``rel_diff`` is relative to the
    reported value. The reported Q must be in m3/s.
    """
    ivs, div = _interval_inputs(c_text, i_text, area_text, area_unit)
    c, i, a = (Decimal(t.strip()) for t in (c_text, i_text, area_text))
    q_nom = c * i * a / div
    c_iv = rational_peak_interval(c_text, i_text, area_text, area_unit)
    r_lo, r_hi, _ = printed_interval(q_reported_text)
    q_rep = Decimal(q_reported_text.strip())
    if q_rep <= 0:
        raise ValueError(f"reported Q must be positive, got {q_reported_text!r}")
    return RationalCheck(
        computed_q=float(q_nom),
        reported_q=float(q_rep),
        abs_diff=float(q_nom - q_rep),
        rel_diff=float((q_nom - q_rep) / q_rep),
        computed_interval=c_iv,
        reported_interval=(r_lo, r_hi),
        overlap=bool(c_iv[0] <= r_hi and r_lo <= c_iv[1]),
    )
