"""
Intensity-Duration-Frequency (IDF) models and the alternating-block hyetograph.

Pure-compute, no I/O. Conventions are explicit on every model:

* return period ``T`` in years, duration ``D`` in **minutes**,
* intensity in **mm/h**, depth in **mm** (``depth = intensity * D / 60``).

Models are power laws in duration, ``I = a(T) · D**b(T)`` with ``b`` normally in
(-1, 0) so that intensity falls and depth rises with duration:

* ``PowerLawIDF(a_of_T, b_of_T)``: arbitrary callables of ``T``.
* ``LogLinearPowerIDF(a1, a0, b1, b0)``: ``a = a1·ln T + a0``, ``b = b1·ln T + b0``.

``alternating_block_hyetograph`` builds a centre-peaked design storm (Chow,
Maidment & Mays 1988, §14.4) from incremental depths of the IDF curve.
``implied_duration`` inverts the curve for D, to diagnose which duration a
reported intensity corresponds to.
"""
from __future__ import annotations

import math
import numbers
from typing import Callable, List, Protocol, runtime_checkable

__all__ = [
    "IDFModel",
    "LogLinearPowerIDF",
    "PowerLawIDF",
    "alternating_block_hyetograph",
    "implied_duration",
]

INTENSITY_UNIT = "mm/h"
DEPTH_UNIT = "mm"
DURATION_UNIT = "min"
RETURN_PERIOD_UNIT = "yr"


@runtime_checkable
class IDFModel(Protocol):
    """Minimal IDF interface: intensity (mm/h) and depth (mm) at (T yr, D min)."""

    intensity_unit: str
    depth_unit: str
    duration_unit: str

    def intensity(self, T: float, D_min: float) -> float: ...

    def depth(self, T: float, D_min: float) -> float: ...


#: Upper bound on blocks per hyetograph; guards against unit mistakes (e.g. seconds as minutes).
MAX_HYETOGRAPH_BLOCKS = 100_000


def _pos(name: str, v: float) -> float:
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {type(v).__name__}")
    try:
        fv = float(v)
    except OverflowError:
        raise ValueError(f"{name} is too large, got {v!r}") from None
    if not math.isfinite(fv) or fv <= 0:
        raise ValueError(f"{name} must be positive and finite, got {v!r}")
    return fv


class PowerLawIDF:
    """``I(T, D) = a(T) · D**b(T)`` with D in minutes, I in mm/h."""

    intensity_unit = INTENSITY_UNIT
    depth_unit = DEPTH_UNIT
    duration_unit = DURATION_UNIT
    return_period_unit = RETURN_PERIOD_UNIT

    def __init__(self, a_of_T: Callable[[float], float], b_of_T: Callable[[float], float]):
        self._a, self._b = a_of_T, b_of_T

    def coefficients(self, T: float) -> "tuple[float, float]":
        """``(a, b)`` at return period ``T``; ``a`` must be > 0 and ``b`` finite."""
        T = _pos("T", T)
        a, b = float(self._a(T)), float(self._b(T))
        if not math.isfinite(a) or a <= 0:
            raise ValueError(f"IDF coefficient a(T={T}) must be positive and finite, got {a}")
        if not math.isfinite(b):
            raise ValueError(f"IDF exponent b(T={T}) must be finite, got {b}")
        return a, b

    def intensity(self, T: float, D_min: float) -> float:
        """Intensity in mm/h."""
        a, b = self.coefficients(T)
        return a * _pos("D_min", D_min) ** b

    def depth(self, T: float, D_min: float) -> float:
        """Depth in mm over ``D_min`` minutes."""
        return self.intensity(T, D_min) * _pos("D_min", D_min) / 60.0


class LogLinearPowerIDF(PowerLawIDF):
    """``a = a1·ln T + a0``, ``b = b1·ln T + b0``; ``I = a·D**b`` (D min, I mm/h)."""

    def __init__(self, a1: float, a0: float, b1: float, b0: float):
        self.a1, self.a0, self.b1, self.b0 = map(float, (a1, a0, b1, b0))
        super().__init__(
            lambda T: self.a1 * math.log(T) + self.a0,
            lambda T: self.b1 * math.log(T) + self.b0,
        )


def implied_duration(idf: IDFModel, T: float, intensity_mm_h: float) -> float:
    """Duration (min) at which the model gives ``intensity_mm_h`` at return period T.

    Extrapolation beyond the durations the IDF was fitted on is not checked.

    Solves ``a·D**b = I`` as ``D = (I/a)**(1/b)``; needs a power-law model
    (``coefficients``) and ``b != 0``.
    """
    if not hasattr(idf, "coefficients"):
        raise TypeError("implied_duration needs a power-law IDF exposing coefficients(T)")
    i = _pos("intensity_mm_h", intensity_mm_h)
    a, b = idf.coefficients(T)
    if b == 0:
        raise ValueError("b(T) == 0: intensity is independent of duration, cannot invert")
    try:
        return float((i / a) ** (1.0 / b))
    except OverflowError:
        raise ValueError(
            f"implied duration overflows for T={T}, I={i}, a={a}, b={b}; "
            "the intensity is far outside the model's range"
        ) from None


def alternating_block_hyetograph(
    idf: IDFModel, T: float, duration_min: float, step_min: float
) -> List[float]:
    """Centre-peaked design hyetograph: depth (mm) in each of the ``n`` steps.

    Incremental depths ``depth(kΔ) - depth((k-1)Δ)`` are ranked largest first and
    placed alternately after and before the central block (largest at index
    ``(n-1)//2``, second largest right of it, third left, ...). Requires
    ``duration_min`` to be an integer multiple of ``step_min`` and the increments
    to be non-negative and non-increasing (a concave depth curve, i.e. ``-1 < b < 0``
    for the power-law models). The sum equals ``idf.depth(T, duration_min)``
    (telescoping; agreement to floating-point rounding, tested at 1e-9).
    """
    duration_min, step_min = _pos("duration_min", duration_min), _pos("step_min", step_min)
    ratio = duration_min / step_min
    n = round(ratio)
    if n > MAX_HYETOGRAPH_BLOCKS:
        raise ValueError(
            f"{n} blocks exceeds the limit of {MAX_HYETOGRAPH_BLOCKS}; check the units of "
            "duration_min and step_min (both minutes)"
        )
    if n < 1 or abs(ratio - n) > 1e-9 * max(1.0, ratio):
        raise ValueError("duration_min must be an integer multiple of step_min")
    cum = [0.0] + [idf.depth(T, k * step_min) for k in range(1, n + 1)]
    inc = [cum[k] - cum[k - 1] for k in range(1, n + 1)]
    tol = 1e-12 * max(1.0, cum[-1])
    if any(x < -tol for x in inc) or any(inc[k] > inc[k - 1] + tol for k in range(1, n)):
        raise ValueError(
            "incremental depths are not non-negative and non-increasing; "
            "the alternating-block method needs a concave depth curve (-1 < b < 0)"
        )
    c = (n - 1) // 2
    positions = [c] + [c + (k + 1) // 2 if k % 2 else c - (k + 1) // 2 for k in range(1, n)]
    out = [0.0] * n
    for rank, pos in enumerate(positions):
        out[pos] = inc[rank]
    return out
