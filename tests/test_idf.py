"""IDF models and alternating-block hyetograph. Synthetic, analytic checks."""
import math

import pytest

from aihydro_watershed.terrain.idf import (
    IDFModel,
    LogLinearPowerIDF,
    PowerLawIDF,
    alternating_block_hyetograph,
    implied_duration,
)


def test_powerlaw_values_and_units():
    idf = PowerLawIDF(lambda T: 100.0 * T**0.2, lambda T: -0.5)
    assert isinstance(idf, IDFModel)
    assert (idf.intensity_unit, idf.depth_unit, idf.duration_unit) == ("mm/h", "mm", "min")
    assert idf.intensity(1, 100) == pytest.approx(10.0)  # 100 * 100**-0.5
    assert idf.depth(1, 100) == pytest.approx(10.0 * 100 / 60)
    assert idf.intensity(32, 100) == pytest.approx(10.0 * 32**0.2)  # 32**0.2 == 2


def test_loglinear_matches_definition():
    idf = LogLinearPowerIDF(a1=10, a0=50, b1=-0.01, b0=-0.6)
    T, D = 25.0, 45.0
    a, b = 10 * math.log(T) + 50, -0.01 * math.log(T) - 0.6
    assert idf.intensity(T, D) == pytest.approx(a * D**b, rel=1e-12)
    assert idf.coefficients(T) == pytest.approx((a, b))


def test_validation():
    idf = LogLinearPowerIDF(10, 50, -0.01, -0.6)
    for T, D in [(0, 10), (-1, 10), (10, 0), (10, float("nan")), (10, -5)]:
        with pytest.raises(ValueError):
            idf.intensity(T, D)
    with pytest.raises(ValueError):  # a(T) <= 0 at small T
        LogLinearPowerIDF(-100, 10, 0, -0.5).intensity(100, 10)


def test_implied_duration_roundtrip():
    idf = LogLinearPowerIDF(10, 50, -0.01, -0.6)
    for T, D in [(2, 5), (10, 60), (100, 1440)]:
        assert implied_duration(idf, T, idf.intensity(T, D)) == pytest.approx(D, rel=1e-9)


def test_implied_duration_errors():
    with pytest.raises(ValueError):
        implied_duration(PowerLawIDF(lambda T: 10, lambda T: 0.0), 10, 5)
    with pytest.raises(ValueError):
        implied_duration(PowerLawIDF(lambda T: 10, lambda T: -0.5), 10, -5)


@pytest.mark.parametrize("dur,step", [(60, 10), (120, 5), (30, 30), (180, 15), (35, 5)])
def test_hyetograph_total_and_shape(dur, step):
    idf = LogLinearPowerIDF(12, 40, -0.02, -0.65)
    h = alternating_block_hyetograph(idf, 50, dur, step)
    n = dur // step
    assert len(h) == n
    assert abs(sum(h) - idf.depth(50, dur)) < 1e-9
    assert all(x >= 0 for x in h)
    peak = h.index(max(h))
    assert peak == (n - 1) // 2
    # non-increasing away from the peak on each side
    right = h[peak:]
    left = h[: peak + 1][::-1]
    assert right == sorted(right, reverse=True) and left == sorted(left, reverse=True)


def test_hyetograph_analytic_increments():
    # b = -0.5, a = 60: I = 60 D**-0.5, depth = D**0.5 mm
    idf = PowerLawIDF(lambda T: 60.0, lambda T: -0.5)
    h = alternating_block_hyetograph(idf, 10, 4, 1)  # depths 1, sqrt2, sqrt3, 2
    inc = [1.0, math.sqrt(2) - 1, math.sqrt(3) - math.sqrt(2), 2 - math.sqrt(3)]
    # n=4, centre index 1: ranks -> positions 1,2,0,3
    assert h == pytest.approx([inc[2], inc[0], inc[1], inc[3]])


def test_hyetograph_rejects_bad_inputs():
    idf = LogLinearPowerIDF(12, 40, -0.02, -0.65)
    with pytest.raises(ValueError):
        alternating_block_hyetograph(idf, 10, 25, 10)
    with pytest.raises(ValueError):
        alternating_block_hyetograph(idf, 10, 60, 0)
    convex = PowerLawIDF(lambda T: 10.0, lambda T: 0.5)  # depth convex in D
    with pytest.raises(ValueError):
        alternating_block_hyetograph(convex, 10, 60, 10)


def test_hyetograph_block_limit_guards_unit_mistakes():
    idf = LogLinearPowerIDF(0.0, 100.0, 0.0, -0.5)
    with pytest.raises(ValueError, match="exceeds the limit"):
        alternating_block_hyetograph(idf, 10, 1e9, 1)


def test_implied_duration_overflow_is_valueerror():
    idf = LogLinearPowerIDF(0.0, 10.0, 0.0, 1e-4)
    with pytest.raises(ValueError, match="overflows"):
        implied_duration(idf, 10, 500.0)
