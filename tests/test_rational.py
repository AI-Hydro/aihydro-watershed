"""Rational Method + printed-interval checks. Synthetic numbers, hand-verifiable."""
from decimal import Decimal

import pytest

from aihydro_watershed.terrain.rational import (
    check_reported,
    printed_interval,
    rational_peak,
    rational_peak_interval,
)


def test_unit_constants_agree():
    # 2 km2 == 200 ha == 2e6 m2; Q = 0.5 * 60 * 2 / 3.6
    expect = 0.5 * 60 * 2 / 3.6
    assert rational_peak(0.5, 60, 2, "km2") == pytest.approx(expect, rel=1e-12)
    assert rational_peak(0.5, 60, 200, "ha") == pytest.approx(expect, rel=1e-12)
    assert rational_peak(0.5, 60, 2e6, "m2") == pytest.approx(expect, rel=1e-12)


def test_hand_value_ha():
    # 0.35 * 100 * 50 / 360 = 4.8611...
    assert rational_peak(0.35, 100, 50, "ha") == pytest.approx(4.861111111, rel=1e-9)


@pytest.mark.parametrize(
    "args",
    [
        (0, 10, 1, "km2"), (-0.1, 10, 1, "km2"), (1.0001, 10, 1, "km2"),
        (0.5, 0, 1, "km2"), (0.5, float("nan"), 1, "km2"), (0.5, 10, float("inf"), "km2"),
        (0.5, 10, -1, "km2"), (0.5, 10, 1, "acre"), (0.5, 10, 1, "KM2"),
    ],
)
def test_strict_validation(args):
    with pytest.raises(ValueError):
        rational_peak(*args)


def test_c_equal_one_allowed():
    assert rational_peak(1.0, 36, 1, "km2") == pytest.approx(10.0)


def test_printed_interval_basic():
    lo, hi, d = printed_interval("0.35")
    assert (lo, hi, d) == (Decimal("0.345"), Decimal("0.355"), 2)
    assert printed_interval("12") == (Decimal("11.5"), Decimal("12.5"), 0)
    assert printed_interval(" 4.0 ")[2] == 1
    assert printed_interval("4.0")[:2] == (Decimal("3.95"), Decimal("4.05"))


@pytest.mark.parametrize("bad", ["1,234", "1,5", "1.234,5", "1e3", "-1", "", "abc", "1.", ".5", "1 2"])
def test_printed_interval_rejects(bad):
    with pytest.raises(ValueError):
        printed_interval(bad)


def test_interval_contains_nominal_and_is_monotone():
    lo, hi = rational_peak_interval("0.35", "100", "50", "ha")
    nominal = Decimal("0.35") * 100 * 50 / 360
    assert lo < nominal < hi
    assert lo == Decimal("0.345") * Decimal("99.5") * Decimal("49.5") / 360
    assert hi == Decimal("0.355") * Decimal("100.5") * Decimal("50.5") / 360


def test_interval_rejects_zero_reaching_input():
    with pytest.raises(ValueError):
        rational_peak_interval("0.5", "0", "10", "km2")
    with pytest.raises(ValueError):
        rational_peak_interval("0.5", "10", "0.0", "km2")  # nominal 0
    with pytest.raises(ValueError):
        rational_peak_interval("1.2", "10", "1", "km2")  # C > 1


def test_check_reported_consistent_within_rounding():
    # 0.35*100*50/360 = 4.861; printed "4.9" interval [4.85, 4.95] overlaps
    r = check_reported("0.35", "100", "50", "ha", "4.9")
    assert r.overlap and r.computed_q == pytest.approx(4.861111, rel=1e-6)
    assert r.abs_diff == pytest.approx(r.computed_q - 4.9)
    assert r.rel_diff == pytest.approx((r.computed_q - 4.9) / 4.9)
    assert "rounded to nearest" in r.assumption


def test_check_reported_flags_discrepancy():
    r = check_reported("0.35", "100", "50", "ha", "6.2")
    assert not r.overlap and r.rel_diff < -0.2
    assert r.reported_interval == (Decimal("6.15"), Decimal("6.25"))


def test_check_reported_units_and_validation():
    assert check_reported("0.5", "60", "2", "km2", "16.7").overlap  # 16.667
    with pytest.raises(ValueError):
        check_reported("0.5", "60", "2", "acre", "16.7")
    with pytest.raises(ValueError):
        check_reported("0.5", "60", "2", "km2", "0")


def test_numpy_scalars_accepted_and_unicode_digits_rejected():
    np = pytest.importorskip("numpy")
    assert rational_peak(np.float64(0.5), np.int64(10), np.int64(36), "km2") == pytest.approx(50.0)
    with pytest.raises(ValueError):
        printed_interval("١٢.٥")
