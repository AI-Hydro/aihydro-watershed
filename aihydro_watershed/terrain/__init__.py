"""Terrain / runoff intelligence: curve number, event runoff, erosion, Rational Method, IDF.

``rational`` and ``idf`` are pure-Python (stdlib only) and re-exported here; the
other submodules are imported on demand.
"""
from aihydro_watershed.terrain.idf import (
    IDFModel,
    LogLinearPowerIDF,
    PowerLawIDF,
    alternating_block_hyetograph,
    implied_duration,
)
from aihydro_watershed.terrain.rational import (
    RationalCheck,
    check_reported,
    printed_interval,
    rational_peak,
    rational_peak_interval,
)

__all__ = [
    "IDFModel",
    "LogLinearPowerIDF",
    "PowerLawIDF",
    "RationalCheck",
    "alternating_block_hyetograph",
    "check_reported",
    "implied_duration",
    "printed_interval",
    "rational_peak",
    "rational_peak_interval",
]
