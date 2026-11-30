"""APPROXIMATED_NO_STREAM_NETWORK: the ten stand-in stream metrics are labelled, with no value change.

``_compute_stream_metrics_approximate`` extracts no stream network (D from relief, MCh = 1.5 Lb). The
labelling must not alter a number: ``_PINNED`` holds the float.hex() values the code produced on
origin/main (0.4.7) for the synthetic DEM below, and the output must equal them bit for bit. Offline.
"""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from shapely.geometry import box, mapping

import aihydro_watershed.characterize._dem as D
import aihydro_watershed.characterize.geomorphic as G

GEOM = box(10.0, 50.0, 10.08, 50.08)
KEYS = (
    "D_km_per_km2", "Rn", "C_km2_per_km", "Rf", "Cf_per_km2", "MCh_km",
    "Cs_m_per_m", "Slope_10_85_m_per_m", "HKR", "G_Gray",
)

# float.hex() of each value from origin/main 0.4.7 on this fixture (captured before the change).
_PINNED = {
    "C_km2_per_km": "0x1.085d175d9c094p+0",
    "Cf_per_km2": "0x1.efcd4ad46fd48p-1",
    "Cs_m_per_m": "0x1.1d0632b96622ep-5",
    "DA_km2": "0x1.97f74e41e53a8p+5",
    "D_km_per_km2": "0x1.efcd4ad46fd48p-1",
    "G_Gray": "0x1.c5cfd565e55f7p+4",
    "HKR": "0x1.745c2d5ef2977p+10",
    "H_m": "0x1.d45cf626ea6b0p+8",
    "Lb_km": "0x1.5294ad00f2818p+3",
    "Lca_km": "0x1.52988e960aac1p+2",
    "Ls_pct": "0x1.f88c4a0000000p+2",
    "MCh_km": "0x1.aec3f4f6ebd71p+3",
    "Rf": "0x1.b01332e4f667dp+0",
    "Rh": "0x1.ab894c1619345p-5",
    "Rn": "0x1.d06e412e06bddp-2",
    "Slope_10_85_m_per_m": "0x1.ab894c1619345p-6",
}


def _dem():
    lon = 10 + np.arange(300) / 3600
    lat = (50 + np.arange(300) / 3600)[::-1]
    Z = 500 + 0.0723 * (np.arange(300)[None, :] * 21.7) * np.ones((300, 1))
    return xr.DataArray(Z, dims=("y", "x"), coords={"y": lat, "x": lon}).rio.write_crs("EPSG:4326")


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(D, "fetch_dem", lambda g, resolution=30, prefer="auto": (_dem(), "GLO30", "gee"))


@pytest.fixture
def relief_fails(served, monkeypatch):
    monkeypatch.setattr(type(_dem().rio), "reproject",
                        lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("proj db")))


def _gdf():
    return gpd.GeoDataFrame(geometry=[GEOM], crs="EPSG:4326")


def test_constants_name_the_ten_keys():
    assert G.APPROXIMATED_NO_STREAM_NETWORK == "APPROXIMATED_NO_STREAM_NETWORK"
    assert tuple(G.APPROXIMATED_STREAM_ATTRS) == KEYS


def test_values_are_bit_identical_to_origin_main(served):
    params, _ = G.extract_geomorphic_parameters(_gdf(), 50.0, 10.0)
    for k, hexval in _PINNED.items():
        assert float(params[k]).hex() == hexval, k


def test_flag_on_the_normal_path(served):
    params, _ = G.extract_geomorphic_parameters(_gdf(), 50.0, 10.0)
    assert params["stream_metrics_flag"] == G.APPROXIMATED_NO_STREAM_NETWORK
    assert all(k in params for k in KEYS)


def test_flag_on_the_relief_failure_path_and_values_stay_nan(relief_fails):
    params, _ = G.extract_geomorphic_parameters(_gdf(), 50.0, 10.0)
    assert params["stream_metrics_flag"] == G.APPROXIMATED_NO_STREAM_NETWORK
    assert params["relief_flag"].startswith("relief_unavailable:")
    for k in ("D_km_per_km2", "Rn", "C_km2_per_km", "Rf", "Cf_per_km2", "Cs_m_per_m",
              "Slope_10_85_m_per_m", "HKR", "G_Gray"):
        assert math.isnan(params[k]), k


def test_flag_on_the_error_path(monkeypatch):
    monkeypatch.setattr(G, "_compute_drainage_area", lambda g: (_ for _ in ()).throw(RuntimeError("boom")))
    params, _ = G.extract_geomorphic_parameters(_gdf(), 50.0, 10.0)
    assert params["stream_metrics_flag"] == G.APPROXIMATED_NO_STREAM_NETWORK
    assert math.isnan(params["D_km_per_km2"])


def test_result_wrapper_carries_quality_flags_and_approximated_attrs(served):
    res = G.extract_geomorphic_parameters_result(mapping(GEOM), 50.0, 10.0)
    assert res.data["stream_metrics_flag"] == "APPROXIMATED_NO_STREAM_NETWORK"
    assert res.data["quality_flags"] == ["APPROXIMATED_NO_STREAM_NETWORK"]
    assert res.data["approximated_attrs"] == list(KEYS)
    for k in KEYS:
        assert k in res.data
    assert float(res.data["D_km_per_km2"]).hex() == _PINNED["D_km_per_km2"]


def test_result_wrapper_flags_on_relief_failure(relief_fails):
    res = G.extract_geomorphic_parameters_result(mapping(GEOM), 50.0, 10.0)
    assert res.data["quality_flags"] == ["APPROXIMATED_NO_STREAM_NETWORK"]
    assert res.data["approximated_attrs"] == list(KEYS)
    assert str(res.data["relief_flag"]).startswith("relief_unavailable:")
    assert res.data["D_km_per_km2"] is None


def test_docstrings_say_stand_in():
    assert "stand-in" in (G.extract_geomorphic_parameters.__doc__ or "")
    assert "stand-in" in (G._compute_stream_metrics_approximate.__doc__ or "")
    assert "stand-in" in (G.extract_geomorphic_parameters_result.__doc__ or "")
