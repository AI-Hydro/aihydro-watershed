"""``extract_geomorphic_parameters`` and its result wrapper carry the stream-network metrics, metadata and flags.

The relief step and the MERIT file lookup are replaced by the synthetic region of ``test_stream_network``;
nothing is downloaded.
"""
from __future__ import annotations

import json
import math

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import mapping

import aihydro_watershed.characterize.geomorphic as G
import aihydro_watershed.characterize.stream_network as SN
from stream_network_fixture import POLY, _dem, _write_flowdir, _write_rivers

HKR_G = ("HKR", "G_Gray")
KEYS = SN.STREAM_NETWORK_KEYS


@pytest.fixture
def region(tmp_path, monkeypatch):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db"), _write_flowdir(tmp_path / "f.tif"))
    monkeypatch.setattr(SN, "resolve_merit_assets", lambda lat, lon, **k: a)
    monkeypatch.setattr(SN, "STREAM_NETWORK_THRESHOLD_KM2", 0.0)    # the toy basin is far below 25 km2

    def relief(geom, lat, lon, resolution=30):
        return {"H_m": 500.0, "Rh": 0.1, "Rp": 0.1, "mean_slope_pct": 5.0, "outlet_elev": 100.0, "z_max": 600.0,
                "_dem": _dem(), "_dem_product": "toy (test)"}

    monkeypatch.setattr(G, "_compute_relief_metrics", relief)
    return a


def _gdf():
    return gpd.GeoDataFrame(geometry=[POLY], crs="EPSG:4326")


def test_keys_are_measured_and_hkr_g_are_recomputed_from_them(region):
    p, units = G.extract_geomorphic_parameters(_gdf(), 40.0025, 0.007, delineation_method="merit_basins_hybrid")
    for k in KEYS:
        assert math.isfinite(p[k]), k
        assert k in units
    assert p["HKR"] == pytest.approx(p["DA_km2"] / (p["Cs_m_per_m"] * math.sqrt(p["D_km_per_km2"])), rel=1e-12)
    assert p["G_Gray"] == pytest.approx(p["Lca_km"] / math.sqrt(p["Cs_m_per_m"]), rel=1e-12)
    assert p["Rn"] == pytest.approx(0.5 * p["D_km_per_km2"], rel=1e-12)       # H = 500 m
    assert p["stream_network_flags"] == []
    meta = p["stream_network"]
    assert meta["delineation_method_used"] == "merit_basins_hybrid" and meta["n_reaches"] == 5
    assert meta["flowpath_elevation_source"] == "toy (test)"


def test_relief_failure_keeps_network_values_and_nans_what_needs_relief(region, monkeypatch):
    monkeypatch.setattr(G, "_compute_relief_metrics", lambda *a, **k: {
        "flag": "relief_unavailable:X", "H_m": np.nan, "Rh": np.nan, "Rp": np.nan, "mean_slope_pct": np.nan})
    p, _ = G.extract_geomorphic_parameters(_gdf(), 40.0025, 0.007, delineation_method="merit_basins_hybrid")
    assert math.isfinite(p["D_km_per_km2"]) and math.isfinite(p["MCh_km"])
    assert math.isnan(p["Rn"])
    assert "flowpath_unavailable:elevation_unavailable" in p["stream_network_flags"]
    assert math.isnan(p["Cs_m_per_m"]) and math.isnan(p["HKR"]) and math.isnan(p["G_Gray"])


def test_unstaged_network_gives_nan_for_all_ten_keys_and_the_reason(monkeypatch):
    a = SN.MeritAssets("73", None, None, "rivers_not_staged", "flowdir_not_staged")
    monkeypatch.setattr(SN, "resolve_merit_assets", lambda lat, lon, **k: a)
    monkeypatch.setattr(G, "_compute_relief_metrics", lambda *a, **k: {"H_m": 500.0, "Rh": 0.1, "Rp": 0.1,
                                                                        "mean_slope_pct": 5.0})
    p, _ = G.extract_geomorphic_parameters(_gdf(), 40.0025, 0.007, delineation_method="merit_basins_hybrid")
    assert all(math.isnan(p[k]) for k in KEYS)
    assert p["stream_network_flags"] == ["stream_network_unavailable:rivers_not_staged",
                                         "flowpath_unavailable:flowdir_not_staged"]


def test_result_wrapper_surfaces_meta_flags_and_is_json_serialisable(region):
    res = G.extract_geomorphic_parameters_result(mapping(POLY), 40.0025, 0.007, delineation_method="nldi_comid")
    d = res.data
    assert d["quality_flags"] == ["STREAM_NETWORK_TIER_MISMATCH"] == d["stream_network_flags"]
    assert d["stream_network"]["delineation_method_used"] == "nldi_comid"
    assert d["stream_network"]["stream_network_threshold_km2"] == SN.STREAM_NETWORK_THRESHOLD_KM2
    assert all(isinstance(d[k], float) for k in KEYS)
    assert "approximated_attrs" not in d and "stream_metrics_flag" not in d
    assert res.meta.params["delineation_method"] == "nldi_comid"
    assert any("MERIT" in s.name for s in res.meta.sources)
    json.dumps(d)


def test_summary_does_not_call_the_values_approximate(region):
    txt = G.get_geomorphic_summary(_gdf(), 40.0025, 0.007)
    assert "approximate" not in txt and "stand-in" not in txt
