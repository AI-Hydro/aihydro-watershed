"""Stream-network geomorphic metrics from a real (here: synthetic) reach set and flow-direction grid.

Offline. Expected values are worked out by hand from the fixture below, to 1e-6. Where a geodesic length
is needed the test recomputes it with ``pyproj.Geod.inv`` between the *known* cell centres of the known
path, independent of the pyflwdir routing under test.

Fixture (EPSG:4326, cell 0.001 deg, 7 x 3 cells, origin lon 0, lat 40.005)::

    row 0   SE  .   .   S   .   .   .        D8 codes: E=1 SE=2 S=4 ; 247 = no data ; 0 = pit
    row 1   .   SE  .   S   .   .   .
    row 2   E   E   E   E   E   E   pit     trunk, outlet at (2, 6)

The longest flow path starts at (0, 0): two diagonal steps then four steps east. It is longer than the
trunk's own 6 east steps and than the (0, 3) tributary (2 south + 3 east).
"""
from __future__ import annotations

import math
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import aihydro_watershed.characterize.geomorphic as G
import aihydro_watershed.characterize.stream_network as SN
from stream_network_fixture import (
    GEOD, NAN, PATH_RC, PATH_Z, POLY, REACHES, TF, _centre, _d8, _dem, _frac, _geod_m, _write_flowdir,
    _write_rivers,
)

@pytest.fixture
def assets(tmp_path):
    return SN.MeritAssets("73", _write_rivers(tmp_path / "rivers73.db"), _write_flowdir(tmp_path / "flowdir73.tif"))


def _run(assets, **kw):
    # the toy basin is far smaller than the 25 km2 network threshold; the threshold tests pass their own
    args = dict(DA_km2=2.0, Lp_km=6.0, H_m=500.0, dem=_dem(), dem_source="toy", delineation_method="merit_basins_hybrid",
                threshold_km2=0.0)
    args.update(kw)
    return SN.compute_stream_network_metrics(POLY, 40.0025, 0.007, assets=assets, **args)


# ── network metrics: pure arithmetic, worked by hand ──────────────────────────────────────────────

def test_network_metrics_hand_values():
    # clipped lengths 3 + 2 + 0.5 + 1.6 = 7.1 km; links with fraction >= 0.5: first three (0.5 counts)
    table = pd.DataFrame({"comid": [1, 2, 3, 4], "full_km": [3.0, 2.0, 1.0, 4.0],
                          "clipped_km": [3.0, 2.0, 0.5, 1.6], "fraction": [1.0, 1.0, 0.5, 0.4]})
    m = SN.network_metrics(table, DA_km2=10.0, Lp_km=20.0, H_m=500.0)
    assert m["D_km_per_km2"] == pytest.approx(0.71, abs=1e-9)
    assert m["Cf_per_km2"] == pytest.approx(0.3, abs=1e-9)
    assert m["C_km2_per_km"] == pytest.approx(1 / 0.71, abs=1e-9)
    assert m["Rf"] == pytest.approx(0.355, abs=1e-9)
    assert m["Rn"] == pytest.approx(0.355, abs=1e-9)     # H_km 0.5 x D 0.71


def test_network_metrics_nan_inputs_do_not_become_numbers():
    table = pd.DataFrame({"comid": [1], "full_km": [1.0], "clipped_km": [1.0], "fraction": [1.0]})
    assert math.isnan(SN.network_metrics(table, 10.0, 20.0, NAN)["Rn"])
    assert math.isnan(SN.network_metrics(table, 10.0, NAN, 100.0)["Rf"])
    assert all(math.isnan(v) for v in SN.network_metrics(table, NAN, 20.0, 100.0).values())
    assert all(math.isnan(v) for v in SN.network_metrics(table.iloc[0:0], 10.0, 20.0, 100.0).values())


def test_cf_counts_exactly_half_and_not_below():
    t = lambda f: pd.DataFrame({"comid": [1], "full_km": [1.0], "clipped_km": [f], "fraction": [f]})
    assert SN.network_metrics(t(0.5), 1.0, 1.0, 1.0)["Cf_per_km2"] == 1.0
    assert SN.network_metrics(t(0.4999), 1.0, 1.0, 1.0)["Cf_per_km2"] == 0.0


# ── clipping ──────────────────────────────────────────────────────────────────────────────────────

def test_clip_reaches_uses_lengthkm_for_whole_reaches_and_prorates_partial_ones(tmp_path):
    from aihydro_watershed.merit.basins_store import read_river_reaches
    reaches = read_river_reaches(_write_rivers(tmp_path / "r.db"), POLY.bounds)
    assert sorted(reaches["comid"]) == [1, 2, 3, 4, 5]          # reach 6 is outside the bbox
    t = SN.clip_reaches(reaches, POLY).set_index("comid")
    f4 = _frac(40.0025, 40.0, 40.002, 0.0015)
    f5 = _frac(40.0035, 40.0015, 40.002, 0.0055)
    assert t.loc[1, "clipped_km"] == 0.30 and t.loc[2, "clipped_km"] == 0.40 and t.loc[3, "clipped_km"] == 0.20
    assert t.loc[4, "fraction"] == pytest.approx(f4, abs=1e-9) and 0.19 < f4 < 0.21
    assert t.loc[5, "fraction"] == pytest.approx(f5, abs=1e-9) and 0.74 < f5 < 0.76
    assert t.loc[4, "clipped_km"] == pytest.approx(0.50 * f4, abs=1e-9)
    assert t.loc[5, "clipped_km"] == pytest.approx(0.60 * f5, abs=1e-9)


def test_comid_is_read_whether_it_is_the_feature_id_or_a_field(tmp_path):
    from aihydro_watershed.merit.basins_store import read_river_reaches
    for as_field in (False, True):
        r = read_river_reaches(_write_rivers(tmp_path / f"r{as_field}.db", comid_as_field=as_field), POLY.bounds)
        assert sorted(r["comid"]) == [1, 2, 3, 4, 5] and r["comid"].dtype.kind == "i"
        assert set(r.columns) >= {"comid", "lengthkm", "uparea", "sorder", "nextdownid", "geometry"}
        assert r.set_index("comid").loc[3, "lengthkm"] == 0.20


def test_clip_reaches_empty_inputs():
    assert len(SN.clip_reaches(None, POLY)) == 0
    assert list(SN.clip_reaches(gpd.GeoDataFrame({"comid": [], "lengthkm": []}, geometry=[], crs=4326), POLY).columns) == [
        "comid", "full_km", "clipped_km", "fraction"]


# ── flow path and profile ─────────────────────────────────────────────────────────────────────────

def test_longest_flow_path_cells_and_length():
    fp = SN.longest_flow_path(_d8(), TF, np.ones((3, 7), dtype=bool))
    assert list(zip(fp.rows, fp.cols)) == PATH_RC
    assert fp.outlet_rc == (2, 6) and fp.n_basin_cells == 11
    h = _geod_m((2, 2), (2, 3))
    d1, d2 = _geod_m((1, 1), (2, 2)), _geod_m((0, 0), (1, 1))
    assert d1 > h and d2 > h
    expect = 4 * h + d1 + d2
    assert fp.dist_m[-1] == pytest.approx(expect, abs=1e-6)
    assert fp.length_km == pytest.approx(expect / 1000, abs=1e-9)
    assert fp.dist_m[0] == 0.0 and np.all(np.diff(fp.dist_m) > 0)


def test_mask_cuts_the_path_and_moves_the_outlet():
    inside = np.ones((3, 7), dtype=bool)
    inside[:, 5:] = False                                  # basin ends at column 4: (2, 4) becomes the outlet
    fp = SN.longest_flow_path(_d8(), TF, inside)
    assert fp.outlet_rc == (2, 4)
    assert list(zip(fp.rows, fp.cols)) == [(2, 4), (2, 3), (2, 2), (1, 1), (0, 0)]


def test_profile_slopes_hand_values():
    dist = np.arange(11) * 1000.0
    z = np.array([100, 100, 110, 130, 160, 200, 250, 310, 380, 460, 550], dtype=float)
    cs, s1085, drop = SN.profile_slopes(dist, z)
    # z(1000 m) = 100 ; z(8500 m) = 380 + 0.5 x 80 = 420 ; (420 - 100) / (0.75 x 10000)
    assert cs == pytest.approx(450 / 10000, abs=1e-12)
    assert s1085 == pytest.approx(320 / 7500, abs=1e-12)
    assert drop == 450.0


def test_profile_is_conditioned_so_a_dem_pit_cannot_make_the_channel_run_uphill():
    dist = np.arange(5) * 1000.0
    cs, s1085, _ = SN.profile_slopes(dist, np.array([100.0, 120.0, 90.0, 130.0, 140.0]))
    # conditioned to 100, 120, 120, 130, 140: 10 % = 400 m -> 108 ; 85 % = 3400 m -> 133.999.. ; 40 over 4000 m
    assert cs == pytest.approx(0.01, abs=1e-12)
    assert s1085 == pytest.approx((130 + 0.4 * 10 - (100 + 0.4 * 20)) / 3000, abs=1e-12)
    assert s1085 > 0


def test_profile_needs_two_valid_elevations():
    assert all(math.isnan(v) for v in SN.profile_slopes(np.array([0.0, 1.0]), np.array([NAN, 5.0])))


def test_footprint_min_takes_the_lowest_dem_cell_in_each_flow_cell():
    dem = _dem()
    z = SN.sample_footprint_min(np.asarray(dem.values), dem.rio.transform(), [2, 0], [6, 0], TF)
    assert list(z) == [100.0, 200.0]


# ── end to end on the toy region ──────────────────────────────────────────────────────────────────

def test_compute_stream_network_metrics_hand_values(assets):
    res = _run(assets)
    f4 = _frac(40.0025, 40.0, 40.002, 0.0015)
    f5 = _frac(40.0035, 40.0015, 40.002, 0.0055)
    total = 0.30 + 0.40 + 0.20 + 0.50 * f4 + 0.60 * f5
    m = res.metrics
    assert m["D_km_per_km2"] == pytest.approx(total / 2.0, abs=1e-6)
    assert m["Cf_per_km2"] == pytest.approx(4 / 2.0, abs=1e-6)          # reaches 1, 2, 3, 5
    assert m["C_km2_per_km"] == pytest.approx(2.0 / total, abs=1e-6)
    assert m["Rf"] == pytest.approx(total / 6.0, abs=1e-6)
    assert m["Rn"] == pytest.approx(0.5 * total / 2.0, abs=1e-6)
    h = _geod_m((2, 2), (2, 3))
    d1, d2 = _geod_m((1, 1), (2, 2)), _geod_m((0, 0), (1, 1))
    L = 4 * h + d1 + d2
    assert m["MCh_km"] == pytest.approx(L / 1000, abs=1e-9)
    dist = np.array([0, h, 2 * h, 3 * h, 4 * h, 4 * h + d1, L])
    assert m["Cs_m_per_m"] == pytest.approx(100.0 / L, abs=1e-9)
    z10, z85 = np.interp([0.1 * L, 0.85 * L], dist, PATH_Z)
    assert m["Slope_10_85_m_per_m"] == pytest.approx((z85 - z10) / (0.75 * L), abs=1e-9)
    assert res.flags == []
    meta = res.meta
    assert meta["n_reaches"] == 5 and meta["n_links_counted"] == 4
    assert meta["stream_network_threshold_km2"] == 25.0
    assert meta["delineation_method_used"] == "merit_basins_hybrid"
    for k in ("stream_network_source", "flowpath_source", "clip_rule", "flowpath_elevation_source"):
        assert meta[k]
    assert meta["flowpath_outlet_offset_km"] == pytest.approx(
        GEOD.inv(*_centre(2, 6), 0.007, 40.0025)[2] / 1000, abs=1e-9)


# ── tiers ─────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,flag", [
    ("merit_basins_hybrid", None), ("merit_basins", None),
    ("nldi_comid", "STREAM_NETWORK_TIER_MISMATCH"), ("local_merit_pyflwdir", "STREAM_NETWORK_TIER_MISMATCH"),
    ("dem_raw_fallback", "STREAM_NETWORK_TIER_MISMATCH"), (None, "STREAM_NETWORK_TIER_UNKNOWN"),
])
def test_tier_flags(assets, method, flag):
    res = _run(assets, delineation_method=method)
    assert res.flags == ([flag] if flag else [])
    assert res.meta["delineation_method_used"] == method
    assert math.isfinite(res.metrics["D_km_per_km2"])      # a mismatch is a flag, not a refusal


# ── fallbacks: NaN plus a reason, never an estimate ───────────────────────────────────────────────

def _nan(res, *keys):
    for k in keys:
        assert math.isnan(res.metrics[k]), k


NETWORK_KEYS = ("D_km_per_km2", "Cf_per_km2", "C_km2_per_km", "Rf", "Rn")
PATH_KEYS = ("MCh_km", "Cs_m_per_m", "Slope_10_85_m_per_m")


def test_rivers_not_staged(tmp_path):
    a = SN.MeritAssets("73", None, _write_flowdir(tmp_path / "f.tif"), rivers_reason="rivers_not_staged")
    res = _run(a)
    assert "stream_network_unavailable:rivers_not_staged" in res.flags
    _nan(res, *NETWORK_KEYS)
    assert math.isfinite(res.metrics["MCh_km"]) and math.isfinite(res.metrics["Cs_m_per_m"])
    assert res.meta["n_reaches"] is None


def test_flowdir_not_staged(tmp_path):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db"), None, flowdir_reason="flowdir_not_staged")
    res = _run(a)
    assert "flowpath_unavailable:flowdir_not_staged" in res.flags
    _nan(res, *PATH_KEYS)
    assert math.isfinite(res.metrics["D_km_per_km2"])


def test_region_unresolved_gives_all_nan():
    a = SN.MeritAssets(None, None, None, "region_unresolved:ValueError", "region_unresolved:ValueError")
    res = _run(a)
    assert res.flags == ["stream_network_unavailable:region_unresolved:ValueError",
                         "flowpath_unavailable:region_unresolved:ValueError"]
    _nan(res, *NETWORK_KEYS, *PATH_KEYS)


def test_below_network_threshold_when_no_reach_touches_the_basin(tmp_path):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db", REACHES[-1:]), _write_flowdir(tmp_path / "f.tif"))
    res = _run(a, DA_km2=10.0, threshold_km2=None)             # smaller than the 25 km2 network threshold
    assert "BELOW_NETWORK_THRESHOLD" in res.flags and res.meta["n_reaches"] == 0
    _nan(res, *NETWORK_KEYS)
    assert math.isfinite(res.metrics["MCh_km"])             # the flow path does not need the network


def test_no_dem_leaves_channel_slopes_nan_but_keeps_length(assets):
    res = _run(assets, dem=None)
    assert "flowpath_unavailable:elevation_unavailable" in res.flags
    _nan(res, "Cs_m_per_m", "Slope_10_85_m_per_m")
    assert math.isfinite(res.metrics["MCh_km"]) and math.isfinite(res.metrics["D_km_per_km2"])


def test_dem_that_does_not_cover_the_path(assets):
    res = _run(assets, dem=_dem(dlon=5.0))
    assert "flowpath_unavailable:elevation_unavailable:no_valid_dem_along_path" in res.flags
    _nan(res, "Cs_m_per_m", "Slope_10_85_m_per_m")


def test_polygon_outside_the_flowdir_raster(tmp_path):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db"), _write_flowdir(tmp_path / "f.tif"))
    far = box(10.0, 50.0, 10.01, 50.01)
    res = SN.compute_stream_network_metrics(far, 50.0, 10.0, DA_km2=1.0, Lp_km=4.0, H_m=10.0, assets=a)
    assert "flowpath_unavailable:polygon_outside_flowdir" in res.flags
    _nan(res, *PATH_KEYS)


def test_pyflwdir_missing(assets, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyflwdir", None)
    res = _run(assets)
    assert "flowpath_unavailable:pyflwdir_not_installed" in res.flags
    _nan(res, *PATH_KEYS)
    assert math.isfinite(res.metrics["D_km_per_km2"])


def test_flowdir_with_no_valid_cells(tmp_path):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db"),
                       _write_flowdir(tmp_path / "f.tif", np.full((3, 7), 247, dtype=np.uint8)))
    res = _run(a)
    assert "flowpath_unavailable:no_valid_flow_direction_cells" in res.flags


def test_basin_smaller_than_two_cells(tmp_path):
    d = np.full((3, 7), 247, dtype=np.uint8)
    d[2, 6] = 0
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db"), _write_flowdir(tmp_path / "f.tif", d))
    res = _run(a)
    assert "flowpath_unavailable:path_shorter_than_two_cells" in res.flags
    _nan(res, *PATH_KEYS)


def test_there_is_no_estimate_to_fall_back_to():
    assert not hasattr(G, "_compute_stream_metrics_approximate")
    assert not hasattr(G, "APPROXIMATED_NO_STREAM_NETWORK")
    assert not hasattr(SN, "_compute_stream_metrics_approximate")


# ── asset resolution ──────────────────────────────────────────────────────────────────────────────

class _St:
    def __init__(self, message):
        self.message = message


class _Mgr:
    def __init__(self, *, rivers=None, flowdir=None, pfaf="73", raises=None, integrity=False, stage_gives=False,
                 refuse=None):
        self._r, self._f, self.pfaf, self._raises, self._integrity = rivers, flowdir, pfaf, raises, integrity
        self.stage_gives, self.refuse, self.calls = stage_gives, refuse, []

    def _may_stage(self):
        import os
        return self.stage_gives and not self.refuse and os.environ.get("AIHYDRO_MERIT_AUTO_STAGE") != "never"

    def resolve_pfaf_code(self, lat, lon):
        if self._raises:
            raise self._raises
        return self.pfaf

    def ensure_level2_index(self, download=False):
        self.calls.append("level2")

    def verified_asset(self, kind, pfaf):
        if self._integrity:
            from aihydro_watershed.merit import verified_fetch as vf
            raise vf.AssetIntegrityError("bad sha")
        return self._r

    def flowdir_path(self, pfaf):
        return self._f

    def auto_stage_vectors(self, pfaf):
        self.calls.append("vectors")
        if self._may_stage():
            self._r = "staged-rivers"
        return _St(self.refuse or "")

    def auto_stage_flowdir(self, pfaf):
        self.calls.append("flowdir")
        if self._may_stage():
            self._f = "staged-flowdir"
        return _St(self.refuse or "")


def test_resolve_reports_not_staged_without_downloading_when_stage_is_false():
    m = _Mgr()
    a = SN.resolve_merit_assets(40.0, 0.0, manager=m, stage=False)
    assert (a.rivers_db, a.flowdir) == (None, None)
    assert a.rivers_reason == "rivers_not_staged" and a.flowdir_reason == "flowdir_not_staged"
    assert m.calls == []


def test_resolve_stages_under_policy(monkeypatch):
    monkeypatch.setenv("AIHYDRO_MERIT_AUTO_STAGE", "tiered")
    m = _Mgr(stage_gives=True)
    a = SN.resolve_merit_assets(40.0, 0.0, manager=m, stage=True)
    assert m.calls == ["vectors", "flowdir"]
    assert (a.rivers_db, a.flowdir, a.pfaf) == ("staged-rivers", "staged-flowdir", "73")


def test_resolve_never_stages_when_policy_is_never(monkeypatch):
    monkeypatch.setenv("AIHYDRO_MERIT_AUTO_STAGE", "never")
    m = _Mgr(stage_gives=True)
    a = SN.resolve_merit_assets(40.0, 0.0, manager=m, stage=True)
    assert a.rivers_db is None and a.flowdir is None        # the manager enforces the policy; nothing staged
    assert a.rivers_reason == "rivers_not_staged"


def test_resolve_region_errors_become_reasons(monkeypatch):
    monkeypatch.setenv("AIHYDRO_MERIT_AUTO_STAGE", "never")
    a = SN.resolve_merit_assets(0.0, 0.0, manager=_Mgr(raises=ValueError("outside")))
    assert a.rivers_reason == "region_unresolved:ValueError" == a.flowdir_reason
    a = SN.resolve_merit_assets(0.0, 0.0, manager=_Mgr(raises=FileNotFoundError("no index")))
    assert a.rivers_reason == "region_unresolved:FileNotFoundError"


def test_resolve_integrity_failure_is_not_used():
    a = SN.resolve_merit_assets(40.0, 0.0, manager=_Mgr(integrity=True), stage=False)
    assert a.rivers_db is None and a.rivers_reason == "rivers_integrity_check_failed"


def test_policy_refusal_message_is_carried_in_the_reason(monkeypatch):
    monkeypatch.setenv("AIHYDRO_MERIT_AUTO_STAGE", "tiered")
    msg = "MERIT-Basins vectors for Pfaf 73 are ~2.5 GB (> 2 GB auto-stage limit); stage explicitly with merit_ensure_basins_region"
    a = SN.resolve_merit_assets(40.0, 0.0, manager=_Mgr(stage_gives=True, refuse=msg))
    assert a.rivers_reason.startswith("rivers_not_staged (") and "2 GB auto-stage limit" in a.rivers_reason
    assert a.flowdir_reason.startswith("flowdir_not_staged (")
    res = SN.compute_stream_network_metrics(POLY, 40.0025, 0.007, DA_km2=2.0, Lp_km=6.0, H_m=1.0, assets=a)
    assert any("2 GB auto-stage limit" in f for f in res.flags)


# ── sub-threshold basins, truncation, outlet offset, profile gaps ─────────────────────────────────

def test_basin_below_the_network_threshold_gets_no_sliver_density_even_if_a_river_touches_it(assets):
    res = _run(assets, DA_km2=24.9, threshold_km2=None)          # default 25 km2; reaches do touch the polygon
    assert res.flags == ["BELOW_NETWORK_THRESHOLD"] and res.meta["n_reaches"] == 5
    _nan(res, *NETWORK_KEYS)
    assert math.isfinite(res.metrics["MCh_km"])


def test_basin_at_the_threshold_with_reaches_is_computed(assets):
    res = _run(assets, DA_km2=25.0, threshold_km2=None)
    assert res.flags == [] and math.isfinite(res.metrics["D_km_per_km2"])


def test_large_basin_with_no_reaches_is_unavailable_not_below_threshold(tmp_path):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db", REACHES[-1:]), _write_flowdir(tmp_path / "f.tif"))
    res = _run(a, DA_km2=60.0, threshold_km2=None)
    assert res.flags == ["stream_network_unavailable:no_reaches_in_region"]
    _nan(res, *NETWORK_KEYS)


def test_polygon_partly_outside_the_flowdir_raster_is_refused(tmp_path):
    a = SN.MeritAssets("73", _write_rivers(tmp_path / "r.db"), _write_flowdir(tmp_path / "f.tif"))
    wide = box(0.0, 40.002, 0.009, 40.005)                     # raster ends at lon 0.007
    res = SN.compute_stream_network_metrics(wide, 40.0025, 0.007, DA_km2=2.0, Lp_km=6.0, H_m=1.0, assets=a,
                                            threshold_km2=0.0)
    assert "flowpath_unavailable:polygon_exceeds_flowdir" in res.flags
    assert "stream_network_unavailable:polygon_exceeds_region" in res.flags
    _nan(res, *NETWORK_KEYS, *PATH_KEYS)


def test_size_guard_refuses_a_huge_window_with_a_reason(assets, monkeypatch):
    monkeypatch.setattr(SN, "MAX_FLOWDIR_CELLS", 10)
    res = _run(assets)
    assert any(f.startswith("flowpath_unavailable:polygon_too_large:") and "_cells_over_10" in f for f in res.flags)
    _nan(res, *PATH_KEYS)


def test_far_outlet_request_raises_the_offset_flag_and_keeps_the_value(assets):
    near = _run(assets)
    assert "FLOWPATH_OUTLET_OFFSET" not in near.flags
    far = SN.compute_stream_network_metrics(POLY, 40.0025, 0.0, DA_km2=2.0, Lp_km=6.0, H_m=500.0, dem=_dem(),
                                            assets=assets, delineation_method="merit_basins_hybrid",
                                            threshold_km2=0.0)
    assert "FLOWPATH_OUTLET_OFFSET" in far.flags
    off, thr = far.meta["flowpath_outlet_offset_km"], far.meta["flowpath_outlet_offset_threshold_km"]
    assert off > thr > 0.2 and math.isfinite(far.metrics["MCh_km"])


def _dem_with_gap(n_cells_missing):
    d = _dem()
    for (r, c) in PATH_RC[1:1 + n_cells_missing]:
        d.values[2 * r:2 * r + 2, 2 * c:2 * c + 2] = np.nan
    return d


def test_elevation_gaps_over_five_percent_make_the_slopes_nan(assets):
    res = _run(assets, dem=_dem_with_gap(1))                     # 1 of 7 path cells = 14 % missing
    assert "flowpath_unavailable:elevation_gaps" in res.flags
    _nan(res, "Cs_m_per_m", "Slope_10_85_m_per_m")
    assert math.isfinite(res.metrics["MCh_km"]) and res.meta["flowpath_elevation_coverage"] == pytest.approx(6 / 7)


def test_cs_divides_by_the_full_path_length_when_a_small_gap_is_tolerated():
    dist = np.arange(101) * 100.0
    z = np.arange(101) * 1.0 + 100.0
    z[50] = NAN                                                  # 1 % missing, interior
    cs, s1085, _ = SN.profile_slopes(dist, z)
    assert cs == pytest.approx(100.0 / 10000.0, abs=1e-12)
    assert s1085 == pytest.approx(0.01, abs=1e-12)
    z2 = np.arange(101) * 1.0 + 100.0
    z2[:10] = NAN                                                # valid cells span only 90 % of the path
    assert all(math.isnan(v) for v in SN.profile_slopes(dist, z2))
