"""
Stream-network geomorphic metrics computed from a real river network.

Network
    MERIT-Basins rivers (``rivers##.db``; Lin et al. 2019), read through
    :func:`aihydro_watershed.merit.basins_store.read_river_reaches`. Each reach is a link between
    confluences with ``comid``, ``lengthkm``, ``uparea`` (km2) and a line geometry.

Flow path
    MERIT Hydro D8 flow direction (``flowdir##.tif``) routed with ``pyflwdir`` inside the basin polygon.
    The main channel is the longest flow path from the outlet cell to the divide (the USGS StreamStats
    ``LFPLENGTH`` convention). Elevations along it come from the DEM the relief step already fetched.

Definitions (all lengths in km, areas in km2; ``A`` is the basin area, ``Lp`` its perimeter):

====================  ======================================================================
``D_km_per_km2``      D  = sum(clipped reach length) / A
``Cf_per_km2``        Cf = (number of links with >= 50 % of their length inside the basin) / A
``C_km2_per_km``      C  = 1 / D                                       (Schumm 1956)
``Rf``                Rf = sum(clipped reach length) / Lp
``Rn``                Rn = H_km * D                                    (Melton 1957)
``MCh_km``            MCh = length of the longest flow path
``Cs_m_per_m``        Cs = (z_head - z_outlet) / MCh, along the longest flow path
``Slope_10_85_...``   (z(0.85 MCh) - z(0.10 MCh)) / (0.75 MCh)         (Benson 1962)
====================  ======================================================================

``HKR`` and ``G_Gray`` are recomputed from Cs and D by ``geomorphic._compute_advanced_indices``.

Clip rule
    ``clipped_km = lengthkm * (geodesic length of the reach inside the basin / geodesic length of the
    reach)``; a reach that lies wholly inside keeps exactly its ``lengthkm``. A link counts toward Cf when
    that fraction is >= 0.5.

Failure modes never fall back to an estimate. A value that cannot be computed is NaN and the reason is
in ``flags``: ``stream_network_unavailable:<reason>``, ``BELOW_NETWORK_THRESHOLD`` or
``flowpath_unavailable:<reason>``.

The MERIT-Basins network starts a reach where the upstream area reaches about 25 km2, so D, Cf, C, Rf and
Rn describe the *resolved* network and are much lower than values from 1:24k/1:100k hydrography.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)

STREAM_NETWORK_SOURCE = (
    "MERIT-Basins rivers (Lin et al. 2019; MERIT_Hydro_v07_Basins_v01 family, delineator data v3 "
    "rivers##.db; CC BY-NC-SA 4.0)"
)
# Minimum ``uparea`` of the reaches in the staged regions 71-75, 77, 78 is 24.96-25.05 km2 (checked
# 2026-12-01 on the regional files), i.e. the channel-initiation area is 25 km2. The statement in Lin et al.
# 2019 was not available offline and is NOT verified here.
STREAM_NETWORK_THRESHOLD_KM2 = 25.0
STREAM_NETWORK_THRESHOLD_VERIFIED = "empirical:min(uparea)=24.96-25.05 km2 over 7 staged regions; Lin et al. 2019 text unverified"
FLOWPATH_SOURCE = "MERIT Hydro D8 flow direction (flowdir##.tif, mghydro.com) routed with pyflwdir; geodesic cell-centre steps"
CLIP_RULE = (
    "reach length = lengthkm x (geodesic length of reach inside basin / geodesic length of reach); "
    "whole reaches keep lengthkm; link counted in Cf when that fraction >= 0.5"
)
OUTLET_RULE = "cell with the largest upstream cell count inside the basin polygon (all_touched mask)"
LINK_MIN_INSIDE_FRACTION = 0.5
#: Flow-direction window larger than this many cells is refused (about 200,000 km2 at 3 arc-seconds): the
#: routing holds several int64 arrays of this size, so the cap bounds memory at a few GB.
MAX_FLOWDIR_CELLS = 25_000_000
#: Fraction of the flow path that must have a valid DEM value for Cs and Slope_10_85 to be reported.
MIN_PROFILE_COVERAGE = 0.95
#: The requested outlet may be this many flow-direction cells from the outlet cell before
#: ``FLOWPATH_OUTLET_OFFSET`` is raised. The cell is the largest-upstream-count cell in the polygon, the
#: gauge sits at most about one cell from it on a correct delineation, so 3 cells (about 0.27 km at
#: 3 arc-seconds) separates a snap difference from a different channel. The value is kept either way.
OUTLET_OFFSET_CELLS = 3
LONGEST_PATH_PROFILE_FRACTIONS = (0.10, 0.85)

# Delineation methods that use the same MERIT-Basins / MERIT Hydro data as this network.
MERIT_NETWORK_TIERS = ("merit_basins_hybrid", "merit_basins", "merit_hybrid")

TIER_MISMATCH_FLAG = "STREAM_NETWORK_TIER_MISMATCH"
TIER_UNKNOWN_FLAG = "STREAM_NETWORK_TIER_UNKNOWN"
BELOW_THRESHOLD_FLAG = "BELOW_NETWORK_THRESHOLD"
OUTLET_OFFSET_FLAG = "FLOWPATH_OUTLET_OFFSET"
NETWORK_UNAVAILABLE_PREFIX = "stream_network_unavailable:"
FLOWPATH_UNAVAILABLE_PREFIX = "flowpath_unavailable:"

#: The ten lsh keys this module (with ``_compute_advanced_indices``) is responsible for.
STREAM_NETWORK_KEYS: Tuple[str, ...] = (
    "D_km_per_km2", "Rn", "C_km2_per_km", "Rf", "Cf_per_km2", "MCh_km",
    "Cs_m_per_m", "Slope_10_85_m_per_m", "HKR", "G_Gray",
)
_METRIC_KEYS: Tuple[str, ...] = (
    "D_km_per_km2", "Cf_per_km2", "C_km2_per_km", "Rf", "Rn", "MCh_km", "Cs_m_per_m", "Slope_10_85_m_per_m",
)
_NAN = float("nan")


# ── result containers ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StreamNetworkResult:
    """Eight metrics (NaN where unavailable), the metadata record and the quality flags."""

    metrics: Dict[str, float] = field(default_factory=lambda: {k: _NAN for k in _METRIC_KEYS})
    meta: Dict[str, Any] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class FlowPath:
    """Longest flow path: cells from the outlet upstream, with the distance of each to the outlet."""

    rows: np.ndarray
    cols: np.ndarray
    dist_m: np.ndarray           # 0 at the outlet, increasing upstream
    n_basin_cells: int
    outlet_rc: Tuple[int, int]

    @property
    def length_km(self) -> float:
        return float(self.dist_m[-1]) / 1000.0


@dataclass(frozen=True)
class MeritAssets:
    pfaf: Optional[str]
    rivers_db: Optional[Path]
    flowdir: Optional[Path]
    rivers_reason: Optional[str] = None
    flowdir_reason: Optional[str] = None


# ── 1. reach clipping and network metrics ─────────────────────────────────────────────────────────

def _geod():
    from pyproj import Geod
    return Geod(ellps="WGS84")


def _geodesic_km(geom, geod) -> float:
    """Geodesic length (km) of the line parts of ``geom``; points and polygons contribute nothing."""
    if geom is None or geom.is_empty:
        return 0.0
    t = geom.geom_type
    if t in ("LineString", "LinearRing"):
        return float(geod.geometry_length(geom)) / 1000.0
    if t in ("MultiLineString", "GeometryCollection"):
        return sum(_geodesic_km(g, geod) for g in geom.geoms)
    return 0.0


class _NetworkError(Exception):
    """A network read that cannot be trusted; the message is the flag reason."""


def _within_raster(path: Path, polygon) -> bool:
    import rasterio

    with rasterio.open(path) as src:
        b = src.bounds
    minx, miny, maxx, maxy = polygon.bounds
    return minx >= b.left and maxx <= b.right and miny >= b.bottom and maxy <= b.top


def clip_reaches(reaches, polygon) -> "Any":
    """Per-reach table ``comid, full_km, clipped_km, fraction`` for the reaches that touch ``polygon``.

    ``reaches`` is a GeoDataFrame in EPSG:4326 with ``comid``, ``lengthkm`` and line geometry. Only reaches
    with a positive clipped length are returned.
    """
    import pandas as pd

    geod = _geod()
    cols = ["comid", "full_km", "clipped_km", "fraction"]
    if reaches is None or len(reaches) == 0:
        return pd.DataFrame(columns=cols)
    hit = reaches.iloc[reaches.sindex.query(polygon, predicate="intersects")]
    rows = []
    for comid, lengthkm, line in zip(hit["comid"], hit["lengthkm"], hit.geometry):
        if line is None or line.is_empty:
            continue
        geo_full = _geodesic_km(line, geod)
        if polygon.contains(line):
            frac = 1.0
        else:
            part = line.intersection(polygon)
            geo_in = _geodesic_km(part, geod)
            frac = geo_in / geo_full if geo_full > 0 else 0.0
        full = float(lengthkm) if lengthkm is not None and np.isfinite(lengthkm) else geo_full
        clipped = full * frac
        if clipped > 0:
            rows.append((int(comid), full, clipped, frac))
    return pd.DataFrame(rows, columns=cols)


def network_metrics(table, DA_km2: float, Lp_km: float, H_m: float) -> Dict[str, float]:
    """D, Cf, C, Rf, Rn from a clipped-reach table (see :func:`clip_reaches`). NaN where an input is bad."""
    total = float(table["clipped_km"].sum()) if len(table) else 0.0
    n_links = int((table["fraction"] >= LINK_MIN_INSIDE_FRACTION).sum()) if len(table) else 0
    out = {k: _NAN for k in ("D_km_per_km2", "Cf_per_km2", "C_km2_per_km", "Rf", "Rn")}
    if not (np.isfinite(DA_km2) and DA_km2 > 0) or total <= 0:
        return out
    D = total / DA_km2
    out["D_km_per_km2"] = D
    out["Cf_per_km2"] = n_links / DA_km2
    out["C_km2_per_km"] = 1.0 / D
    if np.isfinite(Lp_km) and Lp_km > 0:
        out["Rf"] = total / Lp_km
    if H_m is not None and np.isfinite(H_m):
        out["Rn"] = (H_m / 1000.0) * D
    return out


# ── 2. longest flow path ──────────────────────────────────────────────────────────────────────────

def _step_length_tables(transform, shape) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geodesic length (m) of a horizontal, vertical and diagonal step starting in each row.

    On a regular lon/lat grid the geodesic between two cell centres depends only on the two latitudes and
    the longitude difference, so three vectors of ``H`` values cover every D8 step exactly.
    """
    geod = _geod()
    H = shape[0]
    dx, dy = float(transform.a), float(transform.e)
    lat = transform.f + (np.arange(H) + 0.5) * dy
    lon0 = transform.c + 0.5 * dx
    zero = np.zeros(H)
    _, _, h = geod.inv(zero + lon0, lat, zero + lon0 + dx, lat)
    v = np.full(H, np.nan)
    d = np.full(H, np.nan)
    if H > 1:
        _, _, v[:-1] = geod.inv(zero[:-1] + lon0, lat[:-1], zero[:-1] + lon0, lat[1:])
        _, _, d[:-1] = geod.inv(zero[:-1] + lon0, lat[:-1], zero[:-1] + lon0 + dx, lat[1:])
    return np.asarray(h), v, d


def _step_lengths(rows, cols, ds_rows, ds_cols, tables) -> np.ndarray:
    h, v, d = tables
    dr = ds_rows - rows
    dc = ds_cols - cols
    lo = np.minimum(rows, ds_rows)
    out = np.where(dr == 0, h[rows], np.where(dc == 0, v[lo], d[lo]))
    return out


def longest_flow_path(d8: np.ndarray, transform, inside: np.ndarray) -> FlowPath:
    """Longest flow path of the basin on a pyflwdir D8 array (EPSG:4326 grid).

    ``inside`` is the basin mask. Cells outside it are removed, so cells that drain across the boundary
    become pits. The outlet is the cell with the largest upstream cell count (ties: lowest index). The
    path starts at that outlet, ends at the basin cell with the largest flow distance to it, and the
    distances are sums of geodesic steps between cell centres.
    """
    import pyflwdir

    d8 = np.where(inside, d8, 247).astype(np.uint8)
    valid = np.isin(d8, [0, 1, 2, 4, 8, 16, 32, 64, 128])
    if not valid.any():
        raise ValueError("no_valid_flow_direction_cells")
    flw = pyflwdir.from_array(d8, ftype="d8", mask=valid, transform=transform, latlon=True)
    H, W = d8.shape
    area = np.asarray(flw.upstream_area(unit="cell")).ravel()
    outlet = int(np.argmax(area))
    ids = np.asarray(flw.basins(idxs=np.array([outlet]), ids=np.array([1], dtype=np.uint32))).ravel()
    cells = np.flatnonzero(ids == 1)
    ds = np.asarray(flw.idxs_ds).ravel()
    rank = np.asarray(flw.rank).ravel()

    rows, cols = np.divmod(cells, W)
    ds_cells = ds[cells]
    ds_rows, ds_cols = np.divmod(np.where(ds_cells >= 0, ds_cells, 0), W)
    steps = np.zeros(len(cells))
    movers = ds_cells != cells
    tables = _step_length_tables(transform, d8.shape)
    steps[movers] = _step_lengths(rows[movers], cols[movers], ds_rows[movers], ds_cols[movers], tables)

    dist = np.full(H * W, np.nan)
    dist[outlet] = 0.0
    order = np.argsort(rank[cells], kind="stable")
    cells_o, steps_o, ranks_o = cells[order], steps[order], rank[cells][order]
    bounds = np.flatnonzero(np.diff(ranks_o)) + 1
    for grp_c, grp_s, r in zip(np.split(cells_o, bounds), np.split(steps_o, bounds), np.split(ranks_o, bounds)):
        if r[0] == 0:
            continue
        dist[grp_c] = dist[ds[grp_c]] + grp_s
    far = cells[int(np.nanargmax(dist[cells]))]
    path = [int(far)]
    while path[-1] != outlet:
        path.append(int(ds[path[-1]]))
    path = np.asarray(path[::-1])
    prow, pcol = np.divmod(path, W)
    return FlowPath(
        rows=prow, cols=pcol, dist_m=dist[path], n_basin_cells=int(len(cells)),
        outlet_rc=(int(outlet // W), int(outlet % W)),
    )


def sample_footprint_min(values: np.ndarray, transform, rows, cols, grid_transform) -> np.ndarray:
    """Lowest valid DEM value inside each flow-direction cell (the valley bottom of a ~90 m cell).

    ``rows``/``cols`` index the flow-direction grid (``grid_transform``); the DEM has its own transform.
    NaN where the footprint holds no valid value or lies outside the DEM.
    """
    inv = ~transform
    nr, nc = values.shape
    out = np.full(len(rows), np.nan)
    for k, (r, c) in enumerate(zip(rows, cols)):
        x0, y0 = grid_transform * (c, r)
        x1, y1 = grid_transform * (c + 1, r + 1)
        (ca, ra), (cb, rb) = inv * (x0, y0), inv * (x1, y1)
        c_lo, c_hi = int(math.floor(min(ca, cb) + 1e-9)), int(math.ceil(max(ca, cb) - 1e-9))
        r_lo, r_hi = int(math.floor(min(ra, rb) + 1e-9)), int(math.ceil(max(ra, rb) - 1e-9))
        c_hi, r_hi = max(c_hi, c_lo + 1), max(r_hi, r_lo + 1)
        if c_hi <= 0 or r_hi <= 0 or c_lo >= nc or r_lo >= nr:
            continue                                   # footprint wholly outside the DEM
        c_lo, r_lo, c_hi, r_hi = max(c_lo, 0), max(r_lo, 0), min(c_hi, nc), min(r_hi, nr)
        patch = values[r_lo:r_hi, c_lo:c_hi]
        if np.isfinite(patch).any():
            out[k] = float(np.nanmin(patch))
    return out


def profile_slopes(dist_m: np.ndarray, z: np.ndarray) -> Tuple[float, float, float]:
    """``(Cs, Slope_10_85, z_head - z_outlet)`` from an elevation profile along the longest flow path.

    ``dist_m`` is the distance from the outlet (increasing), ``z`` the elevation there. The profile is first
    made non-decreasing upstream (running maximum from the outlet), so DEM pits cannot produce an uphill
    channel. Cs is the overall drop over the path length; Slope_10_85 is Benson's (1962) slope between the
    points 10 % and 85 % of the path length from the outlet, by linear interpolation.
    """
    ok = np.isfinite(z)
    L = float(dist_m[-1])
    if ok.sum() < 2 or L <= 0:
        return _NAN, _NAN, _NAN
    d, e = dist_m[ok], np.maximum.accumulate(z[ok])
    if d[-1] - d[0] < MIN_PROFILE_COVERAGE * L:      # the valid cells must span the path, not a sub-reach
        return _NAN, _NAN, _NAN
    z_lo, z_hi = LONGEST_PATH_PROFILE_FRACTIONS
    cs = (e[-1] - e[0]) / L                          # over the full path length MCh
    z10, z85 = np.interp([z_lo * L, z_hi * L], d, e)
    return float(cs), float((z85 - z10) / ((z_hi - z_lo) * L)), float(e[-1] - e[0])


# ── 3. orchestration ──────────────────────────────────────────────────────────────────────────────

def _clip_msg(msg: Any, n: int = 300) -> str:
    msg = " ".join(str(msg or "").split())
    return msg if len(msg) <= n else msg[: n - 3] + "..."


def resolve_merit_assets(lat: float, lon: float, *, manager=None, stage: bool = True) -> MeritAssets:
    """Locate the verified ``rivers##.db`` and ``flowdir##.tif`` for the region of ``(lat, lon)``.

    With ``stage=True`` missing files are staged under the owner's MERIT auto-stage policy (the same one
    the ``merit_basins_hybrid`` delineation tier uses: ``AIHYDRO_MERIT_AUTO_STAGE=never|tiered|always``).
    ``stage=False`` never downloads. A refusal by the policy (``never``, or a set larger than the
    auto-stage limit, "confirm large download") is carried in the reason text, not only ``*_not_staged``.
    One call may stage the vector set (``basins``, ``rivers``, ``megabasins``) and the flow direction of the
    region: up to about 4 GB on the first call in a region.
    """
    from aihydro_watershed.merit import merit_manager as mm
    from aihydro_watershed.merit import verified_fetch as vf

    try:
        mgr = manager or mm.MeritDataManager()
        allow = stage and mm._merit_auto_stage_policy()[0] != "never"
        try:
            pfaf = mgr.resolve_pfaf_code(lat, lon)
        except FileNotFoundError:
            if not allow:
                raise
            mgr.ensure_level2_index(download=True)
            pfaf = mgr.resolve_pfaf_code(lat, lon)
    except Exception as exc:  # noqa: BLE001 - every cause becomes a reason, never a guess
        reason = f"region_unresolved:{type(exc).__name__}"
        return MeritAssets(None, None, None, reason, reason)

    rivers_db, rivers_reason = None, None
    try:
        rivers_db = mgr.verified_asset("rivers", pfaf)
        st_msg = ""
        if rivers_db is None and stage:
            # The manager applies the policy itself (never / tiered size limit) and says why it did not stage.
            st = mgr.auto_stage_vectors(pfaf)
            st_msg = _clip_msg(getattr(st, "message", ""))
            rivers_db = mgr.verified_asset("rivers", pfaf)
        if rivers_db is None:
            rivers_reason = "rivers_not_staged" + (f" ({st_msg})" if st_msg else "")
    except vf.AssetIntegrityError:
        rivers_reason = "rivers_integrity_check_failed"
    except Exception as exc:  # noqa: BLE001
        rivers_reason = f"rivers_unreadable:{type(exc).__name__}"

    flowdir, flowdir_reason = None, None
    try:
        flowdir = mgr.flowdir_path(pfaf)
        fl_msg = ""
        if flowdir is None and stage:
            st = mgr.auto_stage_flowdir(pfaf)
            fl_msg = _clip_msg(getattr(st, "message", ""))
            flowdir = mgr.flowdir_path(pfaf)
        if flowdir is None:
            flowdir_reason = "flowdir_not_staged" + (f" ({fl_msg})" if fl_msg else "")
    except Exception as exc:  # noqa: BLE001
        flowdir_reason = f"flowdir_unreadable:{type(exc).__name__}"
    return MeritAssets(pfaf, rivers_db, flowdir, rivers_reason, flowdir_reason)


def _read_flowdir_window(flowdir: Path, polygon, margin_cells: int = 2):
    """``(array, transform)`` of the flow-direction raster over the polygon bounds plus a margin."""
    import rasterio
    from rasterio.windows import Window, from_bounds

    with rasterio.open(flowdir) as src:
        if src.crs is not None and src.crs.to_epsg() not in (4326, None):
            raise ValueError("flowdir_not_geographic")
        res = abs(float(src.transform.a))
        minx, miny, maxx, maxy = polygon.bounds
        b = src.bounds
        if maxx < b.left or minx > b.right or maxy < b.bottom or miny > b.top:
            raise ValueError("polygon_outside_flowdir")
        if minx < b.left or maxx > b.right or miny < b.bottom or maxy > b.top:
            raise ValueError("polygon_exceeds_flowdir")      # the raster would cut the basin and its flow path
        m = margin_cells * res
        win = from_bounds(minx - m, miny - m, maxx + m, maxy + m, transform=src.transform)
        win = win.round_offsets(op="floor").round_lengths(op="ceil")
        full = Window(0, 0, src.width, src.height)
        try:
            win = win.intersection(full)
        except Exception as exc:  # no overlap
            raise ValueError("polygon_outside_flowdir") from exc
        if win.width < 1 or win.height < 1:
            raise ValueError("polygon_outside_flowdir")
        n_cells = int(win.width) * int(win.height)
        if n_cells > MAX_FLOWDIR_CELLS:
            raise ValueError(f"polygon_too_large:{n_cells}_cells_over_{MAX_FLOWDIR_CELLS}")
        arr = src.read(1, window=win)
        return arr, src.window_transform(win)


def _dem_arrays(dem) -> Tuple[np.ndarray, Any]:
    """``(values float64 with NaN nodata, affine transform)`` of a rioxarray DEM in EPSG:4326."""
    da = dem
    crs = da.rio.crs
    if crs is None or crs.to_epsg() != 4326:
        from aihydro_watershed.characterize._dem import reproject_elevation
        da = reproject_elevation(da, "EPSG:4326")
    da = da.squeeze()
    vals = np.asarray(da.values, dtype="float64")
    nodata = da.rio.nodata
    if nodata is not None and np.isfinite(nodata):
        vals = np.where(vals == nodata, np.nan, vals)
    return vals, da.rio.transform()


def compute_stream_network_metrics(
    geom,
    outlet_lat: float,
    outlet_lon: float,
    *,
    DA_km2: float,
    Lp_km: float,
    H_m: float,
    dem=None,
    dem_source: Optional[str] = None,
    delineation_method: Optional[str] = None,
    assets: Optional[MeritAssets] = None,
    manager=None,
    stage: bool = True,
    threshold_km2: Optional[float] = None,
) -> StreamNetworkResult:
    """The eight stream-network metrics for a basin polygon (EPSG:4326), with metadata and flags.

    ``dem`` is a rioxarray elevation raster used only for the elevation profile (Cs, Slope_10_85); without
    it those two are NaN with ``flowpath_unavailable:elevation_unavailable``. ``assets`` bypasses file
    resolution (tests, or a caller that already staged the region). A basin smaller than ``threshold_km2``
    (default :data:`STREAM_NETWORK_THRESHOLD_KM2`) has no network metrics: a larger river that merely grazes
    it must not produce a sliver density.
    """
    thr = STREAM_NETWORK_THRESHOLD_KM2 if threshold_km2 is None else float(threshold_km2)
    res = StreamNetworkResult()
    meta = res.meta
    meta.update(
        stream_network_source=STREAM_NETWORK_SOURCE,
        stream_network_threshold_km2=STREAM_NETWORK_THRESHOLD_KM2,
        stream_network_threshold_basis=STREAM_NETWORK_THRESHOLD_VERIFIED,
        flowpath_source=FLOWPATH_SOURCE,
        flowpath_elevation_source=dem_source,
        clip_rule=CLIP_RULE,
        n_reaches=None,
        n_links_counted=None,
        delineation_method_used=delineation_method,
        pfaf_region=None,
    )
    if delineation_method is None:
        res.flags.append(TIER_UNKNOWN_FLAG)
    elif delineation_method not in MERIT_NETWORK_TIERS:
        res.flags.append(TIER_MISMATCH_FLAG)

    try:
        if geom is not None and not geom.is_valid:
            from shapely.validation import make_valid
            geom = make_valid(geom)
        a = assets or resolve_merit_assets(outlet_lat, outlet_lon, manager=manager, stage=stage)
    except Exception as exc:  # noqa: BLE001
        reason = f"{type(exc).__name__}"
        res.flags += [NETWORK_UNAVAILABLE_PREFIX + reason, FLOWPATH_UNAVAILABLE_PREFIX + reason]
        return res
    meta["pfaf_region"] = a.pfaf

    # -- network metrics (D, Cf, C, Rf, Rn)
    if a.rivers_db is None:
        res.flags.append(NETWORK_UNAVAILABLE_PREFIX + (a.rivers_reason or "rivers_not_staged"))
    else:
        try:
            from aihydro_watershed.merit.basins_store import read_river_reaches
            if a.flowdir is not None and not _within_raster(a.flowdir, geom):
                # the flow-direction raster spans the region, so it bounds the region's reaches too
                raise _NetworkError("polygon_exceeds_region")
            reaches = read_river_reaches(a.rivers_db, geom.bounds)
            table = clip_reaches(reaches, geom)
            meta["n_reaches"] = int(len(table))
            meta["n_links_counted"] = int((table["fraction"] >= LINK_MIN_INSIDE_FRACTION).sum()) if len(table) else 0
            if np.isfinite(DA_km2) and DA_km2 < thr:
                res.flags.append(BELOW_THRESHOLD_FLAG)
            elif len(table) == 0:
                res.flags.append(NETWORK_UNAVAILABLE_PREFIX + "no_reaches_in_region")
            else:
                res.metrics.update(network_metrics(table, DA_km2, Lp_km, H_m))
        except _NetworkError as exc:
            res.flags.append(NETWORK_UNAVAILABLE_PREFIX + str(exc))
        except Exception as exc:  # noqa: BLE001
            log.warning("stream network read failed: %s", exc)
            res.flags.append(NETWORK_UNAVAILABLE_PREFIX + f"read_failed:{type(exc).__name__}")

    # -- main channel (MCh, Cs, Slope_10_85)
    if a.flowdir is None:
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + (a.flowdir_reason or "flowdir_not_staged"))
        return res
    try:
        import pyflwdir  # noqa: F401
    except ImportError:
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + "pyflwdir_not_installed")
        return res
    try:
        import rasterio.features
        from aihydro_watershed.delineation.merit_flowdir_pipeline import merit_dir_to_pyflwdir

        arr, tf = _read_flowdir_window(a.flowdir, geom)
        inside = rasterio.features.rasterize(
            [(geom, 1)], out_shape=arr.shape, transform=tf, all_touched=True, dtype="uint8"
        ).astype(bool)
        fp = longest_flow_path(merit_dir_to_pyflwdir(arr), tf, inside)
    except Exception as exc:  # noqa: BLE001
        msg = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + msg)
        return res
    if len(fp.dist_m) < 2:
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + "path_shorter_than_two_cells")
        return res
    res.metrics["MCh_km"] = fp.length_km
    meta["flowpath_n_cells"] = int(len(fp.dist_m))
    meta["flowpath_basin_cells"] = fp.n_basin_cells
    meta["flowpath_outlet_rule"] = OUTLET_RULE
    ox, oy = tf * (fp.outlet_rc[1] + 0.5, fp.outlet_rc[0] + 0.5)
    _, _, off = _geod().inv(ox, oy, outlet_lon, outlet_lat)
    meta["flowpath_outlet_offset_km"] = float(off) / 1000.0
    h, v, _d = _step_length_tables(tf, arr.shape)
    cell_km = float(max(h[fp.outlet_rc[0]], np.nan_to_num(v[fp.outlet_rc[0]]))) / 1000.0
    meta["flowpath_outlet_offset_threshold_km"] = OUTLET_OFFSET_CELLS * cell_km
    if meta["flowpath_outlet_offset_km"] > OUTLET_OFFSET_CELLS * cell_km:
        res.flags.append(OUTLET_OFFSET_FLAG)

    if dem is None:
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + "elevation_unavailable")
        return res
    try:
        vals, dtf = _dem_arrays(dem)
        z = sample_footprint_min(vals, dtf, fp.rows, fp.cols, tf)
        coverage = float(np.isfinite(z).mean())
        meta["flowpath_elevation_coverage"] = coverage
        if 0 < coverage < MIN_PROFILE_COVERAGE:
            res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + "elevation_gaps")
            return res
        cs, s1085, _ = profile_slopes(fp.dist_m, z)
    except Exception as exc:  # noqa: BLE001
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + f"elevation_unavailable:{type(exc).__name__}")
        return res
    if not (np.isfinite(cs) and np.isfinite(s1085)):
        res.flags.append(FLOWPATH_UNAVAILABLE_PREFIX + (
            "elevation_unavailable:no_valid_dem_along_path" if coverage == 0 else "elevation_gaps"))
        return res
    res.metrics["Cs_m_per_m"] = cs
    res.metrics["Slope_10_85_m_per_m"] = s1085
    return res
