"""Synthetic stream-network region for the tests: a 7 x 3 flow-direction grid, a toy DEM and six reaches.

See ``test_stream_network`` for the geometry and the hand-computed expectations.
"""
from __future__ import annotations


import geopandas as gpd
import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from affine import Affine
from pyproj import Geod
from shapely.geometry import LineString, box


GEOD = Geod(ellps="WGS84")
RES = 0.001
ORIGIN_LON, ORIGIN_LAT = 0.0, 40.005
TF = Affine(RES, 0, ORIGIN_LON, 0, -RES, ORIGIN_LAT)
POLY = box(0.0, 40.002, 0.007, 40.005)
NAN = float("nan")

# outlet first
PATH_RC = [(2, 6), (2, 5), (2, 4), (2, 3), (2, 2), (1, 1), (0, 0)]
PATH_Z = [100.0, 110.0, 120.0, 130.0, 140.0, 160.0, 200.0]


def _centre(r, c):
    return ORIGIN_LON + (c + 0.5) * RES, ORIGIN_LAT - (r + 0.5) * RES


def _geod_m(a, b):
    (x0, y0), (x1, y1) = _centre(*a), _centre(*b)
    return GEOD.inv(x0, y0, x1, y1)[2]


def _d8():
    d = np.full((3, 7), 247, dtype=np.uint8)
    d[0, 0], d[1, 1] = 2, 2
    d[0, 3], d[1, 3] = 4, 4
    d[2, :6] = 1
    d[2, 6] = 0
    return d


def _write_flowdir(path, d=None):
    import rasterio
    d = _d8() if d is None else d
    with rasterio.open(path, "w", driver="GTiff", height=d.shape[0], width=d.shape[1], count=1,
                       dtype="uint8", crs="EPSG:4326", transform=TF, nodata=247) as dst:
        dst.write(d, 1)
    return path


def _dem(dlon=0.0):
    """DEM at half the flow-direction cell size: each flow cell holds 4 DEM cells, the lowest is the path value."""
    h, w = 6, 14
    z = np.full((h, w), 900.0)
    for (r, c), v in zip(PATH_RC, PATH_Z):
        z[2 * r:2 * r + 2, 2 * c:2 * c + 2] = v + 50.0
        z[2 * r + 1, 2 * c] = v                       # the valley-bottom cell
    lon = ORIGIN_LON + dlon + (np.arange(w) + 0.5) * RES / 2
    lat = ORIGIN_LAT - (np.arange(h) + 0.5) * RES / 2
    return xr.DataArray(z, dims=("y", "x"), coords={"y": lat, "x": lon}).rio.write_crs("EPSG:4326")


# comid, lengthkm (deliberately != geodesic), vertices
REACHES = [
    (1, 0.30, [(0.0, 40.0025), (0.003, 40.0025)]),        # inside
    (2, 0.40, [(0.003, 40.0025), (0.007, 40.0025)]),      # inside
    (3, 0.20, [(0.0035, 40.0045), (0.0035, 40.0025)]),    # inside
    (4, 0.50, [(0.0015, 40.0025), (0.0015, 40.0000)]),    # 0.0005 of 0.0025 deg inside (~0.2)
    (5, 0.60, [(0.0055, 40.0035), (0.0055, 40.0015)]),    # 0.0015 of 0.0020 deg inside (~0.75)
    (6, 0.70, [(0.003, 39.990), (0.004, 39.990)]),        # outside the polygon's bbox
]


def _write_rivers(path, reaches=REACHES, comid_as_field=False):
    """``rivers##.db`` as published: ``comid`` is the table's integer primary key (a GDAL feature id, not a field)."""
    gdf = gpd.GeoDataFrame(
        {"comid": [r[0] for r in reaches], "lengthkm": [r[1] for r in reaches],
         "uparea": [30.0] * len(reaches), "sorder": [1] * len(reaches), "nextdownid": [0] * len(reaches)},
        geometry=[LineString(r[2]) for r in reaches], crs=4326)
    opts = {} if comid_as_field else {"FID": "comid"}
    gdf.to_file(path, layer="rivers", driver="SQLite", SPATIALITE="YES", engine="pyogrio", **opts)
    return path


def _frac(lat_a, lat_b, lat_cut, lon):
    inside = GEOD.inv(lon, lat_a, lon, lat_cut)[2]
    return inside / GEOD.inv(lon, lat_a, lon, lat_b)[2]
