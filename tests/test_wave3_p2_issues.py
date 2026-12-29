"""Comprehensive tests for Wave 3 P2 issues (#29, #30)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from regionmaskx import (
    BitpackedMask3D,
    Regions,
    defined_regions,
    pack_bitpacked_mask,
    unpack_bitpacked_mask,
)


def test_polygon_topology_auto_repair_issue_30() -> None:
    """#30: Auto-repair duplicates, unclosed rings, spikes, NaNs, figure-8, X-bowties, and keyholes."""
    xr = pytest.importorskip("xarray")
    # 1. Messy box: unclosed, consecutive duplicate, 180-deg fold-back spike, collinear border pts,
    #    NaN vertex, and zero-area degenerate hole.
    messy_poly = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [5.0, 0.0],
            [10.0, 0.0],
            [10.0, 5.0],
            [15.0, 5.0],  # fold-back spike!
            [10.0, 5.0],
            [10.0, 10.0],
            [5.0, 10.0],
            [0.0, 10.0],
            [np.nan, 3.0],
        ],
        dtype=np.float64,
    )
    # X-crossing bowtie: [20, 30] x [0, 10] diagonal cross (exact area = 50.0)
    bowtie_poly = np.array(
        [[20.0, 0.0], [30.0, 10.0], [30.0, 0.0], [20.0, 10.0]],
        dtype=np.float64,
    )
    # Figure-8 pinched at (45, 5): left triangle [40..45] & right triangle [45..50]
    fig8_poly = np.array(
        [
            [40.0, 0.0],
            [45.0, 5.0],
            [40.0, 10.0],
            [40.0, 0.0],
            [45.0, 5.0],
            [50.0, 0.0],
            [50.0, 10.0],
            [45.0, 5.0],
        ],
        dtype=np.float64,
    )
    # ESRI keyhole donut via GeoJSON-style Polygon with exterior [60..70]x[0..10] + cutout [63..67]x[3..7]
    keyhole_geo = {
        "type": "Polygon",
        "coordinates": [
            [
                [60.0, 0.0],
                [70.0, 0.0],
                [70.0, 10.0],
                [60.0, 10.0],
                [60.0, 0.0],
                [63.0, 3.0],
                [63.0, 7.0],
                [67.0, 7.0],
                [67.0, 3.0],
                [63.0, 3.0],
            ]
        ],
    }

    regs = Regions(
        [messy_poly, bowtie_poly, fig8_poly, keyhole_geo],
        numbers=[1, 2, 3, 4],
        names=["Messy", "Bowtie", "Figure8", "Keyhole"],
        abbrevs=["MSY", "BOW", "FG8", "KEY"],
        overlap=False,
    )

    lon = np.array([5.0, 22.0, 25.0, 42.0, 48.0, 61.0, 65.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)
    m = regs.mask(lon, lat)
    # lon=5 inside Messy (1); lon=22 outside X-bowtie edge; lon=42 & 48 inside Figure-8;
    # lon=61 inside keyhole shell (4), lon=65 inside keyhole cutout (-1)
    assert int(m[0, 0]) == 1
    assert int(m[0, 3]) == 3
    assert int(m[0, 4]) == 3
    assert int(m[0, 5]) == 4
    assert int(m[0, 6]) == -1

    # Exact analytical fractional overlap & regional_mean never choke or double-count bowties
    frac_clean = regs.mask_3D_frac(
        np.array([5.0, 25.0, 65.0]),
        np.array([5.0]),
        lon_b=np.array([[0.0, 10.0], [20.0, 30.0], [60.0, 70.0]]),
        lat_b=np.array([0.0, 10.0]),
        area_mode="planar",
        dtype="float64",
        as_numpy=False,
    )
    assert np.isclose(frac_clean.sel(region=1).values[0, 0], 1.0)
    assert np.isclose(frac_clean.sel(region=2).values[0, 1], 0.5)
    assert np.isclose(frac_clean.sel(region=4).values[0, 2], 0.84)

    data = xr.DataArray(
        np.array([[10.0, 20.0, 30.0]], dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": [5.0], "lon": [5.0, 25.0, 65.0]},
    )
    means = regs[[1, 2, 4]].regional_mean(
        data,
        lon_b=np.array([[0.0, 10.0], [20.0, 30.0], [60.0, 70.0]]),
        lat_b=np.array([0.0, 10.0]),
        fractional=True,
    )
    assert np.allclose(means.values, [10.0, 20.0, 30.0])

    # GeoDataFrame with multi-part containing a degenerate sliver + valid box
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import MultiPolygon, Polygon

    sliver = Polygon([(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (0.0, 0.0)])
    valid = Polygon([(80.0, 0.0), (90.0, 0.0), (90.0, 10.0), (80.0, 10.0)])
    gdf = gpd.GeoDataFrame(
        {"num": [7], "name": ["Mixed"], "abbr": ["MIX"], "geometry": [MultiPolygon([sliver, valid])]},
        crs="EPSG:4326",
    )
    regs_gdf = Regions.from_geodataframe(gdf, numbers="num", names="name", abbrevs="abbr")
    assert int(regs_gdf.mask(np.array([85.0]), np.array([5.0]))[0, 0]) == 7


def test_bitpacked_3d_masks_issue_29() -> None:
    """#29: 1-bit bitpacked 3D & 2.5D uint64 masks across all grid types and helpers."""
    xr = pytest.importorskip("xarray")
    # Build 64 overlapping boxes over a rectilinear grid so n_regions=64 exercises 8x compression
    # cleanly as well as exact uint64 bit 63 packing.
    boxes = []
    for i in range(64):
        x0 = float((i % 8) * 10)
        y0 = float((i // 8) * 10 - 30)
        boxes.append(
            np.array(
                [
                    [x0, y0],
                    [x0 + 25.0, y0],
                    [x0 + 25.0, y0 + 25.0],
                    [x0, y0 + 25.0],
                    [x0, y0],
                ],
                dtype=np.float64,
            )
        )
    regs64 = Regions(
        boxes,
        numbers=[100 + i for i in range(64)],
        names=[f"Box{i}" for i in range(64)],
        abbrevs=[f"B{i:02d}" for i in range(64)],
        overlap=True,
    )

    lon = np.linspace(-5.0, 105.0, 44)
    lat = np.linspace(-35.0, 65.0, 40)
    da_rect = xr.DataArray(
        np.zeros((lat.size, lon.size), dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    dense = regs64.mask_3D(da_rect, drop=False)
    bp = regs64.mask_3D(da_rect, drop=False, bitpacked=True)
    assert isinstance(bp, BitpackedMask3D)
    assert bp.packed_shape == (8, lat.size, lon.size)
    assert bp.shape == (64, lat.size, lon.size)
    assert bp.dtype == np.dtype(np.uint8)
    assert bp.nbytes * 8 == dense.values.nbytes
    assert np.isclose(bp.compression_ratio, 8.0)

    # Full unpack parity (both NumPy and xarray)
    unpacked_xr = bp.unpack()
    assert isinstance(unpacked_xr, xr.DataArray)
    assert np.array_equal(unpacked_xr.values, dense.values)
    assert list(unpacked_xr.coords["region"].values) == regs64.numbers

    # Single-region and multi-region unpacking without full expansion
    b0 = bp.sel("B00")
    b63 = bp["B63"]
    assert isinstance(b0, xr.DataArray) and b0.dims == ("lat", "lon")
    assert np.array_equal(b0.values, dense.sel(region=100).values)
    assert np.array_equal(b63.values, dense.sel(region=163).values)
    sub = bp.sel(["B00", 163])
    assert sub.shape == (2, lat.size, lon.size)
    assert np.array_equal(sub.values, dense.sel(region=[100, 163]).values)

    # uint64 2.5D bitmask + roundtrip via unpack_bitpacked_mask
    u64_da = bp.to_uint64()
    assert u64_da.dtype == np.dtype(np.uint64)
    assert u64_da.shape == (lat.size, lon.size)
    assert np.array_equal(unpack_bitpacked_mask(u64_da.values, n_regions=64), dense.values)

    # count(), any(), to_2d(), to_xarray(), and pack_bitpacked_mask()
    cnt = bp.count()
    any_m = bp.any()
    m2d = bp.to_2d(fill_value=-1)
    assert np.array_equal(cnt.values, dense.values.sum(axis=0))
    assert np.array_equal(any_m.values, dense.values.any(axis=0))
    assert np.array_equal((m2d.values >= 0), any_m.values)

    bp_xr = bp.to_xarray()
    assert bp_xr.dtype == np.dtype(np.uint8)
    assert np.array_equal(unpack_bitpacked_mask(bp_xr).values, dense.values)
    repacked = pack_bitpacked_mask(dense)
    assert np.array_equal(repacked.data, bp.data)
    assert np.array_equal(repacked.unpack().values, dense.values)

    # overlap=False + drop=True + min_frac parity
    dense_noov = regs64.mask_3D(da_rect, overlap=False, drop=True)
    bp_noov = regs64.mask_3D(da_rect, overlap=False, drop=True, bitpacked=True)
    assert bp_noov.numbers == list(dense_noov.coords["region"].values)
    assert np.array_equal(bp_noov.unpack().values, dense_noov.values)

    dense_mf = regs64.mask_3D(lon, lat, min_frac=0.5, drop=True)
    bp_mf = regs64.mask_3D(lon, lat, min_frac=0.5, drop=True, bitpacked=True)
    assert np.array_equal(bp_mf.unpack(), dense_mf)

    # Rectilinear with NaN coordinate + Error checks (>64 regions for uint64, sparse+bitpacked)
    lon_nan = lon.copy()
    lon_nan[3] = np.nan
    assert np.array_equal(
        regs64.mask_3D(lon_nan, lat, bitpacked=True).unpack(),
        regs64.mask_3D(lon_nan, lat),
    )

    countries = defined_regions.natural_earth_v5_0_0.countries_110
    bp_countries = countries.mask_3D(
        np.linspace(-180, 180, 72), np.linspace(-90, 90, 36), drop=False, bitpacked=True
    )
    assert len(bp_countries) > 64
    with pytest.raises(ValueError):
        bp_countries.to_uint64()
    with pytest.raises(ValueError):
        countries.mask_3D(lon, lat, sparse=True, bitpacked=True)

    # Curvilinear, Unstructured, and HEALPix parity
    lon2d, lat2d = np.meshgrid(lon, lat)
    assert np.array_equal(
        regs64.mask_3D(lon2d, lat2d, drop=True, bitpacked=True).unpack(),
        regs64.mask_3D(lon2d, lat2d, drop=True),
    )
    assert np.array_equal(
        regs64.mask_3D(lon2d.ravel(), lat2d.ravel(), unstructured=True, drop=True, bitpacked=True).unpack(),
        regs64.mask_3D(lon2d.ravel(), lat2d.ravel(), unstructured=True, drop=True),
    )
    assert np.array_equal(
        regs64.mask_3D(
            xr.DataArray(
                np.zeros(12 * 16),
                dims=("cells",),
                attrs={"grid_mapping": "crs"},
                coords={
                    "crs": ((), np.int32(0), {"grid_mapping_name": "healpix", "nside": 4, "order": "nested"})
                },
            ),
            drop=True,
            bitpacked=True,
        )
        .unpack()
        .values,
        regs64.mask_3D(
            xr.DataArray(
                np.zeros(12 * 16),
                dims=("cells",),
                attrs={"grid_mapping": "crs"},
                coords={
                    "crs": ((), np.int32(0), {"grid_mapping_name": "healpix", "nside": 4, "order": "nested"})
                },
            ),
            drop=True,
        ).values,
    )


def test_wave3_strict_lazy_imports() -> None:
    """Top-level import regionmaskx + bitpacked public names do not eagerly import heavy deps."""
    script = """
import json, sys
import regionmaskx as rmx
from regionmaskx import BitpackedMask3D, pack_bitpacked_mask, unpack_bitpacked_mask
heavy = ["xarray", "shapely", "geopandas", "dask", "pyproj", "matplotlib", "cartopy"]
loaded = [m for m in heavy if m in sys.modules]
print(json.dumps({"loaded": loaded, "has_bp": BitpackedMask3D is not None}))
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip())
    assert info["loaded"] == []
    assert info["has_bp"] is True
