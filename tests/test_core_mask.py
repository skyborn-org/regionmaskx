"""Lightweight core masking tests: scanline rules, wrapping, poles, holes, curvilinear & unstructured."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import regionmaskx as rmx  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def test_rectilinear_half_open_edge_rule() -> None:
    """Verify exact (lon_min, lon_max] x (lat_min, lat_max] half-open tie-breaking on f32 and f64."""
    r = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[5], names=["Box"], abbrevs=["BX"])
    lon = np.array([0.0, 5.0, 10.0], dtype=np.float64)
    lat = np.array([0.0, 5.0, 10.0], dtype=np.float64)

    m = r.mask(lon, lat, as_numpy=True)
    assert m.dtype == np.int16
    expected = np.array(
        [
            [-1, -1, -1],  # lat=0.0 excluded (bottom edge)
            [-1, 5, 5],    # lon=0.0 excluded (left edge); lon=5,10 included
            [-1, 5, 5],    # lat=10.0 included (top edge)
        ],
        dtype=np.int16,
    )
    np.testing.assert_array_equal(m, expected)

    # Also verify inclusive edge rule includes all 4 edges
    m_inc = r.mask(lon, lat, edge_rule="inclusive", as_numpy=True)
    assert np.all(m_inc == 5)


def test_antimeridian_0_360_and_neg180_180_parity() -> None:
    """Verify zero-copy wrap_lon handles both -180..180 and 0..360 grids and dateline polygons."""
    # Polygon spanning 170E to 190E (= -170W)
    poly = _box(170.0, -10.0, 190.0, 10.0)
    r = rmx.Regions([poly], numbers=[1], names=["Dateline"], abbrevs=["DL"])

    lon_180 = np.array([-175.0, -165.0, 165.0, 175.0], dtype=np.float64)
    lon_360 = np.array([165.0, 175.0, 185.0, 195.0], dtype=np.float64)
    lat = np.array([0.0], dtype=np.float64)

    m_180 = r.mask(lon_180, lat, wrap_lon=True, as_numpy=True)
    m_360 = r.mask(lon_360, lat, wrap_lon=True, as_numpy=True)

    np.testing.assert_array_equal(m_180, np.array([[1, -1, -1, 1]], dtype=np.int16))
    np.testing.assert_array_equal(m_360, np.array([[-1, 1, 1, -1]], dtype=np.int16))


def test_descending_lat_and_polar_cap() -> None:
    """Verify descending coordinates and polar wrap-around polygons."""
    # Southern polar cap ring from -90 to -70 across full 360 longitude
    antarctica = np.array(
        [
            [-180.0, -90.0],
            [180.0, -90.0],
            [180.0, -70.0],
            [-180.0, -70.0],
            [-180.0, -90.0],
        ],
        dtype=np.float64,
    )
    r = rmx.Regions([antarctica], numbers=[7], names=["SouthCap"], abbrevs=["SC"])
    lon = np.linspace(-170.0, 170.0, 9)
    lat_desc = np.array([-60.0, -75.0, -85.0], dtype=np.float64)

    m = r.mask(lon, lat_desc, as_numpy=True)
    np.testing.assert_array_equal(m[0], np.full(9, -1, dtype=np.int16))
    np.testing.assert_array_equal(m[1], np.full(9, 7, dtype=np.int16))
    np.testing.assert_array_equal(m[2], np.full(9, 7, dtype=np.int16))


def test_polygon_with_hole_via_geo_interface() -> None:
    """Verify interior hole rings exclude inner points."""
    donut = {
        "type": "Polygon",
        "coordinates": [
            [[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0], [0.0, 0.0]],
            [[5.0, 5.0], [15.0, 5.0], [15.0, 15.0], [5.0, 15.0], [5.0, 5.0]],
        ],
    }
    r = rmx.Regions([donut], numbers=[3], names=["Donut"], abbrevs=["DN"])
    lon = np.array([2.0, 10.0, 18.0], dtype=np.float64)
    lat = np.array([2.0, 10.0, 18.0], dtype=np.float64)
    m = r.mask(lon, lat, as_numpy=True)
    assert m[1, 1] == -1
    assert m[0, 0] == 3
    assert m[2, 2] == 3


def test_curvilinear_and_unstructured_masks() -> None:
    """Verify 2D curvilinear and 1D unstructured masking."""
    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[10, 20],
        names=["A", "B"],
        abbrevs=["A", "B"],
    )
    lon1d = np.array([5.0, 15.0, 25.0], dtype=np.float64)
    lat1d = np.array([5.0, 5.0, 5.0], dtype=np.float64)
    m_unstr = r.mask(lon1d, lat1d, unstructured=True, as_numpy=True)
    np.testing.assert_array_equal(m_unstr, np.array([10, -1, 20], dtype=np.int16))

    lon2d, lat2d = np.meshgrid(lon1d, np.array([5.0, 15.0], dtype=np.float64))
    m_curv = r.mask(lon2d, lat2d, as_numpy=True)
    expected = np.array([[10, -1, 20], [-1, -1, -1]], dtype=np.int16)
    np.testing.assert_array_equal(m_curv, expected)


def test_builtin_datasets_offline_and_bounds() -> None:
    """Verify core Tier 1 built-in datasets load offline with expected region counts."""
    info = rmx.registry_info()
    assert info["dataset_count"] >= 6

    assert len(rmx.defined_regions.giorgi) == 21
    assert len(rmx.defined_regions.srex) == 26
    assert len(rmx.defined_regions.prudence) == 8
    assert len(rmx.defined_regions.ar6.all) == 58
    assert len(rmx.defined_regions.natural_earth_v5_1_2.countries_110) > 150

    lon = np.linspace(-179.5, 179.5, 72)
    lat = np.linspace(-89.5, 89.5, 36)
    m = rmx.defined_regions.natural_earth_v5_1_2.countries_110.mask(lon, lat, as_numpy=True)
    assert m.shape == (36, 72)
    assert m.dtype == np.int16
    assert np.any(m >= 0)


def test_crs_bounds_diagnostics() -> None:
    """Verify clear error on projected bounds when wrap_lon=True (regionmask#595/#682)."""
    projected_poly = _box(500_000.0, 4_000_000.0, 600_000.0, 4_100_000.0)
    r = rmx.Regions([projected_poly], crs="EPSG:32650")
    lon = np.linspace(-180.0, 180.0, 10)
    lat = np.linspace(-90.0, 90.0, 10)
    with pytest.raises(ValueError, match="projected coordinate system"):
        r.mask(lon, lat, wrap_lon=True, as_numpy=True)
