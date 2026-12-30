"""Regression tests for full-360° non-polar zonal band longitude unwrapping."""

from __future__ import annotations

import math

import numpy as np
import pytest

import regionmaskx as rmx

EARTH_RADIUS_KM = 6_371.008_8


def _zonal_band_variants() -> list[tuple[str, dict[str, object]]]:
    return [
        (
            "box_180_ccw",
            {
                "type": "Polygon",
                "coordinates": [
                    [[-180.0, -20.0], [180.0, -20.0], [180.0, 20.0], [-180.0, 20.0], [-180.0, -20.0]]
                ],
            },
        ),
        (
            "box_180_cw",
            {
                "type": "Polygon",
                "coordinates": [
                    [[180.0, -20.0], [180.0, 20.0], [-180.0, 20.0], [-180.0, -20.0], [180.0, -20.0]]
                ],
            },
        ),
        (
            "box_360_ccw",
            {
                "type": "Polygon",
                "coordinates": [[[0.0, -20.0], [360.0, -20.0], [360.0, 20.0], [0.0, 20.0], [0.0, -20.0]]],
            },
        ),
        (
            "box_360_cw",
            {
                "type": "Polygon",
                "coordinates": [[[360.0, -20.0], [360.0, 20.0], [0.0, 20.0], [0.0, -20.0], [360.0, -20.0]]],
            },
        ),
        (
            "mixed_5pt_ccw",
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [-180.0, -20.0],
                        [180.0, -20.0],
                        [180.0, 20.0],
                        [0.0, 20.0],
                        [-180.0, 20.0],
                        [-180.0, -20.0],
                    ]
                ],
            },
        ),
        (
            "mixed_5pt_cw",
            {
                "type": "Polygon",
                "coordinates": [
                    [
                        [-180.0, -20.0],
                        [-180.0, 20.0],
                        [0.0, 20.0],
                        [180.0, 20.0],
                        [180.0, -20.0],
                        [-180.0, -20.0],
                    ]
                ],
            },
        ),
    ]


def _six_vertex_control() -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [-180.0, -20.0],
                [0.0, -20.0],
                [180.0, -20.0],
                [180.0, 20.0],
                [0.0, 20.0],
                [-180.0, 20.0],
                [-180.0, -20.0],
            ]
        ],
    }


def test_full_circle_nonpolar_zonal_bands_match_six_vertex_control() -> None:
    ctrl = rmx.Regions([_six_vertex_control()], numbers=[0])

    lon_180 = np.array([-180.0, -90.0, 0.0, 15.0, 90.0, 180.0], dtype=np.float64)
    lon_360 = np.array([0.0, 90.0, 180.0, 195.0, 270.0, 360.0], dtype=np.float64)
    lat = np.array([-25.0, -20.0, 0.0, 20.0, 25.0], dtype=np.float64)

    ctrl_m180 = ctrl.mask(lon_180, lat, as_numpy=True)
    ctrl_m360 = ctrl.mask(lon_360, lat, as_numpy=True)
    ctrl_3d = ctrl.mask_3D(lon_180, lat, as_numpy=True)

    lon_f = np.arange(-175.0, 180.0, 10.0, dtype=np.float64)
    lat_f = np.arange(-30.0, 35.0, 5.0, dtype=np.float64)
    ctrl_approx = ctrl.mask_3D_frac_approx(lon_f, lat_f, dtype=np.float64, as_numpy=True)
    ctrl_planar = ctrl.mask_3D_frac(lon_f, lat_f, area_mode="planar", dtype=np.float64, as_numpy=True)
    ctrl_sph = ctrl.mask_3D_frac(lon_f, lat_f, area_mode="spherical", dtype=np.float64, as_numpy=True)

    for label, geom in _zonal_band_variants():
        reg = rmx.Regions([geom], numbers=[0])
        m180 = reg.mask(lon_180, lat, as_numpy=True)
        m360 = reg.mask(lon_360, lat, as_numpy=True)
        m3d = reg.mask_3D(lon_180, lat, as_numpy=True)

        np.testing.assert_array_equal(m180, ctrl_m180, err_msg=f"{label} mask lon_180")
        np.testing.assert_array_equal(m360, ctrl_m360, err_msg=f"{label} mask lon_360")
        np.testing.assert_array_equal(m3d, ctrl_3d, err_msg=f"{label} mask_3D")
        assert m3d.shape == (1, lat.size, lon_180.size)

        # Boundary checks: lat=-20 excluded, lat=0 and lat=20 included across all longitudes.
        np.testing.assert_array_equal(m180[0], [-1] * lon_180.size)
        np.testing.assert_array_equal(m180[1], [-1] * lon_180.size)
        np.testing.assert_array_equal(m180[2], [0] * lon_180.size)
        np.testing.assert_array_equal(m180[3], [0] * lon_180.size)
        np.testing.assert_array_equal(m180[4], [-1] * lon_180.size)

        fa = reg.mask_3D_frac_approx(lon_f, lat_f, dtype=np.float64, as_numpy=True)
        fp = reg.mask_3D_frac(lon_f, lat_f, area_mode="planar", dtype=np.float64, as_numpy=True)
        fs = reg.mask_3D_frac(lon_f, lat_f, area_mode="spherical", dtype=np.float64, as_numpy=True)
        np.testing.assert_allclose(fa, ctrl_approx, rtol=1e-11, atol=1e-12, err_msg=f"{label} approx")
        np.testing.assert_allclose(fp, ctrl_planar, rtol=1e-11, atol=1e-12, err_msg=f"{label} planar")
        np.testing.assert_allclose(fs, ctrl_sph, rtol=1e-11, atol=1e-12, err_msg=f"{label} spherical")


def test_shapely_box_zonal_bands_and_spherical_nearest_distance() -> None:
    shapely_geom = pytest.importorskip("shapely.geometry")

    band_180 = shapely_geom.box(-180.0, -20.0, 180.0, 20.0)
    band_360 = shapely_geom.box(0.0, -20.0, 360.0, 20.0)
    band_6pt = shapely_geom.Polygon(
        [(-180.0, -20.0), (0.0, -20.0), (180.0, -20.0), (180.0, 20.0), (0.0, 20.0), (-180.0, 20.0)]
    )

    lon = np.array([-90.0, 0.0, 15.0, 90.0], dtype=np.float64)
    lat = np.array([0.0], dtype=np.float64)
    expected_5deg_km = math.radians(5.0) * EARTH_RADIUS_KM

    r6 = rmx.Regions([band_6pt], numbers=[0])
    for band in (band_180, band_360):
        reg = rmx.Regions([band], numbers=[0])
        np.testing.assert_array_equal(
            reg.mask(lon, lat, as_numpy=True),
            r6.mask(lon, lat, as_numpy=True),
        )
        m3d = reg.mask_3D(lon, lat, as_numpy=True)
        assert m3d.shape == (1, 1, 4)
        assert bool(np.all(m3d))

        near, dist_km = reg.nearest_region(
            np.array([0.0, 90.0, -90.0, 180.0], dtype=np.float64),
            np.array([25.0, -25.0, 25.0, -25.0], dtype=np.float64),
            return_distance=True,
        )
        np.testing.assert_array_equal(near, [0, 0, 0, 0])
        np.testing.assert_allclose(dist_km, expected_5deg_km, atol=0.25)


def test_full_circle_zonal_band_upstream_regionmask_parity() -> None:
    shapely_geom = pytest.importorskip("shapely.geometry")
    upstream_rm = pytest.importorskip("regionmask")

    lon_grids = (
        np.array([-180.0, -90.0, 0.0, 15.0, 90.0], dtype=np.float64),
        np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64),
    )
    lat = np.array([-25.0, -20.0, 0.0, 20.0, 25.0], dtype=np.float64)

    for band in (
        shapely_geom.box(-180.0, -20.0, 180.0, 20.0),
        shapely_geom.box(0.0, -20.0, 360.0, 20.0),
    ):
        for lon in lon_grids:
            rmx_m = rmx.Regions([band], numbers=[0]).mask(lon, lat, as_numpy=True)
            up_m = upstream_rm.Regions([band], numbers=[0]).mask(lon, lat).values
            rmx_f = np.where(rmx_m < 0, np.nan, rmx_m.astype(np.float64))
            np.testing.assert_array_equal(np.isnan(rmx_f), np.isnan(up_m))
            valid = ~np.isnan(up_m)
            np.testing.assert_array_equal(rmx_f[valid], up_m[valid])


def test_full_circle_zonal_band_overlap_and_seam_crossing_holes() -> None:
    band_180 = {
        "type": "Polygon",
        "coordinates": [[[-180.0, -20.0], [180.0, -20.0], [180.0, 20.0], [-180.0, 20.0], [-180.0, -20.0]]],
    }
    interior_island = {
        "type": "Polygon",
        "coordinates": [[[10.0, -5.0], [20.0, -5.0], [20.0, 5.0], [10.0, 5.0], [10.0, -5.0]]],
    }
    disjoint_midlat = {
        "type": "Polygon",
        "coordinates": [[[10.0, 30.0], [20.0, 30.0], [20.0, 40.0], [10.0, 40.0], [10.0, 30.0]]],
    }
    disjoint_polar = {
        "type": "Polygon",
        "coordinates": [[[-180.0, 70.0], [180.0, 70.0], [180.0, 90.0], [-180.0, 90.0], [-180.0, 70.0]]],
    }

    assert rmx.Regions([band_180, interior_island], numbers=[0, 1]).overlap is True
    assert rmx.Regions([band_180, disjoint_midlat], numbers=[0, 1]).overlap is False
    assert rmx.Regions([band_180, disjoint_polar], numbers=[0, 1]).overlap is False

    # Full-360° non-polar band with seam-crossing hole ([-180, 180] and [0, 360]).
    band_180_hole = {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -20.0], [180.0, -20.0], [180.0, 20.0], [-180.0, 20.0], [-180.0, -20.0]],
            [[170.0, -10.0], [-170.0, -10.0], [-170.0, 10.0], [170.0, 10.0], [170.0, -10.0]],
        ],
    }
    island_in_180_hole = {
        "type": "Polygon",
        "coordinates": [[[175.0, -5.0], [-175.0, -5.0], [-175.0, 5.0], [175.0, 5.0], [175.0, -5.0]]],
    }
    island_hit_180_hole = {
        "type": "Polygon",
        "coordinates": [[[165.0, -5.0], [-175.0, -5.0], [-175.0, 5.0], [165.0, 5.0], [165.0, -5.0]]],
    }
    r_180_in = rmx.Regions([band_180_hole, island_in_180_hole], numbers=[0, 1])
    assert r_180_in.prepared.has_overlap() is False
    assert r_180_in.overlap is False
    assert rmx.Regions([band_180_hole, island_hit_180_hole], numbers=[0, 1]).overlap is True

    m_180 = r_180_in.mask(
        np.array([165.0, 172.0, 178.0, 180.0, -178.0, -172.0, -165.0], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
        as_numpy=True,
    )
    np.testing.assert_array_equal(m_180[0], [0, -1, 1, 1, 1, -1, 0])

    # Fractional overlap on the seam-crossing hole band must exclude cells inside the hole
    # on both sides of the ±180° cut-seam and give exact 0.5 on cells straddling ±170°.
    r_band_only = rmx.Regions([band_180_hole], numbers=[0])
    lon_cell = np.arange(-178.0, 180.0, 4.0, dtype=np.float64)
    lat_cell = np.array([0.0], dtype=np.float64)
    for area_mode in ("planar", "spherical"):
        frac = r_band_only.mask_3D_frac(
            lon_cell, lat_cell, area_mode=area_mode, dtype=np.float64, as_numpy=True
        )[0, 0]
        # Cell centers: -178 (in hole -> 0), -174 (in hole -> 0), -170 (half -> 0.5),
        # -166 (solid -> 1.0), ..., 166 (solid -> 1.0), 170 (half -> 0.5), 174/178 (in hole -> 0).
        expected = np.where(
            np.abs(lon_cell) > 170.0,
            0.0,
            np.where(np.abs(lon_cell) == 170.0, 0.5, 1.0),
        )
        np.testing.assert_allclose(frac, expected, rtol=1e-11, atol=1e-12)

    band_360_hole = {
        "type": "Polygon",
        "coordinates": [
            [[0.0, -20.0], [360.0, -20.0], [360.0, 20.0], [0.0, 20.0], [0.0, -20.0]],
            [[350.0, -10.0], [10.0, -10.0], [10.0, 10.0], [350.0, 10.0], [350.0, -10.0]],
        ],
    }
    island_in_360_hole = {
        "type": "Polygon",
        "coordinates": [[[355.0, -5.0], [5.0, -5.0], [5.0, 5.0], [355.0, 5.0], [355.0, -5.0]]],
    }
    island_hit_360_hole = {
        "type": "Polygon",
        "coordinates": [[[355.0, -5.0], [15.0, -5.0], [15.0, 5.0], [355.0, 5.0], [355.0, -5.0]]],
    }
    assert rmx.Regions([band_360_hole, island_in_360_hole], numbers=[0, 1]).overlap is False
    assert rmx.Regions([band_360_hole, island_hit_360_hole], numbers=[0, 1]).overlap is True


def test_antimeridian_duplicate_seam_vertices_and_polar_cap_non_regression() -> None:
    am_dup_seam = {
        "type": "Polygon",
        "coordinates": [
            [
                [170.0, -10.0],
                [180.0, -10.0],
                [-180.0, -10.0],
                [-170.0, -10.0],
                [-170.0, 10.0],
                [-180.0, 10.0],
                [180.0, 10.0],
                [170.0, 10.0],
                [170.0, -10.0],
            ]
        ],
    }
    reg_am = rmx.Regions([am_dup_seam], numbers=[0])
    lon = np.array([-175.0, -160.0, 0.0, 160.0, 175.0, 180.0], dtype=np.float64)
    lat = np.array([0.0], dtype=np.float64)
    np.testing.assert_array_equal(reg_am.mask(lon, lat, as_numpy=True)[0], [0, -1, -1, -1, 0, 0])

    south_cap = {
        "type": "Polygon",
        "coordinates": [[[-180.0, -90.0], [180.0, -90.0], [180.0, -70.0], [-180.0, -70.0], [-180.0, -90.0]]],
    }
    reg_cap = rmx.Regions([south_cap], numbers=[0])
    lat_cap = np.array([-90.0, -80.0, -60.0], dtype=np.float64)
    m_cap = reg_cap.mask(lon, lat_cap, as_numpy=True)
    np.testing.assert_array_equal(m_cap[0], [0] * lon.size)
    np.testing.assert_array_equal(m_cap[1], [0] * lon.size)
    np.testing.assert_array_equal(m_cap[2], [-1] * lon.size)
