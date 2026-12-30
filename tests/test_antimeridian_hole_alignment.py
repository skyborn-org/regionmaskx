"""Regression tests for antimeridian and prime-meridian interior hole branch alignment."""

from __future__ import annotations

import math

import numpy as np

import regionmaskx as rmx


def _poly(
    exterior: list[list[float]],
    holes: list[list[list[float]]] | None = None,
) -> dict[str, object]:
    rings = [exterior]
    if holes:
        rings.extend(holes)
    return {"type": "Polygon", "coordinates": rings}


def _rect_ring(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_antimeridian_donut_bounds_mask_and_fractional_parity() -> None:
    ext_start_plus = [[170.0, -20.0], [-170.0, -20.0], [-170.0, 20.0], [170.0, 20.0], [170.0, -20.0]]
    ext_start_minus = [[-170.0, -20.0], [170.0, -20.0], [170.0, 20.0], [-170.0, 20.0], [-170.0, -20.0]]

    cases = [
        (
            "west_hole",
            [[-178.0, -5.0], [-178.0, 5.0], [-172.0, 5.0], [-172.0, -5.0], [-178.0, -5.0]],
            [-175.0, 185.0],
            [-171.0, 175.0, 180.0],
            6.0,
            _rect_ring(-177.0, -3.0, -173.0, 3.0),
            _rect_ring(-177.0, -3.0, -165.0, 3.0),
        ),
        (
            "east_hole",
            [[172.0, -5.0], [172.0, 5.0], [178.0, 5.0], [178.0, -5.0], [172.0, -5.0]],
            [175.0, -185.0],
            [-175.0, 171.0, 180.0],
            6.0,
            _rect_ring(173.0, -3.0, 177.0, 3.0),
            _rect_ring(165.0, -3.0, 177.0, 3.0),
        ),
        (
            "seam_hole",
            [[175.0, -5.0], [-175.0, -5.0], [-175.0, 5.0], [175.0, 5.0], [175.0, -5.0]],
            [180.0, -178.0, 178.0],
            [172.0, -172.0],
            10.0,
            [[177.0, -3.0], [-177.0, -3.0], [-177.0, 3.0], [177.0, 3.0], [177.0, -3.0]],
            [[172.0, -3.0], [-177.0, -3.0], [-177.0, 3.0], [172.0, 3.0], [172.0, -3.0]],
        ),
    ]

    lon_f = np.arange(165.0, 196.0, 2.0, dtype=np.float64)
    lat_f = np.arange(-25.0, 26.0, 5.0, dtype=np.float64)
    lon_b = np.arange(164.0, 197.0, 2.0, dtype=np.float64)
    lat_b = np.arange(-27.5, 28.0, 5.0, dtype=np.float64)
    dlon = np.diff(lon_b)
    dlat = np.diff(lat_b)
    dsin = np.sin(np.deg2rad(lat_b[1:])) - np.sin(np.deg2rad(lat_b[:-1]))
    cell_planar = np.outer(dlat, dlon)
    cell_sph = np.outer(dsin, np.deg2rad(dlon))

    ext_planar = 20.0 * 40.0
    ext_sph = math.radians(20.0) * (math.sin(math.radians(20.0)) - math.sin(math.radians(-20.0)))

    for ext_label, ext_ring in (("start_plus170", ext_start_plus), ("start_minus170", ext_start_minus)):
        for h_label, hole_ring, in_hole_lons, in_shell_lons, h_width, isl_in, isl_hit in cases:
            donut = _poly(ext_ring, [hole_ring])
            reg = rmx.Regions([donut], numbers=[0])

            b = reg.bounds_global
            assert abs((b[2] - b[0]) - 20.0) < 1e-9, f"{ext_label}/{h_label} bounds_global={b}"
            assert b[1] == -20.0 and b[3] == 20.0

            test_lons = np.array(in_hole_lons + in_shell_lons, dtype=np.float64)
            lat = np.array([0.0], dtype=np.float64)
            expected_mask = [-1] * len(in_hole_lons) + [0] * len(in_shell_lons)
            expected_3d = [False] * len(in_hole_lons) + [True] * len(in_shell_lons)

            np.testing.assert_array_equal(
                reg.mask(test_lons, lat, as_numpy=True)[0],
                expected_mask,
                err_msg=f"{ext_label}/{h_label} mask",
            )
            np.testing.assert_array_equal(
                reg.mask_3D(test_lons, lat, as_numpy=True)[0, 0],
                expected_3d,
                err_msg=f"{ext_label}/{h_label} mask_3D",
            )

            # Analytical planar and spherical fractional area conservation.
            fa = reg.mask_3D_frac_approx(lon_f, lat_f, dtype=np.float64, as_numpy=True)[0]
            fp = reg.mask_3D_frac(lon_f, lat_f, area_mode="planar", dtype=np.float64, as_numpy=True)[0]
            fs = reg.mask_3D_frac(lon_f, lat_f, area_mode="spherical", dtype=np.float64, as_numpy=True)[0]
            np.testing.assert_allclose(fa, fp, rtol=1e-11, atol=1e-12)
            hole_planar = h_width * 10.0
            hole_sph = math.radians(h_width) * (math.sin(math.radians(5.0)) - math.sin(math.radians(-5.0)))
            np.testing.assert_allclose(
                float(np.sum(fp * cell_planar)),
                ext_planar - hole_planar,
                rtol=1e-11,
                atol=1e-12,
                err_msg=f"{ext_label}/{h_label} planar area",
            )
            np.testing.assert_allclose(
                float(np.sum(fs * cell_sph)),
                ext_sph - hole_sph,
                rtol=1e-11,
                atol=1e-12,
                err_msg=f"{ext_label}/{h_label} spherical area",
            )

            # Overlap detection: island inside hole -> False; island crossing hole wall -> True.
            r_in = rmx.Regions([donut, _poly(isl_in)], numbers=[0, 1])
            assert r_in.prepared.has_overlap() is False, f"{ext_label}/{h_label} inside hole"
            assert r_in.overlap is False

            r_hit = rmx.Regions([donut, _poly(isl_hit)], numbers=[0, 1])
            assert r_hit.prepared.has_overlap() is True, f"{ext_label}/{h_label} hit hole wall"
            assert r_hit.overlap is True


def test_antimeridian_hole_exact_zero_cell_fraction() -> None:
    anti_donut = _poly(
        [[170.0, -20.0], [-170.0, -20.0], [-170.0, 20.0], [170.0, 20.0], [170.0, -20.0]],
        [[[-178.0, -5.0], [-178.0, 5.0], [-172.0, 5.0], [-172.0, -5.0], [-178.0, -5.0]]],
    )
    r = rmx.Regions([anti_donut], numbers=[0])
    assert r.bounds_global == (170.0, -20.0, 190.0, 20.0)

    lon_f = np.array([-177.0, -175.0, -173.0, -171.0], dtype=np.float64)
    lat_f = np.array([-2.0, 0.0, 2.0], dtype=np.float64)
    frac_approx = r.mask_3D_frac_approx(lon_f, lat_f, dtype=np.float64, as_numpy=True)
    np.testing.assert_allclose(float(frac_approx[0, 1, 1]), 0.0, atol=1e-12)
    np.testing.assert_allclose(float(frac_approx[0, 1, 3]), 1.0, atol=1e-12)
    for area_mode in ("planar", "spherical"):
        frac = r.mask_3D_frac(lon_f, lat_f, area_mode=area_mode, dtype=np.float64, as_numpy=True)
        np.testing.assert_allclose(float(frac[0, 1, 1]), 0.0, atol=1e-12)
        np.testing.assert_allclose(float(frac[0, 1, 3]), 1.0, atol=1e-12)


def test_prime_meridian_360_donut_holes_across_branches() -> None:
    pm_ext = [[350.0, -20.0], [10.0, -20.0], [10.0, 20.0], [350.0, 20.0], [350.0, -20.0]]

    cases = [
        (
            "hole_2_8",
            _rect_ring(2.0, -5.0, 8.0, 5.0),
            [5.0, -355.0],
            [355.0, 0.0],
            6.0,
            _rect_ring(3.0, -3.0, 7.0, 3.0),
            _rect_ring(3.0, -3.0, 12.0, 3.0),
        ),
        (
            "hole_352_358",
            _rect_ring(352.0, -5.0, 358.0, 5.0),
            [355.0, -5.0],
            [5.0, 0.0],
            6.0,
            _rect_ring(353.0, -3.0, 357.0, 3.0),
            _rect_ring(348.0, -3.0, 357.0, 3.0),
        ),
        (
            "hole_neg8_neg2",
            _rect_ring(-8.0, -5.0, -2.0, 5.0),
            [-5.0, 355.0],
            [5.0, 0.0],
            6.0,
            _rect_ring(-7.0, -3.0, -3.0, 3.0),
            _rect_ring(-12.0, -3.0, -3.0, 3.0),
        ),
        (
            "hole_355_5",
            [[355.0, -5.0], [5.0, -5.0], [5.0, 5.0], [355.0, 5.0], [355.0, -5.0]],
            [0.0, 358.0, 2.0, -2.0],
            [352.0, 8.0],
            10.0,
            [[357.0, -3.0], [3.0, -3.0], [3.0, 3.0], [357.0, 3.0], [357.0, -3.0]],
            [[352.0, -3.0], [3.0, -3.0], [3.0, 3.0], [352.0, 3.0], [352.0, -3.0]],
        ),
    ]

    lon_f = np.arange(-15.0, 16.0, 2.0, dtype=np.float64)
    lat_f = np.arange(-25.0, 26.0, 5.0, dtype=np.float64)
    lon_b = np.arange(-16.0, 17.0, 2.0, dtype=np.float64)
    lat_b = np.arange(-27.5, 28.0, 5.0, dtype=np.float64)
    dlon = np.diff(lon_b)
    dlat = np.diff(lat_b)
    dsin = np.sin(np.deg2rad(lat_b[1:])) - np.sin(np.deg2rad(lat_b[:-1]))
    cell_planar = np.outer(dlat, dlon)
    cell_sph = np.outer(dsin, np.deg2rad(dlon))

    ext_planar = 20.0 * 40.0
    ext_sph = math.radians(20.0) * (math.sin(math.radians(20.0)) - math.sin(math.radians(-20.0)))

    for label, hole_ring, in_hole_lons, in_shell_lons, h_width, isl_in, isl_hit in cases:
        donut = _poly(pm_ext, [hole_ring])
        reg = rmx.Regions([donut], numbers=[0])

        b = reg.bounds_global
        assert abs((b[2] - b[0]) - 20.0) < 1e-9, f"{label} bounds_global={b}"
        assert -360.0 <= b[0] and b[2] <= 360.0

        test_lons = np.array(in_hole_lons + in_shell_lons, dtype=np.float64)
        lat = np.array([0.0], dtype=np.float64)
        expected_mask = [-1] * len(in_hole_lons) + [0] * len(in_shell_lons)
        np.testing.assert_array_equal(
            reg.mask(test_lons, lat, as_numpy=True)[0],
            expected_mask,
            err_msg=f"{label} mask",
        )
        np.testing.assert_array_equal(
            reg.mask_3D(test_lons, lat, as_numpy=True)[0, 0],
            [v >= 0 for v in expected_mask],
            err_msg=f"{label} mask_3D",
        )

        fa = reg.mask_3D_frac_approx(lon_f, lat_f, dtype=np.float64, as_numpy=True)[0]
        fp = reg.mask_3D_frac(lon_f, lat_f, area_mode="planar", dtype=np.float64, as_numpy=True)[0]
        fs = reg.mask_3D_frac(lon_f, lat_f, area_mode="spherical", dtype=np.float64, as_numpy=True)[0]
        np.testing.assert_allclose(fa, fp, rtol=1e-11, atol=1e-12)
        hole_planar = h_width * 10.0
        hole_sph = math.radians(h_width) * (math.sin(math.radians(5.0)) - math.sin(math.radians(-5.0)))
        np.testing.assert_allclose(
            float(np.sum(fp * cell_planar)),
            ext_planar - hole_planar,
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"{label} planar area",
        )
        np.testing.assert_allclose(
            float(np.sum(fs * cell_sph)),
            ext_sph - hole_sph,
            rtol=1e-11,
            atol=1e-12,
            err_msg=f"{label} spherical area",
        )

        assert rmx.Regions([donut, _poly(isl_in)], numbers=[0, 1]).overlap is False
        assert rmx.Regions([donut, _poly(isl_hit)], numbers=[0, 1]).overlap is True


def test_figure_eight_antimeridian_exterior_with_opposite_branch_hole() -> None:
    fig8_ext = [
        [180.0, 0.0],
        [170.0, -5.0],
        [170.0, -20.0],
        [-170.0, -20.0],
        [-170.0, -5.0],
        [180.0, 0.0],
        [-170.0, 5.0],
        [-170.0, 20.0],
        [170.0, 20.0],
        [170.0, 5.0],
        [180.0, 0.0],
    ]
    north_west_hole = _rect_ring(-178.0, 8.0, -172.0, 16.0)
    poly = _poly(fig8_ext, [north_west_hole])
    reg = rmx.Regions([poly], numbers=[0])

    lon = np.array([-175.0, 175.0], dtype=np.float64)
    lat = np.array([-12.0, 12.0], dtype=np.float64)
    m = reg.mask(lon, lat, as_numpy=True)
    np.testing.assert_array_equal(m, [[0, 0], [-1, 0]])

    isl_in = _poly(_rect_ring(-177.0, 10.0, -173.0, 14.0))
    isl_hit = _poly(_rect_ring(-177.0, 10.0, -165.0, 14.0))
    assert rmx.Regions([poly, isl_in], numbers=[0, 1]).overlap is False
    assert rmx.Regions([poly, isl_hit], numbers=[0, 1]).overlap is True


def test_full_circle_zonal_band_with_opposite_branch_and_seam_crossing_holes() -> None:
    # Full-360° [-180, 180] zonal band with opposite-branch [350, 355] hole aligns into [-10, -5].
    band_180_opp = _poly(
        [[-180.0, -20.0], [180.0, -20.0], [180.0, 20.0], [-180.0, 20.0], [-180.0, -20.0]],
        [_rect_ring(350.0, -5.0, 355.0, 5.0)],
    )
    r_180_opp = rmx.Regions([band_180_opp], numbers=[0])
    assert r_180_opp.bounds_global == (-180.0, -20.0, 180.0, 20.0)
    lon = np.array([-7.5, 352.5, 0.0, 90.0], dtype=np.float64)
    lat = np.array([0.0], dtype=np.float64)
    np.testing.assert_array_equal(r_180_opp.mask(lon, lat, as_numpy=True)[0], [-1, -1, 0, 0])
    assert (
        rmx.Regions([band_180_opp, _poly(_rect_ring(-9.0, -3.0, -6.0, 3.0))], numbers=[0, 1]).overlap is False
    )
    assert (
        rmx.Regions([band_180_opp, _poly(_rect_ring(-9.0, -3.0, -2.0, 3.0))], numbers=[0, 1]).overlap is True
    )

    # Full-360° [0, 360] zonal band with opposite-branch [-170, -160] hole aligns into [190, 200].
    band_360_opp = _poly(
        [[0.0, -20.0], [360.0, -20.0], [360.0, 20.0], [0.0, 20.0], [0.0, -20.0]],
        [_rect_ring(-170.0, -5.0, -160.0, 5.0)],
    )
    r_360_opp = rmx.Regions([band_360_opp], numbers=[0])
    assert r_360_opp.bounds_global == (0.0, -20.0, 360.0, 20.0)
    lon2 = np.array([-165.0, 195.0, 10.0, 180.0], dtype=np.float64)
    np.testing.assert_array_equal(r_360_opp.mask(lon2, lat, as_numpy=True)[0], [-1, -1, 0, 0])
    assert (
        rmx.Regions([band_360_opp, _poly(_rect_ring(192.0, -3.0, 198.0, 3.0))], numbers=[0, 1]).overlap
        is False
    )
    assert (
        rmx.Regions([band_360_opp, _poly(_rect_ring(192.0, -3.0, 205.0, 3.0))], numbers=[0, 1]).overlap
        is True
    )

    # Full-360° [0, 360] zonal band with seam-crossing [350, 10] hole composes cleanly.
    band_360_seam = _poly(
        [[0.0, -20.0], [360.0, -20.0], [360.0, 20.0], [0.0, 20.0], [0.0, -20.0]],
        [[[350.0, -10.0], [10.0, -10.0], [10.0, 10.0], [350.0, 10.0], [350.0, -10.0]]],
    )
    r_360_seam = rmx.Regions([band_360_seam], numbers=[0])
    b = r_360_seam.bounds_global
    assert -360.0 <= b[0] and b[2] <= 360.0
    lon3 = np.array([345.0, 355.0, 0.0, 5.0, 15.0], dtype=np.float64)
    np.testing.assert_array_equal(r_360_seam.mask(lon3, lat, as_numpy=True)[0], [0, -1, -1, -1, 0])
    isl_seam_in = _poly([[355.0, -5.0], [5.0, -5.0], [5.0, 5.0], [355.0, 5.0], [355.0, -5.0]])
    isl_seam_hit = _poly([[355.0, -5.0], [15.0, -5.0], [15.0, 5.0], [355.0, 5.0], [355.0, -5.0]])
    assert rmx.Regions([band_360_seam, isl_seam_in], numbers=[0, 1]).overlap is False
    assert rmx.Regions([band_360_seam, isl_seam_hit], numbers=[0, 1]).overlap is True
