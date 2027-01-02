"""Tests for exact analytical mask_3D_frac, sparse CSR 3D masks, and fused regional reductions."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import regionmaskx as rmx  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def test_mask_3d_bool_and_sparse_parity() -> None:
    """Verify dense bool 3D mask and CSR sparse 3D mask match 1:1."""
    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(5.0, 5.0, 15.0, 15.0)],
        numbers=[1, 2],
        names=["R1", "R2"],
        abbrevs=["R1", "R2"],
        overlap=True,
    )
    lon = np.array([2.0, 7.0, 12.0], dtype=np.float64)
    lat = np.array([2.0, 7.0, 12.0], dtype=np.float64)

    m3d = r.mask_3D(lon, lat, drop=False, as_numpy=True)
    assert m3d.dtype == np.bool_
    assert m3d.shape == (2, 3, 3)

    sp = r.mask_3D(lon, lat, sparse=True)
    assert sp.n_regions == 2
    assert sp.n_lat == 3
    assert sp.n_lon == 3
    np.testing.assert_array_equal(sp.to_dense_bool(), m3d)


def test_analytical_fractional_overlap_planar_and_spherical() -> None:
    """Verify Sutherland-Hodgman analytical fractional coverage matches exact geometry."""
    # Grid cells centered at (0.5, 0.5) and (1.5, 0.5) with 1x1 deg spacing -> [0,1]x[0,1] and [1,2]x[0,1]
    # Polygon covers [0.25, 1.5] x [0.0, 1.0] -> left cell frac = 0.75, right cell frac = 0.50
    poly = _box(0.25, 0.0, 1.5, 1.0)
    r = rmx.Regions([poly], numbers=[0], names=["Half"], abbrevs=["HF"])
    lon = np.array([0.5, 1.5], dtype=np.float64)
    lat = np.array([0.5, 1.5], dtype=np.float64)

    frac_planar = r.mask_3D_frac(lon, lat, area_mode="planar", drop=False, as_numpy=True)
    assert frac_planar.dtype == np.float32
    np.testing.assert_allclose(frac_planar[0, 0, :], [0.75, 0.50], atol=1e-5)
    np.testing.assert_allclose(frac_planar[0, 1, :], [0.0, 0.0], atol=1e-5)

    # Spherical mode near equator preserves longitudinal fractions while weighting by d(sin lat)
    frac_sph = r.mask_3D_frac(lon, lat, area_mode="spherical", drop=False, as_numpy=True)
    np.testing.assert_allclose(frac_sph[0, 0, :], [0.75, 0.50], atol=1e-5)

    # Sparse fractional roundtrip
    sp_frac = r.mask_3D_frac(lon, lat, area_mode="planar", sparse=True)
    assert sp_frac.is_fractional
    np.testing.assert_allclose(sp_frac.to_dense_frac(), frac_planar, atol=1e-6)

    # mask_3D_frac_approx drop-in parity
    approx = r.mask_3D_frac_approx(lon, lat, drop=False, as_numpy=True)
    np.testing.assert_allclose(approx, frac_planar, atol=1e-6)


def test_fused_regional_mean_sum_count_f32_and_f64() -> None:
    """Verify fused regional reductions on both f32 and f64 with NaN handling and cos(lat) weights."""
    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[0, 1],
        names=["West", "East"],
        abbrevs=["W", "E"],
    )
    lon = np.array([5.0, 15.0, 25.0], dtype=np.float64)
    lat = np.array([5.0, 8.0], dtype=np.float64)

    # Shape (2, 2, 3) -> leading_len=2, n_lat=2, n_lon=3
    data_f64 = np.array(
        [
            [[2.0, 99.0, 10.0], [4.0, 99.0, np.nan]],
            [[6.0, 99.0, 20.0], [np.nan, 99.0, 30.0]],
        ],
        dtype=np.float64,
    )
    data_f32 = data_f64.astype(np.float32)

    mean_f64 = r.regional_mean(data_f64, lon, lat)
    mean_f32 = r.regional_mean(data_f32, lon, lat)
    np.testing.assert_allclose(mean_f64, [[3.0, 10.0], [6.0, 25.0]], rtol=1e-6)
    np.testing.assert_allclose(mean_f32, mean_f64, rtol=1e-6)

    sum_f32 = r.regional_sum(data_f32, lon, lat)
    np.testing.assert_allclose(sum_f32, [[6.0, 10.0], [6.0, 50.0]], rtol=1e-6)

    cnt = r.regional_count(data_f32, lon, lat)
    np.testing.assert_array_equal(cnt, [[2.0, 1.0], [1.0, 2.0]])

    # Weighted cos_lat mean matches manual weighted nanmean
    w_mean = r.regional_mean(data_f32, lon, lat, weights="cos_lat")
    w_lat = np.cos(np.deg2rad(lat))
    expected_w0 = (2.0 * w_lat[0] + 4.0 * w_lat[1]) / (w_lat[0] + w_lat[1])
    np.testing.assert_allclose(w_mean[0, 0], expected_w0, rtol=1e-6)


def test_strided_non_contiguous_transposed_and_negative_stride_reduce() -> None:
    """Verify zero-copy strided gather on transposed (T, Lon, Lat) and negative-stride views."""
    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[0, 1],
        names=["West", "East"],
        abbrevs=["W", "E"],
    )
    rng = np.random.default_rng(123)
    lon = np.linspace(-5.0, 35.0, 9, dtype=np.float64)
    lat = np.linspace(-5.0, 15.0, 7, dtype=np.float64)

    # 1. Transposed (T, Lon, Lat) -> .transpose(0, 2, 1) produces non-C-contiguous view
    raw_t_lon_lat = rng.normal(size=(4, len(lon), len(lat))).astype(np.float64)
    raw_t_lon_lat[1, 2, 3] = np.nan
    view_f64 = np.transpose(raw_t_lon_lat, (0, 2, 1))
    assert not view_f64.flags["C_CONTIGUOUS"]
    contig_f64 = np.ascontiguousarray(view_f64)

    res_strided_64 = r.regional_mean(view_f64, lon, lat, weights="cos_lat")
    res_contig_64 = r.regional_mean(contig_f64, lon, lat, weights="cos_lat")
    assert float(np.nanmax(np.abs(res_strided_64 - res_contig_64))) < 1e-12

    # 2. Negative/stepped strides on all axes: [::-1, ::-1, ::-2]
    full_f32 = rng.normal(size=(3, 14, 18)).astype(np.float32)
    full_f32[0, 2, 4] = np.nan
    sub_f32 = full_f32[::-1, ::-2, ::-2]
    assert not sub_f32.flags["C_CONTIGUOUS"]
    contig_f32 = np.ascontiguousarray(sub_f32)

    res_strided_32 = r.regional_mean(sub_f32, lon, lat, weights="area")
    res_contig_32 = r.regional_mean(contig_f32, lon, lat, weights="area")
    assert float(np.nanmax(np.abs(res_strided_32 - res_contig_32))) < 1e-6

    # 3. SparseMask3D.reduce and unstructured reduce on strided views
    sp = r.mask_3D(lon, lat, sparse=True)
    np.testing.assert_allclose(sp.reduce(view_f64, kind="sum"), sp.reduce(contig_f64, kind="sum"), atol=1e-12)
    lon_u, lat_u = np.meshgrid(lon, lat)
    unstr_view = view_f64.reshape(4, -1)[::-1, ::-1]
    unstr_contig = np.ascontiguousarray(unstr_view)
    lon_rev = lon_u.ravel()[::-1].copy()
    lat_rev = lat_u.ravel()[::-1].copy()
    np.testing.assert_allclose(
        r.prepared.reduce_unstructured(unstr_view, lon_rev, lat_rev),
        r.prepared.reduce_unstructured(unstr_contig, lon_rev, lat_rev),
        atol=1e-12,
    )


def test_high_vertex_yslab_fractional_and_compile_reducer_parity() -> None:
    """Verify Y-slab fractional masks and compile_reducer on high-vertex polygons with holes."""
    theta = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    # CCW exterior disk centered at (20, 15) with radius 10 and CW hole of radius 4
    ext = np.column_stack([20.0 + 10.0 * np.cos(theta), 15.0 + 10.0 * np.sin(theta)])
    ext = np.vstack([ext, ext[0]])
    hole = np.column_stack([20.0 + 4.0 * np.cos(-theta), 15.0 + 4.0 * np.sin(-theta)])
    hole = np.vstack([hole, hole[0]])

    # CW disk centered at (-25, -10) with radius 8
    cw_disk = np.column_stack([-25.0 + 8.0 * np.cos(-theta), -10.0 + 8.0 * np.sin(-theta)])
    cw_disk = np.vstack([cw_disk, cw_disk[0]])

    annulus = {
        "type": "Polygon",
        "coordinates": [ext.tolist(), hole.tolist()],
    }

    r = rmx.Regions(
        [annulus, cw_disk],
        numbers=[0, 1],
        names=["Annulus", "CWDisk"],
        abbrevs=["AN", "CW"],
    )

    lon = np.linspace(-50.0, 50.0, 101, dtype=np.float64)
    lat = np.linspace(-30.0, 35.0, 66, dtype=np.float64)

    for area_mode in ("planar", "spherical"):
        frac = r.mask_3D_frac(lon, lat, area_mode=area_mode, drop=False, as_numpy=True)
        sp = r.mask_3D_frac(lon, lat, area_mode=area_mode, sparse=True)
        np.testing.assert_allclose(sp.to_dense_frac(), frac, atol=1e-6)

        if area_mode == "planar":
            # Exact polygon areas (256-gon) vs integrated fractional grid area (1x1 deg cells)
            expected_annulus = 256 * 0.5 * (10.0**2 - 4.0**2) * np.sin(2.0 * np.pi / 256)
            expected_disk = 256 * 0.5 * (8.0**2) * np.sin(2.0 * np.pi / 256)
            np.testing.assert_allclose(float(frac[0].sum()), expected_annulus, rtol=1e-5, atol=1e-4)
            np.testing.assert_allclose(float(frac[1].sum()), expected_disk, rtol=1e-5, atol=1e-4)

        reducer = r.compile_reducer(lon, lat, fractional=True, area_mode=area_mode)
        rng = np.random.default_rng(42)
        data = rng.normal(size=(2, len(lat), len(lon))).astype(np.float64)
        mean_compiled = reducer.mean(data)
        mean_sparse = sp.reduce(data, kind="mean")
        np.testing.assert_allclose(mean_compiled, mean_sparse, rtol=1e-5, atol=1e-6)


def test_sparse_frac_and_compile_reducer_bounded_edge_cases() -> None:
    """Verify sparse fractional masks, min_frac sparse masks, and fractional reducers across edge cases."""
    off_grid = _box(10.0, 86.0, 20.0, 89.0)
    antimeridian = _box(170.0, -15.0, 190.0, 15.0)
    multipart_gap = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[-120.5, -50.5], [-100.25, -50.5], [-100.25, -35.25], [-120.5, -35.25], [-120.5, -50.5]]],
            [[[40.25, 20.25], [65.75, 20.25], [65.75, 40.75], [40.25, 40.75], [40.25, 20.25]]],
        ],
    }
    south_polar_hole = {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -90.0], [180.0, -90.0], [180.0, -60.0], [-180.0, -60.0], [-180.0, -90.0]],
            [[165.0, -80.0], [-165.0, -80.0], [-165.0, -68.0], [165.0, -68.0], [165.0, -80.0]],
        ],
    }

    r = rmx.Regions(
        [off_grid, antimeridian, multipart_gap, south_polar_hole],
        numbers=[0, 1, 2, 3],
        names=["OffGrid", "Antimeridian", "MultiPartGap", "SouthPolarHole"],
        abbrevs=["OFF", "ANT", "MPG", "SPH"],
    )

    lon_asc = np.linspace(-177.5, 177.5, 72, dtype=np.float64)
    lat_asc = np.linspace(-82.5, 82.5, 34, dtype=np.float64)
    lon_b_asc = np.linspace(-180.0, 180.0, 73, dtype=np.float64)
    lat_b_asc = np.linspace(-85.0, 85.0, 35, dtype=np.float64)

    grids = [
        (lon_asc, lat_asc, None, None),
        (lon_asc[::-1].copy(), lat_asc[::-1].copy(), None, None),
        (lon_asc, lat_asc, lon_b_asc, lat_b_asc),
        (lon_asc[::-1].copy(), lat_asc[::-1].copy(), lon_b_asc[::-1].copy(), lat_b_asc[::-1].copy()),
    ]
    rng = np.random.default_rng(99)

    for lon, lat, lon_b, lat_b in grids:
        data = rng.normal(size=(2, len(lat), len(lon))).astype(np.float64)
        for area_mode in ("planar", "spherical"):
            dense = r.mask_3D_frac(
                lon,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                area_mode=area_mode,
                wrap_lon=True,
                drop=False,
                as_numpy=True,
            )
            sp = r.mask_3D_frac(
                lon,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                area_mode=area_mode,
                wrap_lon=True,
                drop=False,
                sparse=True,
            )
            np.testing.assert_array_equal(sp.to_dense_frac(), dense)
            assert np.all(dense[0] == 0.0)

            sp_drop = r.mask_3D_frac(
                lon,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                area_mode=area_mode,
                wrap_lon=True,
                drop=True,
                sparse=True,
            )
            assert sp_drop.n_regions == 3
            np.testing.assert_array_equal(sp_drop.to_dense_frac(), dense[1:])

            if lon_b is None and lat_b is None and area_mode == "planar":
                dense_mf = r.mask_3D(
                    lon,
                    lat,
                    min_frac=0.35,
                    wrap_lon=True,
                    drop=False,
                    as_numpy=True,
                )
                sp_mf = r.mask_3D(
                    lon,
                    lat,
                    min_frac=0.35,
                    wrap_lon=True,
                    drop=False,
                    sparse=True,
                )
                np.testing.assert_array_equal(sp_mf.to_dense_bool(), dense_mf)

            reducer = r.compile_reducer(
                lon,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                fractional=True,
                area_mode=area_mode,
                wrap_lon=True,
            )
            np.testing.assert_allclose(reducer.mean(data), sp.reduce(data, kind="mean"), rtol=1e-6, atol=1e-6)
