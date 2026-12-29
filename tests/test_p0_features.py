"""Tests for Wave A P0 fixes: Dask streaming, ReductionPlan, curvilinear/unstructured, drop=True, and overlap/AR6 parity."""

from __future__ import annotations

import sys
import warnings

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import regionmaskx as rmx  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Issue #1: Lazy Dask Streaming Reductions
# ---------------------------------------------------------------------------


def test_dask_streaming_reductions_single_and_multi_spatial_chunks() -> None:
    """Verify lazy Dask reductions stay lazy and match eager NumPy across chunk layouts & weights."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    r = rmx.Regions(
        [_box(0.0, 0.0, 12.0, 12.0), _box(18.0, 0.0, 30.0, 12.0), _box(40.0, 0.0, 50.0, 12.0)],
        numbers=[1, 2, 3],
        names=["West", "East", "Empty"],
        abbrevs=["W", "E", "EMP"],
    )
    lon = np.array([2.0, 6.0, 10.0, 15.0, 20.0, 24.0, 28.0, 34.0], dtype=np.float64)
    lat = np.array([2.0, 5.0, 8.0, 11.0, 15.0, 18.0], dtype=np.float64)

    rng = np.random.default_rng(7)
    raw = rng.normal(loc=10.0, scale=2.5, size=(3, 6, 8)).astype(np.float64)
    # Put NaNs in left spatial chunk of region 0, and make time=1 all-NaN in region 1
    raw[0, 0, 0] = np.nan
    raw[1, :, 4:7] = np.nan

    eager_da = xr.DataArray(
        raw, dims=("time", "lat", "lon"), coords={"time": [0, 1, 2], "lat": lat, "lon": lon}, name="var"
    )

    for chunks in [(1, 6, 8), (1, 3, 4), (2, 2, 3)]:
        dask_da = eager_da.chunk({"time": chunks[0], "lat": chunks[1], "lon": chunks[2]})
        for w in [
            None,
            "cos_lat",
            "area",
            np.linspace(1.0, 2.0, len(lat)),
            rng.uniform(0.5, 1.5, (len(lat), len(lon))),
        ]:
            for kind in ("mean", "sum", "count"):
                if kind == "count":
                    if w is not None:
                        continue
                    res_lazy = r.regional_count(dask_da)
                    res_eager = r.regional_count(eager_da)
                elif kind == "sum":
                    res_lazy = r.regional_sum(dask_da, weights=w)
                    res_eager = r.regional_sum(eager_da, weights=w)
                else:
                    res_lazy = r.regional_mean(dask_da, weights=w)
                    res_eager = r.regional_mean(eager_da, weights=w)

                assert hasattr(res_lazy.data, "dask"), (
                    f"expected lazy dask result for chunks={chunks}, kind={kind}, w={type(w)}"
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    computed = res_lazy.compute()
                np.testing.assert_allclose(
                    computed.values, res_eager.values, rtol=1e-12, atol=1e-12, equal_nan=True
                )
                assert computed.dims == ("time", "region")
                assert computed.name == "var"

    # Zero leading dims + transposed (lon, lat) + Dask-backed 2D weights
    da_2d_t = eager_da.isel(time=0).transpose("lon", "lat").chunk({"lon": 4, "lat": 3})
    w_dask = xr.DataArray(
        da.from_array(rng.uniform(0.5, 2.0, (len(lat), len(lon))), chunks=(3, 4)),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )
    res_2d = r.regional_mean(da_2d_t, weights=w_dask)
    assert hasattr(res_2d.data, "dask")
    np.testing.assert_allclose(
        res_2d.compute().values,
        r.regional_mean(eager_da.isel(time=0), weights=w_dask.compute()).values,
        rtol=1e-12,
        equal_nan=True,
    )

    # Size-1 spatial chunks with weights="area" (fractional=True) stay bit-exact
    da_unit_chunks = eager_da.chunk({"time": 2, "lat": 1, "lon": 1})
    res_unit = r.regional_mean(da_unit_chunks, weights="area")
    assert hasattr(res_unit.data, "dask")
    np.testing.assert_allclose(
        res_unit.compute().values,
        r.regional_mean(eager_da, weights="area").values,
        rtol=1e-12,
        equal_nan=True,
    )

    # drop=True on lazy Dask raises helpful ValueError instead of silently calling .compute()
    with pytest.raises(ValueError, match="drop=True is not supported"):
        r.regional_mean(eager_da.chunk({"time": 1, "lat": 3, "lon": 4}), drop=True)


def test_dask_curvilinear_and_unstructured_streaming() -> None:
    """Verify lazy Dask streaming reductions on curvilinear and unstructured grids."""
    xr = pytest.importorskip("xarray")

    r = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)], numbers=[0, 1])
    lon1d = np.array([2.0, 5.0, 15.0, 22.0, 28.0, 35.0], dtype=np.float64)
    lat1d = np.array([2.0, 6.0, 15.0, 18.0], dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)
    rng = np.random.default_rng(19)
    vals = rng.normal(size=(2, 4, 6)).astype(np.float32)
    vals[0, 1, 1] = np.nan

    da_curv = xr.DataArray(
        vals,
        dims=("time", "y", "x"),
        coords={"time": [0, 1], "lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
    )
    res_curv_lazy = r.regional_mean(da_curv.chunk({"time": 1, "y": 2, "x": 3}), weights="cos_lat")
    assert hasattr(res_curv_lazy.data, "dask")
    np.testing.assert_allclose(
        res_curv_lazy.compute().values,
        r.regional_mean(da_curv, weights="cos_lat").values,
        rtol=1e-6,
        equal_nan=True,
    )

    da_unstr = xr.DataArray(
        vals.reshape(2, -1),
        dims=("time", "cell"),
        coords={"time": [0, 1], "lon": ("cell", lon2d.ravel()), "lat": ("cell", lat2d.ravel())},
    )
    res_unstr_lazy = r.regional_mean(da_unstr.chunk({"time": 1, "cell": 8}), unstructured=True)
    assert hasattr(res_unstr_lazy.data, "dask")
    np.testing.assert_allclose(
        res_unstr_lazy.compute().values,
        r.regional_mean(da_unstr, unstructured=True).values,
        rtol=1e-6,
        equal_nan=True,
    )


# ---------------------------------------------------------------------------
# Issue #2: Reusable ReductionPlan / compile_reducer & Dataset Plan Sharing
# ---------------------------------------------------------------------------


def test_compile_reducer_and_dataset_plan_sharing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ReductionPlan API and single-plan-per-grid sharing on xr.Dataset."""
    xr = pytest.importorskip("xarray")

    r = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)], numbers=[10, 20])
    lon = np.array([5.0, 15.0, 25.0], dtype=np.float64)
    lat = np.array([5.0, 8.0], dtype=np.float64)

    plan = r.compile_reducer(lon, lat, weights="cos_lat")
    assert isinstance(plan, rmx.ReductionPlan)
    assert plan.n_regions == 2
    assert plan.n_cells == 6
    assert plan.grid_kind == "rectilinear"
    assert plan.grid_shape == (2, 3)

    arr = np.array([[[2.0, 99.0, 10.0], [4.0, 99.0, np.nan]]], dtype=np.float64)
    np.testing.assert_allclose(plan.mean(arr), r.regional_mean(arr, lon, lat, weights="cos_lat"))
    np.testing.assert_allclose(plan.sum(arr), r.regional_sum(arr, lon, lat, weights="cos_lat"))
    np.testing.assert_allclose(plan.count(arr), r.regional_count(arr, lon, lat))

    # Strided and F-contiguous views on ReductionPlan and regional_mean
    strided = np.transpose(np.broadcast_to(arr, (2, 2, 3)), (0, 2, 1)).transpose(0, 2, 1)
    np.testing.assert_allclose(plan.mean(strided), r.regional_mean(strided, lon, lat, weights="cos_lat"))
    f_contig = np.asfortranarray(arr)
    assert f_contig.flags["F_CONTIGUOUS"] and not f_contig.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(plan.mean(f_contig), r.regional_mean(arr, lon, lat, weights="cos_lat"))
    np.testing.assert_allclose(r.regional_mean(f_contig, lon, lat), r.regional_mean(arr, lon, lat))

    # Dataset with 3 spatial variables + 1 non-spatial variable shares ONE plan
    ds = xr.Dataset(
        {
            "tas": (("time", "lat", "lon"), arr),
            "pr": (("time", "lon", "lat"), np.transpose(arr, (0, 2, 1)) * 2.0),
            "psl": (("lat", "lon"), arr[0] + 1000.0),
            "time_bnds": (("time", "bnds"), np.array([[0.0, 1.0]])),
        },
        coords={"time": [0], "lat": lat, "lon": lon},
    )

    compile_calls = 0
    orig_compile = rmx.Regions._compile_reducer_from_grid

    def _spy(self_r: rmx.Regions, *args: object, **kwargs: object) -> rmx.ReductionPlan:
        nonlocal compile_calls
        compile_calls += 1
        return orig_compile(self_r, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rmx.Regions, "_compile_reducer_from_grid", _spy)
    ds_out = r.regional_mean(ds, weights="cos_lat")
    assert compile_calls == 1
    assert set(ds_out.data_vars) == {"tas", "pr", "psl", "time_bnds"}
    np.testing.assert_allclose(ds_out["tas"].values, plan.mean(arr))
    np.testing.assert_allclose(ds_out["pr"].values, plan.mean(arr) * 2.0)
    np.testing.assert_allclose(ds_out["psl"].values, plan.mean(arr[0] + 1000.0))
    np.testing.assert_array_equal(ds_out["time_bnds"].values, ds["time_bnds"].values)

    # Lazy Dask Dataset stays lazy across all spatial variables
    ds_lazy = r.regional_mean(ds.chunk({"time": 1, "lat": 1, "lon": 2}), weights="cos_lat")
    assert hasattr(ds_lazy["tas"].data, "dask")
    assert hasattr(ds_lazy["pr"].data, "dask")
    assert hasattr(ds_lazy["psl"].data, "dask")
    np.testing.assert_allclose(ds_lazy["tas"].compute().values, ds_out["tas"].values, rtol=1e-12)
    np.testing.assert_allclose(ds_lazy["pr"].compute().values, ds_out["pr"].values, rtol=1e-12)


# ---------------------------------------------------------------------------
# Issue #3: Curvilinear & Unstructured 3D Masking + Curvilinear Reduction
# ---------------------------------------------------------------------------


def test_curvilinear_and_unstructured_3d_overlaps_and_reduce() -> None:
    """Verify native 3D curvilinear/unstructured masks preserve overlaps and curvilinear reduce works."""
    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(5.0, 0.0, 15.0, 10.0)],
        numbers=[1, 2],
        names=["A", "B"],
        abbrevs=["A", "B"],
        overlap=True,
    )
    lon1d = np.array([2.5, 7.5, 12.5, 20.0], dtype=np.float64)
    lat1d = np.array([5.0, 15.0], dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)

    m3d_curv = r.mask_3D(lon2d, lat2d, drop=False, as_numpy=True)
    assert m3d_curv.shape == (2, 2, 4)
    assert m3d_curv.dtype == np.bool_
    # Point (lon=7.5, lat=5.0) at [0, 1] lies inside BOTH overlapping boxes
    assert m3d_curv[0, 0, 1] and m3d_curv[1, 0, 1]
    assert m3d_curv[0, 0, 0] and not m3d_curv[1, 0, 0]
    assert not m3d_curv[0, 0, 2] and m3d_curv[1, 0, 2]

    m3d_unstr = r.mask_3D(lon2d.ravel(), lat2d.ravel(), unstructured=True, drop=False, as_numpy=True)
    assert m3d_unstr.shape == (2, 8)
    np.testing.assert_array_equal(m3d_unstr.reshape(2, 2, 4), m3d_curv)

    # Curvilinear fused reduction (f32, strided, cos_lat)
    data = np.array([[[1.0, 3.0, 5.0, 100.0], [99.0, 99.0, 99.0, 99.0]]], dtype=np.float32)
    curv_mean = r.regional_mean(data, lon2d, lat2d)
    np.testing.assert_allclose(curv_mean, [[2.0, 4.0]], rtol=1e-6)
    curv_sum = r.regional_sum(data, lon2d, lat2d)
    np.testing.assert_allclose(curv_sum, [[4.0, 8.0]], rtol=1e-6)
    curv_cnt = r.regional_count(data, lon2d, lat2d)
    np.testing.assert_array_equal(curv_cnt, [[2.0, 2.0]])

    # Truly non-C-contiguous strided view + non-uniform cos_lat weighting across 2 latitudes
    lon2d_w, lat2d_w = np.meshgrid(
        np.array([2.5, 7.5, 12.5, 20.0], dtype=np.float64),
        np.array([2.0, 8.0], dtype=np.float64),
    )
    data_w = np.array([[[1.0, 2.0, 4.0, 100.0], [5.0, 6.0, 8.0, 100.0]]], dtype=np.float32)
    raw_t = np.transpose(data_w, (0, 2, 1)).copy()
    data_strided = np.transpose(raw_t, (0, 2, 1))
    assert not data_strided.flags["C_CONTIGUOUS"]
    w_expected = ((1.0 + 2.0) * np.cos(np.deg2rad(2.0)) + (5.0 + 6.0) * np.cos(np.deg2rad(8.0))) / (
        2.0 * np.cos(np.deg2rad(2.0)) + 2.0 * np.cos(np.deg2rad(8.0))
    )
    res_cw = r.regional_mean(data_strided, lon2d_w, lat2d_w, weights="cos_lat")
    np.testing.assert_allclose(res_cw[0, 0], w_expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# Issue #4: Rust-Native drop=True Active Region Parity
# ---------------------------------------------------------------------------


def test_rust_native_drop_true_parity() -> None:
    """Verify Rust-native drop=True on mask_3D and mask_3D_frac matches drop=False sliced."""
    ar6 = rmx.defined_regions.ar6.all
    lon = np.linspace(-10.0, 40.0, 26)
    lat = np.linspace(30.0, 65.0, 18)

    m_all = ar6.mask_3D(lon, lat, drop=False, as_numpy=True)
    keep_expected = np.any(m_all, axis=(1, 2))
    m_drop = ar6.mask_3D(lon, lat, drop=True, as_numpy=True)
    assert m_drop.shape[0] < m_all.shape[0]
    np.testing.assert_array_equal(m_drop, m_all[keep_expected])

    # xarray region coords parity
    xr = pytest.importorskip("xarray")
    da_grid = xr.DataArray(
        np.zeros((len(lat), len(lon))), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )
    m_drop_xr = ar6.mask_3D(da_grid, drop=True)
    m_all_xr = ar6.mask_3D(da_grid, drop=False).isel(region=keep_expected)
    np.testing.assert_array_equal(m_drop_xr.values, m_all_xr.values)
    np.testing.assert_array_equal(m_drop_xr.coords["region"].values, m_all_xr.coords["region"].values)

    # Fractional drop=True parity (planar & spherical, f32 & f64)
    for area_mode in ("planar", "spherical"):
        f_all = ar6.mask_3D_frac(lon, lat, area_mode=area_mode, drop=False, as_numpy=True)
        f_drop = ar6.mask_3D_frac(lon, lat, area_mode=area_mode, drop=True, dtype="float64", as_numpy=True)
        keep_f = np.any(f_all > 0.0, axis=(1, 2))
        np.testing.assert_allclose(f_drop, f_all[keep_f].astype(np.float64), atol=1e-7)

    # Empty domain -> 0 active regions
    lon_empty = np.array([0.0, 1.0])
    lat_empty = np.array([0.0, 1.0])
    r_far = rmx.Regions([_box(50.0, 50.0, 60.0, 60.0)], numbers=[0])
    assert r_far.mask_3D(lon_empty, lat_empty, drop=True, as_numpy=True).shape == (0, 2, 2)
    assert r_far.mask_3D_frac(lon_empty, lat_empty, drop=True, as_numpy=True).shape == (0, 2, 2)


# ---------------------------------------------------------------------------
# Issue #6: AR6 / Overlap Semantics & Shared-Boundary Parity
# ---------------------------------------------------------------------------


def test_overlap_semantics_prudence_ar6_and_shared_edges() -> None:
    """Verify overlap=True vs False semantics, AR6 metadata, and shared edge/vertex tie-breaking."""
    ar6_all = rmx.defined_regions.ar6.all
    ar6_land = rmx.defined_regions.ar6.land
    ar6_ocean = rmx.defined_regions.ar6.ocean
    prudence = rmx.defined_regions.prudence

    assert ar6_all.overlap is False
    assert ar6_land.overlap is False
    assert ar6_ocean.overlap is False
    assert prudence.overlap is True

    lon = np.linspace(-15.0, 35.0, 51)
    lat = np.linspace(35.0, 70.0, 36)

    # 2D mask() raises on overlap=True unless overlap=False is passed
    with pytest.raises(ValueError, match="overlapping regions"):
        prudence.mask(lon, lat, as_numpy=True)

    m2d_pr = prudence.mask(lon, lat, overlap=False, as_numpy=True)
    assert m2d_pr.shape == (36, 51)
    m3d_pr = prudence.mask_3D(lon, lat, drop=False, as_numpy=True)
    assert m3d_pr.shape == (8, 36, 51)
    # PRUDENCE regions overlap in central/western Europe -> some cells belong to >1 region
    assert np.max(np.sum(m3d_pr, axis=0)) >= 2

    # Shared edge and shared vertex 4-quadrant checkerboard under regionmask half-open rule
    quads = rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(10.0, 0.0, 20.0, 10.0),
            _box(0.0, 10.0, 10.0, 20.0),
            _box(10.0, 10.0, 20.0, 20.0),
        ],
        numbers=[0, 1, 2, 3],
        overlap=False,
    )
    qlon = np.array([5.0, 10.0, 15.0], dtype=np.float64)
    qlat = np.array([5.0, 10.0, 15.0], dtype=np.float64)
    qm2d = quads.mask(qlon, qlat, as_numpy=True)
    qm3d = quads.mask_3D(qlon, qlat, drop=False, as_numpy=True)
    # Under (lon_min, lon_max] x (lat_min, lat_max], shared vertex (10, 10) belongs ONLY to quadrant 0!
    assert qm2d[1, 1] == 0
    assert np.sum(qm3d[:, 1, 1]) == 1
    assert qm3d[0, 1, 1]
    # Every shared boundary cell belongs to exactly 1 quadrant (no double-counting)
    assert np.all(np.sum(qm3d, axis=0) == 1)

    # AR6 abutting boundaries on 2-deg grid must not produce >1 region per interior/shared-edge cell
    glon = np.linspace(-179.0, 179.0, 180)
    glat = np.linspace(-89.0, 89.0, 90)
    ar6_m3d = ar6_all.mask_3D(glon, glat, drop=False, as_numpy=True)
    assert ar6_m3d.shape == (58, 90, 180)
    assert np.all(np.sum(ar6_m3d, axis=0) <= 1)
