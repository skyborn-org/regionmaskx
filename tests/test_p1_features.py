"""Tests for Wave B features (Issues #7, #8, #9, #11) and Wave A perf cleanups (#53)."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import regionmaskx as rmx  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def _ref_weighted_var(vals: np.ndarray, weights: np.ndarray, ddof: int) -> float:
    mask = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    v = vals[mask]
    w = weights[mask]
    if v.size == 0 or v.size <= ddof:
        return float("nan")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float("nan")
    w_mean = float(np.sum(w * v) / w_sum)
    m2 = float(np.sum(w * (v - w_mean) ** 2))
    if ddof == 0:
        return max(0.0, m2 / w_sum)
    denom = w_sum * w_sum - float(ddof) * float(np.sum(w * w))
    if denom <= 0.0:
        return float("nan")
    return max(0.0, (w_sum / denom) * m2)


def _ref_weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    mask = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    v = vals[mask]
    w = weights[mask]
    if v.size == 0:
        return float("nan")
    if v.size == 1:
        return float(v[0])
    order = np.argsort(v, kind="mergesort")
    vs = v[order]
    ws = w[order]
    if np.allclose(ws, ws[0], rtol=1e-12, atol=1e-12):
        return float(np.quantile(vs, q))
    cdf = (np.cumsum(ws) - 0.5 * ws) / np.sum(ws)
    return float(np.interp(q, cdf, vs))


# ---------------------------------------------------------------------------
# Issue #7: Expanded Fused Reductions (std, var, min, max, quantile)
# ---------------------------------------------------------------------------


def test_expanded_regional_reductions_parity() -> None:
    """Verify regional_{std,var,min,max,quantile} & ReductionPlan methods vs NumPy/xarray."""
    xr = pytest.importorskip("xarray")

    r = rmx.Regions(
        [_box(0.0, 0.0, 12.0, 12.0), _box(18.0, 0.0, 30.0, 12.0), _box(40.0, 0.0, 50.0, 12.0)],
        numbers=[1, 2, 3],
        names=["West", "East", "Empty"],
        abbrevs=["W", "E", "EMP"],
    )
    lon = np.array([2.0, 6.0, 10.0, 15.0, 20.0, 24.0, 28.0, 34.0], dtype=np.float64)
    lat = np.array([2.0, 5.0, 8.0, 11.0, 15.0, 18.0], dtype=np.float64)

    rng = np.random.default_rng(42)
    raw = rng.normal(loc=5.0, scale=3.0, size=(3, 6, 8)).astype(np.float64)
    raw[0, 0, 0] = np.nan
    raw[1, :, 4:7] = np.nan  # East region all-NaN at t=1
    raw[2, 0:4, 4:7] = np.array(
        [[7.0, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, np.nan]]
    )  # Single valid cell in East at t=2 -> ddof=1 gives NaN

    m3d = r.mask_3D(lon, lat, drop=False, as_numpy=True)
    w_lat = np.cos(np.deg2rad(lat))
    w_2d = np.broadcast_to(w_lat[:, None], (len(lat), len(lon))).copy()

    # 1. Unweighted std/var (ddof=0 & 1), min, max, quantile (q=0.5, 0.9) on contiguous & strided f64
    plan_unw = r.compile_reducer(lon, lat)
    raw_strided = np.transpose(np.transpose(raw, (0, 2, 1)).copy(), (0, 2, 1))
    assert not raw_strided.flags["C_CONTIGUOUS"]

    for ddof in (0, 1):
        ref_var = np.full((3, 3), np.nan, dtype=np.float64)
        for t in range(3):
            for reg_i in range(3):
                vals = raw[t][m3d[reg_i]]
                vals = vals[np.isfinite(vals)]
                if vals.size > ddof:
                    ref_var[t, reg_i] = np.var(vals, ddof=ddof)
        ref_std = np.sqrt(ref_var)

        got_var = r.regional_var(raw, lon, lat, ddof=ddof)
        got_std = r.regional_std(raw, lon, lat, ddof=ddof)
        np.testing.assert_allclose(got_var, ref_var, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(got_std, ref_std, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(
            plan_unw.var(raw_strided, ddof=ddof), ref_var, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            plan_unw.std(raw_strided, ddof=ddof), ref_std, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    ref_min = np.full((3, 3), np.nan, dtype=np.float64)
    ref_max = np.full((3, 3), np.nan, dtype=np.float64)
    for t in range(3):
        for reg_i in range(3):
            vals = raw[t][m3d[reg_i]]
            vals = vals[np.isfinite(vals)]
            if vals.size > 0:
                ref_min[t, reg_i] = np.min(vals)
                ref_max[t, reg_i] = np.max(vals)

    np.testing.assert_allclose(r.regional_min(raw, lon, lat), ref_min, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(r.regional_max(raw, lon, lat), ref_max, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(plan_unw.min(raw_strided), ref_min, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(plan_unw.max(raw_strided), ref_max, rtol=1e-12, atol=1e-12, equal_nan=True)

    for q in (0.5, 0.9):
        ref_q = np.full((3, 3), np.nan, dtype=np.float64)
        for t in range(3):
            for reg_i in range(3):
                vals = raw[t][m3d[reg_i]]
                vals = vals[np.isfinite(vals)]
                if vals.size > 0:
                    ref_q[t, reg_i] = np.quantile(vals, q)
        np.testing.assert_allclose(
            r.regional_quantile(raw, lon, lat, q=q), ref_q, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            plan_unw.quantile(raw_strided, q), ref_q, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # 2. Weighted var/std (cos_lat & 1D lat weights) and weighted quantile
    plan_w = r.compile_reducer(lon, lat, weights="cos_lat")
    for ddof in (0, 1):
        ref_wvar = np.full((3, 3), np.nan, dtype=np.float64)
        for t in range(3):
            for reg_i in range(3):
                ref_wvar[t, reg_i] = _ref_weighted_var(raw[t][m3d[reg_i]], w_2d[m3d[reg_i]], ddof)
        got_wvar = r.regional_var(raw, lon, lat, weights="cos_lat", ddof=ddof)
        got_wstd = r.regional_std(raw, lon, lat, weights=w_lat, ddof=ddof)
        np.testing.assert_allclose(got_wvar, ref_wvar, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(got_wstd, np.sqrt(ref_wvar), rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(
            plan_w.var(raw_strided, ddof=ddof), ref_wvar, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    ref_wq = np.full((3, 3), np.nan, dtype=np.float64)
    for t in range(3):
        for reg_i in range(3):
            ref_wq[t, reg_i] = _ref_weighted_quantile(raw[t][m3d[reg_i]], w_2d[m3d[reg_i]], 0.9)
    np.testing.assert_allclose(
        r.regional_quantile(raw, lon, lat, weights="cos_lat", q=0.9),
        ref_wq,
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )

    # 3. xarray DataArray, Dataset, f32, and lazy Dask DataArray
    da_xr = xr.DataArray(
        raw, dims=("time", "lat", "lon"), coords={"time": [0, 1, 2], "lat": lat, "lon": lon}, name="tas"
    )
    ds_xr = xr.Dataset({"tas": da_xr, "tas_f32": da_xr.astype(np.float32)})
    ds_std = r.regional_std(ds_xr, ddof=1)
    np.testing.assert_allclose(
        ds_std["tas"].values, r.regional_std(raw, lon, lat, ddof=1), rtol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        ds_std["tas_f32"].values, r.regional_std(raw, lon, lat, ddof=1), rtol=1e-5, equal_nan=True
    )
    np.testing.assert_allclose(
        r.regional_quantile(da_xr, 0.5).values,
        r.regional_quantile(raw, lon, lat, q=0.5),
        rtol=1e-12,
        equal_nan=True,
    )

    da_dask = da_xr.chunk({"time": 1, "lat": 3, "lon": 4})
    for lazy_res, eager_res in [
        (r.regional_min(da_dask), r.regional_min(da_xr)),
        (r.regional_max(da_dask), r.regional_max(da_xr)),
        (r.regional_std(da_dask, ddof=1), r.regional_std(da_xr, ddof=1)),
        (r.regional_var(da_dask, ddof=0), r.regional_var(da_xr, ddof=0)),
        (r.regional_quantile(da_dask, q=0.9), r.regional_quantile(da_xr, q=0.9)),
    ]:
        assert hasattr(lazy_res.data, "dask")
        np.testing.assert_allclose(
            lazy_res.compute().values, eager_res.values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    with pytest.raises(ValueError, match="quantile"):
        r.regional_quantile(raw, lon, lat, q=1.5)


# ---------------------------------------------------------------------------
# Issue #8: Native f64 mask_3D_frac & Curvilinear Quad-Cell Fractional Overlap
# ---------------------------------------------------------------------------


def test_native_f64_rectilinear_and_curvilinear_frac() -> None:
    """Verify native f64 rectilinear frac (<1e-14 conservation) and curvilinear quad-cell frac."""
    # 4 abutting quadrants covering [0, 20] x [0, 20]
    quads = rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(10.0, 0.0, 20.0, 10.0),
            _box(0.0, 10.0, 10.0, 20.0),
            _box(10.0, 10.0, 20.0, 20.0),
        ],
        numbers=[0, 1, 2, 3],
    )
    lon = np.linspace(1.0, 19.0, 13)
    lat = np.linspace(1.0, 19.0, 11)

    for mode in ("planar", "spherical"):
        f64 = quads.mask_3D_frac(lon, lat, area_mode=mode, dtype="float64", drop=False, as_numpy=True)
        assert f64.dtype == np.float64
        # Sum across 4 abutting boxes in interior cells must conserve 1.0 to < 1e-14
        np.testing.assert_allclose(np.sum(f64[:, 1:-1, 1:-1], axis=0), 1.0, rtol=0.0, atol=1e-14)
        f64_drop = quads.mask_3D_frac(lon, lat, area_mode=mode, dtype="float64", drop=True, as_numpy=True)
        np.testing.assert_array_equal(f64_drop, f64)

    # Curvilinear rotated/warped quad grid with explicit bounds and auto-inferred bounds
    ny, nx = 8, 10
    u = np.linspace(2.0, 18.0, nx + 1)
    v = np.linspace(2.0, 18.0, ny + 1)
    uu, vv = np.meshgrid(u, v)
    # Mild smooth shear so quads remain strictly inside [0, 20] x [0, 20]
    lon_b = uu + 0.08 * (vv - 10.0)
    lat_b = vv - 0.06 * (uu - 10.0)
    lon_c = 0.25 * (lon_b[:-1, :-1] + lon_b[:-1, 1:] + lon_b[1:, :-1] + lon_b[1:, 1:])
    lat_c = 0.25 * (lat_b[:-1, :-1] + lat_b[:-1, 1:] + lat_b[1:, :-1] + lat_b[1:, 1:])

    for mode in ("planar", "spherical"):
        cf64 = quads.mask_3D_frac(
            lon_c, lat_c, lon_b=lon_b, lat_b=lat_b, area_mode=mode, dtype="float64", drop=False, as_numpy=True
        )
        assert cf64.dtype == np.float64
        assert cf64.shape == (4, ny, nx)
        np.testing.assert_allclose(np.sum(cf64, axis=0), 1.0, rtol=0.0, atol=1e-14)

        cf32 = quads.mask_3D_frac(
            lon_c, lat_c, lon_b=lon_b, lat_b=lat_b, area_mode=mode, dtype="float32", drop=True, as_numpy=True
        )
        assert cf32.dtype == np.float32
        np.testing.assert_allclose(cf32, cf64.astype(np.float32), atol=1e-6)

    # Auto-inferred bounds (lon_b=None, lat_b=None) on curvilinear grid
    cf_auto = quads.mask_3D_frac(lon_c, lat_c, area_mode="planar", dtype="float64", drop=False, as_numpy=True)
    assert cf_auto.shape == (4, ny, nx)
    np.testing.assert_allclose(np.sum(cf_auto[:, 1:-1, 1:-1], axis=0), 1.0, rtol=0.0, atol=1e-14)

    # Curvilinear fractional ReductionPlan (weights="area")
    field = np.ones((2, ny, nx), dtype=np.float64)
    plan_cf = quads.compile_reducer(lon_c, lat_c, weights="area")
    assert np.allclose(plan_cf.mean(field), 1.0, rtol=1e-12)
    assert np.allclose(quads.regional_mean(field, lon_c, lat_c, weights="area"), 1.0, rtol=1e-12)


# ---------------------------------------------------------------------------
# Issue #9: clip_by_region & compile_pack (GCJ-02 -> WGS-84, RMXR v2)
# ---------------------------------------------------------------------------


def test_clip_by_region_axes_and_cartopy_and_lazy_import() -> None:
    """Verify clip_by_region on Matplotlib Agg Axes & Cartopy GeoAxes and zero eager mpl/cartopy import."""
    code = (
        "import json, sys, regionmaskx; "
        "forbidden = ['xarray', 'pandas', 'geopandas', 'shapely', 'matplotlib', 'cartopy', 'dask']; "
        "print(json.dumps([m for m in forbidden if m in sys.modules]))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    region = rmx.Regions([_box(2.5, 2.5, 7.5, 7.5)], numbers=[1], names=["Box"], abbrevs=["BX"])

    fig, ax = plt.subplots(figsize=(3, 3), dpi=40)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    xe = np.linspace(0.0, 10.0, 21)
    ye = np.linspace(0.0, 10.0, 21)
    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    X, Y = np.meshgrid(xc, yc)
    Z = np.ones_like(X)

    im = rmx.clip_by_region(
        ax.imshow(Z, extent=(0.0, 10.0, 0.0, 10.0), origin="lower", cmap="Reds", vmin=0, vmax=1),
        region,
    )
    cf = rmx.clip_by_region(ax.contourf(X, Y, Z, levels=[0.5, 1.5], colors=["blue"]), region[1])
    qm = rmx.clip_by_region(ax.pcolormesh(xe, ye, Z, alpha=0.2), region)
    qv = rmx.clip_by_region(ax.quiver(X, Y, Z, Z), region)
    sc = rmx.clip_by_region(ax.scatter(X.ravel(), Y.ravel(), s=10), region)
    pc = PolyCollection([np.array([[0, 0], [10, 0], [10, 10], [0, 10]])], facecolor="green", alpha=0.2)
    ax.add_collection(pc)
    rmx.clip_by_region(pc, region)

    assert region._clip_path_cache is not None and ("raw", None) in region._clip_path_cache
    assert ("raw", 0) in region._clip_path_cache
    assert im.get_clip_path() is not None
    assert cf.get_clip_path() is not None
    assert qm.get_clip_path() is not None
    assert qv.get_clip_path() is not None
    assert sc.get_clip_path() is not None

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    # Corner pixel (outside [2.5, 7.5]^2) must stay pure white background
    assert tuple(rgba[4, 4]) == (255, 255, 255, 255)
    # Center pixel (inside [2.5, 7.5]^2) must be non-white
    assert tuple(rgba[60, 60]) != (255, 255, 255, 255)
    plt.close(fig)

    # Cartopy GeoAxes test
    ccrs = pytest.importorskip("cartopy.crs")
    fig2, gax = plt.subplots(
        subplot_kw={"projection": ccrs.LambertConformal(central_longitude=105.0, central_latitude=35.0)}
    )
    gax.set_extent([90.0, 120.0, 20.0, 45.0], crs=ccrs.PlateCarree())
    china_box = rmx.Regions([_box(100.0, 25.0, 115.0, 40.0)], numbers=[1], names=["CBox"], abbrevs=["CB"])
    glon = np.linspace(90.0, 120.0, 16)
    glat = np.linspace(20.0, 45.0, 14)
    GL, GP = np.meshgrid(glon, glat)
    GZ = np.ones_like(GL)
    g_cf = rmx.clip_by_region(gax.contourf(GL, GP, GZ, transform=ccrs.PlateCarree()), china_box)
    g_qm = rmx.clip_by_region(gax.pcolormesh(GL, GP, GZ, transform=ccrs.PlateCarree()), china_box)
    g_sc = rmx.clip_by_region(gax.scatter(GL.ravel(), GP.ravel(), transform=ccrs.PlateCarree()), china_box)
    assert (
        g_cf.get_clip_path() is not None
        and g_qm.get_clip_path() is not None
        and g_sc.get_clip_path() is not None
    )
    fig2.canvas.draw()
    plt.close(fig2)


def test_compile_pack_gcj02_adcode_roundtrip_and_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile synthetic GCJ-02 GeoJSON with adcode & duplicates -> RMXR v2 and reload via DATA_DIR & provider."""
    wgs_pts = [(116.0, 39.5), (116.8, 39.5), (116.8, 40.2), (116.0, 40.2), (116.0, 39.5)]
    gcj_ring1 = [list(rmx.wgs84_to_gcj02(x, y)) for x, y in wgs_pts]

    wgs_pts2 = [(125.0, 43.5), (125.8, 43.5), (125.8, 44.2), (125.0, 44.2), (125.0, 43.5)]
    gcj_ring2 = [list(rmx.wgs84_to_gcj02(x, y)) for x, y in wgs_pts2]

    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"adcode": 110105, "name": "朝阳区"},
                "geometry": {"type": "Polygon", "coordinates": [gcj_ring1]},
            },
            {
                "type": "Feature",
                # Intentionally duplicate adcode and duplicate name to verify disambiguation!
                "properties": {"adcode": 110105, "name": "朝阳区"},
                "geometry": {"type": "Polygon", "coordinates": [gcj_ring2]},
            },
        ],
    }
    src_geojson = tmp_path / "synthetic_gcj02.geojson"
    src_geojson.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")

    pack_path = tmp_path / "china.synthetic.rmx.zst"
    out_p = rmx.compile_pack(
        src_geojson,
        pack_path,
        dataset_id="china.synthetic",
        upstream_version="2025.1",
        gcj02_to_wgs84=True,
        number_col="adcode",
        name_col="name",
    )
    assert out_p == pack_path
    assert pack_path.read_bytes()[:6] == b"RMXR\x02\x00"

    # Load via REGIONMASKX_DATA_DIR dynamically after import
    monkeypatch.setenv("REGIONMASKX_DATA_DIR", str(tmp_path))
    loaded = getattr(rmx.defined_regions, "china.synthetic")
    assert len(loaded) == 2
    assert len(set(loaded.numbers)) == 2
    assert loaded[110105].name == "朝阳区"
    with pytest.raises(KeyError, match="Ambiguous region key"):
        _ = loaded["朝阳区"]

    # Verify WGS-84 coordinates recovered to < 1e-5 deg
    b0 = loaded[110105].bounds
    assert abs(b0[0] - 116.0) < 1e-5 and abs(b0[1] - 39.5) < 1e-5

    # Load via register_provider
    rmx.register_provider(
        "china_synthetic_prov",
        lambda: rmx.Regions.from_pack(pack_path, dataset_id="china.synthetic"),
    )
    prov_reg = rmx.defined_regions.china_synthetic_prov
    assert len(prov_reg) == 2

    # Also test compile_pack directly from a Regions object
    pack_from_reg = tmp_path / "from_regions.rmx.zst"
    rmx.compile_pack(prov_reg, pack_from_reg, dataset_id="china.from_reg")
    reloaded = rmx.Regions.from_pack(pack_from_reg, dataset_id="china.from_reg")
    assert reloaded.numbers == prov_reg.numbers


# ---------------------------------------------------------------------------
# Issue #11: HEALPix, UGRID/ICON/MPAS, Radian Auto-Convert, NaN & N-D Swath, Unstructured Dask
# ---------------------------------------------------------------------------


def test_icon_mpas_ugrid_radian_nan_and_nd_swath() -> None:
    """Verify ICON/MPAS/UGRID auto-detection, radian conversion, NaN-safe coords, and N-D swaths."""
    xr = pytest.importorskip("xarray")

    r = rmx.Regions([_box(0.0, 0.0, 20.0, 20.0)], numbers=[7], names=["Zone"], abbrevs=["ZN"])

    # 1. ICON (clon/clat in radians) -> automatic conversion + single warning
    clon_deg = np.array([5.0, 25.0, 10.0], dtype=np.float64)
    clat_deg = np.array([5.0, 5.0, np.nan], dtype=np.float64)
    icon_da = xr.DataArray(
        np.array([[10.0, 20.0, 30.0]], dtype=np.float64),
        dims=("time", "ncells"),
        coords={
            "time": [0],
            "clon": ("ncells", np.deg2rad(clon_deg), {"units": "radian"}),
            "clat": ("ncells", np.deg2rad(clat_deg), {"units": "radian"}),
        },
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m_icon = r.mask(icon_da)
    assert any("radian" in str(w.message).lower() for w in rec)
    assert list(m_icon.values) == [7, -1, -1]
    assert np.allclose(r.regional_mean(icon_da).values, [[10.0]])

    # 2. MPAS (lonCell/latCell) & UGRID (face_lon/face_lat)
    mpas_da = xr.DataArray(
        np.array([1.0, 2.0]),
        dims=("nCells",),
        coords={"lonCell": ("nCells", [10.0, 35.0]), "latCell": ("nCells", [10.0, 10.0])},
    )
    assert list(r.mask(mpas_da).values) == [7, -1]

    ugrid_da = xr.DataArray(
        np.array([4.0, 8.0]),
        dims=("n_face",),
        coords={"face_lon": ("n_face", [10.0, 35.0]), "face_lat": ("n_face", [10.0, 10.0])},
    )
    assert list(r.mask(ugrid_da).values) == [7, -1]

    # 3. Curvilinear and 1D rectilinear NaN coordinates mask cleanly; Inf still raises
    lon2d, lat2d = np.meshgrid([5.0, 25.0], [5.0, 10.0])
    lon2d = lon2d.copy()
    lon2d[1, 0] = np.nan
    m_curv = r.mask(lon2d, lat2d, as_numpy=True)
    assert m_curv[0, 0] == 7 and m_curv[1, 0] == -1 and m_curv[0, 1] == -1
    m_curv_3d = r.mask_3D(lon2d, lat2d, drop=False, as_numpy=True)
    assert bool(m_curv_3d[0, 0, 0]) is True and bool(m_curv_3d[0, 1, 0]) is False

    m_rect_nan = r.mask(np.array([5.0, np.nan]), np.array([5.0, 10.0]), as_numpy=True)
    assert m_rect_nan.shape == (2, 2)
    assert m_rect_nan[0, 0] == 7 and m_rect_nan[0, 1] == -1 and m_rect_nan[1, 1] == -1

    with pytest.raises(ValueError, match="Inf"):
        r.mask(np.array([5.0, np.inf]), np.array([5.0, 10.0]))

    # 4. N-D (orbit, scan, pixel) swath coordinates (NumPy, xarray, and Dask)
    lon_3d = np.full((2, 3, 4), 10.0, dtype=np.float64)
    lat_3d = np.full((2, 3, 4), 10.0, dtype=np.float64)
    lon_3d[1, :, :] = 40.0
    lat_3d[0, 2, 3] = np.nan

    m_nd = r.mask(lon_3d, lat_3d, as_numpy=True)
    assert m_nd.shape == (2, 3, 4)
    assert m_nd[0, 0, 0] == 7 and m_nd[0, 2, 3] == -1 and m_nd[1, 0, 0] == -1

    m3d_nd = r.mask_3D(lon_3d, lat_3d, drop=True, as_numpy=True)
    assert m3d_nd.shape == (1, 2, 3, 4)
    assert bool(m3d_nd[0, 0, 0, 0]) is True and bool(m3d_nd[0, 0, 2, 3]) is False

    swath_vals = np.arange(48, dtype=np.float64).reshape(2, 2, 3, 4)
    swath_da = xr.DataArray(
        swath_vals,
        dims=("time", "orbit", "scan", "pixel"),
        coords={
            "time": [0, 1],
            "lon": (("orbit", "scan", "pixel"), lon_3d),
            "lat": (("orbit", "scan", "pixel"), lat_3d),
        },
    )
    eager_swath = r.regional_mean(swath_da)
    lazy_swath = r.regional_mean(swath_da.chunk({"time": 1, "orbit": 1, "scan": 2, "pixel": 2}))
    assert hasattr(lazy_swath.data, "dask")
    np.testing.assert_allclose(lazy_swath.compute().values, eager_swath.values, rtol=1e-12)


def test_native_healpix_and_unstructured_dask_masking() -> None:
    """Verify native HEALPix centers, mask_healpix, xdggs/CF auto-detection, and Dask cell-chunk masking."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("dask.array")

    ar6 = rmx.defined_regions.ar6.land
    nside = 16  # 12 * 256 = 3072 pixels

    for nest in (True, False):
        lon_c, lat_c = rmx.healpix_centers(nside, nest=nest)
        assert lon_c.shape == (12 * nside * nside,)
        assert lat_c.shape == (12 * nside * nside,)

        hp_2d = ar6.mask_healpix(nside, nest=nest)
        unstr_2d = ar6.mask(lon_c, lat_c, unstructured=True, as_numpy=True)
        np.testing.assert_array_equal(hp_2d, unstr_2d)

        # Subset cell_ids parity
        sub_ids = np.arange(100, 700, 3, dtype=np.uint64)
        slon, slat = rmx.healpix_centers(nside, nest=nest, cell_ids=sub_ids)
        np.testing.assert_array_equal(
            ar6.mask_healpix(nside, nest=nest, cell_ids=sub_ids),
            ar6.mask(slon, slat, unstructured=True, as_numpy=True),
        )

    # Pure-index HEALPix xarray auto-detection (CF crs + xdggs cell_ids)
    sub_ids = np.arange(0, 12 * nside * nside, 2, dtype=np.uint64)
    hp_da = xr.DataArray(
        np.ones((2, sub_ids.size), dtype=np.float64),
        dims=("time", "cell"),
        coords={
            "time": [0, 1],
            "cell_ids": ("cell", sub_ids, {"nside": nside, "indexing_scheme": "nested"}),
            "crs": (
                (),
                0,
                {"grid_mapping_name": "healpix", "healpix_nside": nside, "healpix_order": "nested"},
            ),
        },
    )
    hp_xr_mask = ar6.mask(hp_da)
    np.testing.assert_array_equal(hp_xr_mask.values, ar6.mask_healpix(nside, nest=True, cell_ids=sub_ids))

    hp_3d_drop = ar6.mask_3D(hp_da, drop=True)
    hp_3d_full = ar6.mask_3D(hp_da, drop=False)
    keep = np.any(hp_3d_full.values, axis=1)
    np.testing.assert_array_equal(hp_3d_drop.values, hp_3d_full.values[keep])

    # HEALPix regional reduction + lazy Dask HEALPix & unstructured masking
    hp_means = ar6.regional_mean(hp_da)
    assert hp_means.shape == (2, len(ar6))
    assert np.allclose(hp_means.values[np.isfinite(hp_means.values)], 1.0)

    hp_dask = hp_da.chunk({"time": 1, "cell": 256})
    hp_dask_2d = ar6.mask(hp_dask)
    hp_dask_3d = ar6.mask_3D(hp_dask, drop=False)
    assert hasattr(hp_dask_2d.data, "dask") and hasattr(hp_dask_3d.data, "dask")
    np.testing.assert_array_equal(hp_dask_2d.compute().values, hp_xr_mask.values)
    np.testing.assert_array_equal(hp_dask_3d.compute().values, hp_3d_full.values)

    # Unstructured Dask cell-chunk lazy masking
    lon_u, lat_u = rmx.healpix_centers(8, nest=True)
    unstr_da = xr.DataArray(
        np.zeros(lon_u.size, dtype=np.float64),
        dims=("cell",),
        coords={"lon": ("cell", lon_u), "lat": ("cell", lat_u)},
    ).chunk({"cell": 128})
    unstr_lazy_2d = ar6.mask(unstr_da, unstructured=True)
    unstr_lazy_3d = ar6.mask_3D(unstr_da, unstructured=True, drop=False)
    assert hasattr(unstr_lazy_2d.data, "dask") and hasattr(unstr_lazy_3d.data, "dask")
    np.testing.assert_array_equal(
        unstr_lazy_2d.compute().values, ar6.mask(lon_u, lat_u, unstructured=True, as_numpy=True)
    )
    np.testing.assert_array_equal(
        unstr_lazy_3d.compute().values,
        ar6.mask_3D(lon_u, lat_u, unstructured=True, drop=False, as_numpy=True),
    )


# ---------------------------------------------------------------------------
# Wave A Perf Cleanups (#53): Curvilinear/Unstructured drop=True active parity
# ---------------------------------------------------------------------------


def test_curvilinear_and_unstructured_drop_true_active_parity() -> None:
    """Verify optimized active-only drop=True for curvilinear & unstructured matches drop=False sliced."""
    prudence = rmx.defined_regions.prudence
    lon1d = np.linspace(-12.0, 20.0, 17)
    lat1d = np.linspace(38.0, 62.0, 13)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)

    for ov in (False, True):
        full_c = prudence.mask_3D(lon2d, lat2d, drop=False, overlap=ov, as_numpy=True)
        drop_c = prudence.mask_3D(lon2d, lat2d, drop=True, overlap=ov, as_numpy=True)
        keep_c = np.any(full_c, axis=(1, 2))
        np.testing.assert_array_equal(drop_c, full_c[keep_c])

        full_u = prudence.mask_3D(
            lon2d.ravel(), lat2d.ravel(), unstructured=True, drop=False, overlap=ov, as_numpy=True
        )
        drop_u = prudence.mask_3D(
            lon2d.ravel(), lat2d.ravel(), unstructured=True, drop=True, overlap=ov, as_numpy=True
        )
        keep_u = np.any(full_u, axis=1)
        np.testing.assert_array_equal(drop_u, full_u[keep_u])


def test_dask_curvilinear_weights_area_and_lazy_dask_weights() -> None:
    """Verify curvilinear Dask weights='area' parity and zero eager compute of Dask weights."""
    da = pytest.importorskip("dask.array")
    xr = pytest.importorskip("xarray")

    regs = rmx.Regions(
        [_box(0.0, 0.0, 4.2, 4.2), _box(4.2, 0.0, 9.5, 9.5)],
        numbers=[1, 2],
        names=["Q1", "Q2"],
        abbrevs=["Q1", "Q2"],
    )
    x = np.linspace(0.5, 9.5, 10)
    y = np.linspace(0.5, 9.5, 10)
    lon2d, lat2d = np.meshgrid(x, y)
    # Mildly curved coordinates so grid stays genuine curvilinear
    lon2d = lon2d + 0.05 * np.sin(lat2d)
    lat2d = lat2d + 0.03 * np.cos(lon2d)

    rng = np.random.default_rng(7)
    data = rng.normal(loc=15.0, scale=4.0, size=(3, 10, 10)).astype(np.float64)
    xr_da = xr.DataArray(
        data,
        dims=("time", "y", "x"),
        coords={"time": [0, 1, 2], "lat": (("y", "x"), lat2d), "lon": (("y", "x"), lon2d)},
    )

    eager = regs.regional_mean(xr_da, weights="area")

    # Single spatial chunk (time-chunked) curvilinear weights="area"
    dask_t = xr_da.chunk({"time": 1})
    lazy_t = regs.regional_mean(dask_t, weights="area")
    assert hasattr(lazy_t.data, "dask")
    np.testing.assert_allclose(lazy_t.compute().values, eager.values, rtol=0.0, atol=1e-12)

    # Multi-spatial chunk curvilinear weights="area"
    dask_xy = xr_da.chunk({"time": 1, "y": 5, "x": 5})
    lazy_xy = regs.regional_mean(dask_xy, weights="area")
    assert hasattr(lazy_xy.data, "dask")
    np.testing.assert_allclose(lazy_xy.compute().values, eager.values, rtol=0.0, atol=1e-12)

    # Dataset sharing curvilinear fractional RS plan across multiple variables
    ds_xy = xr.Dataset({"a": dask_xy, "b": dask_xy * 2.0})
    ds_lazy = regs.regional_mean(ds_xy, weights="area")
    ds_comp = ds_lazy.compute()
    np.testing.assert_allclose(ds_comp["a"].values, eager.values, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ds_comp["b"].values, 2.0 * eager.values, rtol=0.0, atol=1e-12)

    # Ensure Dask-backed weights are NOT eagerly computed during graph construction
    w_calls = 0

    def _build_w(_blk: np.ndarray) -> np.ndarray:
        nonlocal w_calls
        w_calls += 1
        return np.full((10, 10), 2.5, dtype=np.float64)

    w_dask = xr.DataArray(
        da.map_blocks(
            _build_w,
            da.zeros((10, 10), chunks=(10, 10)),
            dtype=np.float64,
            meta=np.empty((0, 0), dtype=np.float64),
        ),
        dims=("y", "x"),
    )
    w_eager = np.full((10, 10), 2.5, dtype=np.float64)
    ref_w = regs.regional_mean(xr_da, weights=w_eager)
    ref_frac_w = regs.regional_mean(xr_da, weights=w_eager, fractional=True)

    lazy_single_w = regs.regional_mean(dask_t, weights=w_dask)
    assert w_calls == 0
    np.testing.assert_allclose(lazy_single_w.compute().values, ref_w.values, rtol=0.0, atol=1e-12)
    assert w_calls == 1

    lazy_frac_w = regs.regional_mean(dask_xy, weights=w_dask, fractional=True)
    assert w_calls == 1
    np.testing.assert_allclose(lazy_frac_w.compute().values, ref_frac_w.values, rtol=0.0, atol=1e-12)
    assert w_calls == 2
