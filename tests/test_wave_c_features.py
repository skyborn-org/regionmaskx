"""Wave C feature tests: _OneRegion API, ReductionPlan.from_mask_array, min_frac, index_coords, dtype='str', to_crs, compare_regions, label_offset, and new built-in datasets."""

from __future__ import annotations

import json
import subprocess
import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import regionmaskx as rmx  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def test_lazy_import_still_excludes_pyproj_and_heavy_deps() -> None:
    """Verify `import regionmaskx` never eagerly imports pyproj, xarray, matplotlib, etc."""
    code = (
        "import json, sys, regionmaskx; "
        "forbidden = ['xarray', 'pandas', 'geopandas', 'shapely', 'matplotlib', 'cartopy', 'dask', 'pyproj']; "
        "print(json.dumps([m for m in forbidden if m in sys.modules]))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_oneregion_direct_mask_reduce_plot_and_cache() -> None:
    """Verify _OneRegion direct masking, reductions, compile_reducer, plotting, and _regions_cache reuse."""
    regions = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[1, 2],
        names=["Alpha", "Beta"],
        abbrevs=["AL", "BT"],
    )
    one = regions["AL"]
    cached = one.to_regions()
    assert one.to_regions() is cached  # Zero repeated to_regions() builds

    lon = np.array([5.0, 15.0, 25.0], dtype=np.float64)
    lat = np.array([5.0, 8.0], dtype=np.float64)
    data = np.array(
        [
            [[2.0, 99.0, 10.0], [4.0, 99.0, 20.0]],
            [[6.0, 99.0, 30.0], [8.0, 99.0, 40.0]],
        ],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(one.mask(lon, lat), cached.mask(lon, lat))
    np.testing.assert_array_equal(one.mask_3D(lon, lat), cached.mask_3D(lon, lat))
    np.testing.assert_allclose(one.mask_3D_frac(lon, lat), cached.mask_3D_frac(lon, lat))

    np.testing.assert_allclose(one.regional_mean(data, lon, lat), [[3.0], [7.0]])
    np.testing.assert_allclose(one.regional_sum(data, lon, lat), [[6.0], [14.0]])
    np.testing.assert_array_equal(one.regional_count(data, lon, lat), [[2.0], [2.0]])
    np.testing.assert_allclose(one.regional_std(data, lon, lat, ddof=1), [[np.sqrt(2.0)], [np.sqrt(2.0)]])
    np.testing.assert_allclose(one.regional_var(data, lon, lat, ddof=1), [[2.0], [2.0]])
    np.testing.assert_allclose(one.regional_min(data, lon, lat), [[2.0], [6.0]])
    np.testing.assert_allclose(one.regional_max(data, lon, lat), [[4.0], [8.0]])
    np.testing.assert_allclose(one.regional_quantile(data, lon, lat, q=0.5), [[3.0], [7.0]])

    plan = one.compile_reducer(lon, lat, weights="cos_lat")
    np.testing.assert_allclose(plan.mean(data), cached.regional_mean(data, lon, lat, weights="cos_lat"))

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = one.plot_regions(label="abbrev")
    assert len(ax.collections) == 1
    assert len(ax.texts) == 1
    assert ax.texts[0].get_text() == "AL"
    plt.close(ax.figure)


def test_reduction_plan_from_mask_array_numpy_and_xarray() -> None:
    """Verify ReductionPlan.from_mask_array for 2D int, 1D int, 2D float, and 3D bool/frac masks."""
    xr = pytest.importorskip("xarray")

    lat = np.array([-30.0, 0.0, 30.0], dtype=np.float64)
    lon = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    mask_2d = np.array(
        [
            [10, 10, -99, 20],
            [10, -99, 20, 20],
            [-99, 20, 20, -99],
        ],
        dtype=np.int16,
    )
    rng = np.random.default_rng(7)
    data = rng.normal(size=(4, 3, 4)).astype(np.float64)
    data[1, 0, 1] = np.nan

    # 1. NumPy 2D int mask with custom fill_value and cos_lat weights
    plan_2d = rmx.ReductionPlan.from_mask_array(
        mask_2d,
        lat=lat,
        weights="cos_lat",
        region_numbers=[10, 20],
        names=["Ten", "Twenty"],
        abbrevs=["T10", "T20"],
        fill_value=-99,
    )
    assert plan_2d.n_regions == 2
    assert plan_2d.grid_shape == (3, 4)

    w_cos = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (3, 4))
    for r_idx, num in enumerate([10, 20]):
        sel = mask_2d == num
        for t in range(4):
            vals = data[t][sel]
            ws = w_cos[sel]
            fin = np.isfinite(vals)
            exp_mean = np.sum(vals[fin] * ws[fin]) / np.sum(ws[fin])
            exp_sum = np.sum(vals[fin] * ws[fin])
            np.testing.assert_allclose(plan_2d.mean(data)[t, r_idx], exp_mean, rtol=1e-12)
            np.testing.assert_allclose(plan_2d.sum(data)[t, r_idx], exp_sum, rtol=1e-12)
            assert plan_2d.count(data)[t, r_idx] == float(np.sum(fin))
            np.testing.assert_allclose(plan_2d.min(data)[t, r_idx], np.min(vals[fin]))
            np.testing.assert_allclose(plan_2d.max(data)[t, r_idx], np.max(vals[fin]))

    # Unweighted std/var/quantile parity
    plan_unw = rmx.ReductionPlan.from_mask_array(mask_2d, fill_value=-99)
    sel_10 = mask_2d == 10
    vals_0 = data[0][sel_10]
    np.testing.assert_allclose(plan_unw.std(data, ddof=1)[0, 0], np.std(vals_0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(plan_unw.var(data, ddof=1)[0, 0], np.var(vals_0, ddof=1), rtol=1e-12)
    np.testing.assert_allclose(plan_unw.quantile(data, q=0.75)[0, 0], np.quantile(vals_0, 0.75), rtol=1e-12)

    # 2. 2D float mask with NaN sentinel
    mask_f = np.where(mask_2d == -99, np.nan, mask_2d.astype(np.float64))
    plan_f = rmx.ReductionPlan.from_mask_array(mask_f, lat=lat, weights="cos_lat")
    np.testing.assert_allclose(plan_f.mean(data), plan_2d.mean(data), rtol=1e-12)

    # 3. 1D integer mask (unstructured)
    mask_1d = mask_2d.ravel()
    lat_1d = np.broadcast_to(lat[:, None], (3, 4)).ravel()
    plan_1d = rmx.ReductionPlan.from_mask_array(mask_1d, lat=lat_1d, weights="cos_lat", fill_value=-99)
    np.testing.assert_allclose(plan_1d.mean(data.reshape(4, 12)), plan_2d.mean(data), rtol=1e-12)

    # 4. xarray 3D boolean mask with overlapping regions and index_coords
    m3d_da = xr.DataArray(
        np.array(
            [
                [[True, True, False, False], [True, False, False, False], [False, False, False, False]],
                [[False, True, True, False], [False, True, True, False], [False, False, False, False]],
            ],
            dtype=bool,
        ),
        dims=("region", "lat", "lon"),
        coords={
            "region": ("region", np.array([1, 2])),
            "abbrevs": ("region", np.array(["R1", "R2"])),
            "names": ("region", np.array(["Region One", "Region Two"])),
            "lat": lat,
            "lon": lon,
        },
    )
    data_da = xr.DataArray(
        data,
        dims=("time", "lat", "lon"),
        coords={"time": [2000, 2001, 2002, 2003], "lat": lat, "lon": lon},
    )
    plan_3d = rmx.ReductionPlan.from_mask_array(m3d_da, weights="cos_lat")
    res_da = plan_3d.mean(data_da, index_coords=True)
    assert res_da.dims == ("time", "region")
    np.testing.assert_allclose(res_da.sel(abbrevs="R1").values, plan_2d.mean(data)[:, 0], rtol=1e-12)
    np.testing.assert_allclose(res_da.sel(names="Region One").values, plan_2d.mean(data)[:, 0], rtol=1e-12)

    # 5. 3D fractional mask
    frac_3d = np.array(
        [
            [[1.0, 0.5, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    plan_frac = rmx.ReductionPlan.from_mask_array(frac_3d)
    expected_frac_mean = (data[0, 0, 0] * 1.0 + data[0, 0, 1] * 0.5 + data[0, 1, 0] * 0.25) / 1.75
    np.testing.assert_allclose(plan_frac.mean(data)[0, 0], expected_frac_mean, rtol=1e-12)


def test_min_frac_threshold_2d_3d_sparse_curvilinear_and_dask() -> None:
    """Verify min_frac containment threshold across 2D, 3D, sparse, curvilinear, and Dask."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    # Cells centered at lon=[0.5, 1.5, 2.5], lat=[0.5] -> [0,1], [1,2], [2,3] x [0,1]
    # Polygon covers [0.0, 2.25] x [0.0, 1.0]:
    #   cell 0: frac = 1.00 (strictly contained)
    #   cell 1: frac = 1.00 (strictly contained)
    #   cell 2: frac = 0.25 (partially covered)
    poly = _box(0.0, 0.0, 2.25, 1.0)
    r = rmx.Regions([poly], numbers=[7], names=["Strip"], abbrevs=["ST"])
    lon = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    lat = np.array([0.5, 1.5], dtype=np.float64)

    # min_frac=1.0 -> strictly contained cells only (cols 0, 1)
    m3d_strict = r.mask_3D(lon, lat, min_frac=1.0, drop=False, as_numpy=True)
    np.testing.assert_array_equal(m3d_strict[0, 0, :], [True, True, False])
    np.testing.assert_array_equal(m3d_strict[0, 1, :], [False, False, False])

    m2d_strict = r.mask(lon, lat, min_frac=1.0, as_numpy=True)
    np.testing.assert_array_equal(m2d_strict[0, :], [7, 7, -1])

    # min_frac=0.5 with box [0.0, 1.6] -> cell 0 frac=1.0, cell 1 frac=0.6
    r2 = rmx.Regions([_box(0.0, 0.0, 1.6, 1.0)], numbers=[3], names=["Maj"], abbrevs=["MJ"])
    m3d_maj = r2.mask_3D(lon, lat, min_frac=0.5, drop=False, as_numpy=True)
    np.testing.assert_array_equal(m3d_maj[0, 0, :], [True, True, False])
    m3d_tight = r2.mask_3D(lon, lat, min_frac=0.75, drop=False, as_numpy=True)
    np.testing.assert_array_equal(m3d_tight[0, 0, :], [True, False, False])

    # min_frac=0.0 selects all > 0.0 touched cells (including cell 2 with frac=0.25)
    m3d_any = r.mask_3D(lon, lat, min_frac=0.0, drop=False, as_numpy=True)
    np.testing.assert_array_equal(m3d_any[0, 0, :], [True, True, True])

    # drop=True and sparse=True parity
    m3d_drop = r.mask_3D(lon, lat, min_frac=1.0, drop=True, as_numpy=True)
    np.testing.assert_array_equal(m3d_drop, m3d_strict)
    sp_mf = r.mask_3D(lon, lat, min_frac=1.0, sparse=True)
    np.testing.assert_array_equal(sp_mf.to_dense_bool(), m3d_strict)

    # Curvilinear min_frac
    lon2d, lat2d = np.meshgrid(lon, lat)
    np.testing.assert_array_equal(
        r.mask_3D(lon2d, lat2d, min_frac=1.0, drop=False, as_numpy=True), m3d_strict
    )
    np.testing.assert_array_equal(r.mask(lon2d, lat2d, min_frac=1.0, as_numpy=True), m2d_strict)

    # Dask DataArray min_frac
    arr_da = xr.DataArray(
        da.zeros((2, 3), chunks=(1, 2)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )
    d_m2d = r.mask(arr_da, min_frac=1.0)
    assert hasattr(d_m2d.data, "chunks")
    np.testing.assert_array_equal(d_m2d.compute().values, m2d_strict)

    d_m3d = r.mask_3D(arr_da, drop=False, min_frac=1.0)
    assert hasattr(d_m3d.data, "chunks")
    np.testing.assert_array_equal(d_m3d.compute().values, m3d_strict)

    # Validation checks
    for bad in (-0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_frac"):
            r.mask(lon, lat, min_frac=bad)
    with pytest.raises(TypeError, match="min_frac"):
        r.mask_3D(lon, lat, min_frac=True)  # type: ignore[arg-type]


def test_index_coords_and_dtype_str_mask() -> None:
    """Verify xarray index_coords (#480) and dtype='str' 2D/1D masks (#597)."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[1, 2],
        names=["East Asia", "China"],
        abbrevs=["EA", "CN"],
    )
    lon = np.array([5.0, 15.0, 25.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)
    grid_da = xr.DataArray(
        np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    m3d = r.mask_3D(grid_da, index_coords=True)
    np.testing.assert_array_equal(m3d.sel(abbrevs="EA").values, [[True, False, False], [False, False, False]])
    np.testing.assert_array_equal(
        m3d.sel(names="China").values, [[False, False, True], [False, False, False]]
    )

    mfrac = r.mask_3D_frac(grid_da, index_coords=True)
    assert float(mfrac.sel(abbrevs="EA").values[0, 0]) > 0.0

    rmean = r.regional_mean(grid_da, index_coords=True)
    np.testing.assert_allclose(rmean.sel(abbrevs="EA").values, 10.0)
    np.testing.assert_allclose(rmean.sel(names="China").values, 30.0)

    # Duplicate names safely skipped while unique abbrevs still indexed
    r_dup = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[1, 2],
        names=["SameName", "SameName"],
        abbrevs=["EA", "CN"],
    )
    m3d_dup = r_dup.mask_3D(grid_da, index_coords=True)
    assert "abbrevs" in m3d_dup.xindexes
    assert "names" not in m3d_dup.xindexes
    assert m3d_dup.sel(abbrevs="CN").values[0, 2]

    # dtype="str" and dtype=str with flag="abbrevs" / flag="names"
    m_str_abbrev = r.mask(lon, lat, dtype="str", flag="abbrevs", as_numpy=True)
    assert m_str_abbrev.dtype.kind == "U"
    np.testing.assert_array_equal(m_str_abbrev, [["EA", "", "CN"], ["", "", ""]])

    m_str_name = r.mask(grid_da, dtype=str, flag="names")
    assert isinstance(m_str_name, xr.DataArray)
    np.testing.assert_array_equal(m_str_name.values, [["East Asia", "", "China"], ["", "", ""]])

    # Dask dtype="str"
    d_grid = xr.DataArray(
        da.zeros((2, 3), chunks=(1, 2)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )
    d_str = r.mask(d_grid, dtype="str", flag="abbrevs")
    assert hasattr(d_str.data, "chunks")
    np.testing.assert_array_equal(d_str.compute().values, [["EA", "", "CN"], ["", "", ""]])


def test_to_crs_compare_regions_and_label_offset() -> None:
    """Verify Regions.to_crs (#264/#529), compare_regions (#356), and label_offset (#235)."""
    pyproj = pytest.importorskip("pyproj")

    r = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[1, 2],
        names=["West", "East"],
        abbrevs=["W", "E"],
        metadata={"tag": ["w", "e"]},
    )
    r_3857 = r.to_crs("EPSG:3857")
    assert r_3857.crs == "EPSG:3857"
    assert r_3857.numbers == [1, 2]
    assert r_3857.metadata == {"tag": ["w", "e"]}

    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    cx, cy = tr.transform(5.0, 5.0)
    ox, oy = tr.transform(15.0, 5.0)
    # Default wrap_lon=None automatically skips geographic wrapping on projected CRS
    m_proj = r_3857.mask(np.array([cx, ox]), np.array([cy]), as_numpy=True)
    np.testing.assert_array_equal(m_proj, [[1, -1]])

    # Fractional min_frac on projected CRS also works without latitude clamping
    m_proj_strict = r_3857.mask_3D(
        np.array([cx, ox]), np.array([cy - 10_000.0, cy, cy + 10_000.0]), min_frac=1.0, as_numpy=True
    )
    assert m_proj_strict.shape == (1, 3, 2)
    assert bool(m_proj_strict[0, 1, 0]) is True
    assert bool(m_proj_strict[0, 1, 1]) is False

    # Explicit wrap_lon=True with geographic grid still raises helpful CRS diagnostic
    with pytest.raises(ValueError, match="projected coordinate system"):
        r_3857.mask(np.linspace(-180, 180, 5), np.linspace(-90, 90, 5), wrap_lon=True)

    # compare_regions
    lon = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)
    cmp_same = rmx.compare_regions(r, r, lon, lat)
    assert cmp_same["only_in_left"] == []
    assert cmp_same["only_in_right"] == []
    assert cmp_same["common_keys"] == ["W", "E"]
    assert cmp_same["changed_cells"] == 0
    assert cmp_same["per_region_iou"] == {"W": 1.0, "E": 1.0}
    assert cmp_same["per_region_diff_cells"] == {"W": 0, "E": 0}

    r_mod = rmx.Regions(
        [_box(0.0, 0.0, 20.0, 10.0), _box(30.0, 0.0, 40.0, 10.0)],
        numbers=[1, 3],
        names=["West", "FarEast"],
        abbrevs=["W", "FE"],
    )
    cmp_diff = rmx.compare_regions(r, r_mod, lon, lat)
    assert cmp_diff["only_in_left"] == ["E"]
    assert cmp_diff["only_in_right"] == ["FE"]
    assert cmp_diff["common_keys"] == ["W"]
    assert cmp_diff["per_region_diff_cells"]["W"] == 1  # (lon=15, lat=5) added to W
    assert cmp_diff["per_region_iou"]["W"] == pytest.approx(0.5)
    assert cmp_diff["changed_cells"] == 3  # (15,5) in W, (25,5) in E, (35,5) in FE

    # label_offset tuple and dict
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax_t = r.plot_regions(label="abbrev", label_offset=(1.5, -2.0))
    for (cx0, cy0), txt in zip(r.centroids, ax_t.texts):
        pos = txt.get_position()
        assert pos[0] == pytest.approx(cx0 + 1.5)
        assert pos[1] == pytest.approx(cy0 - 2.0)
    plt.close(ax_t.figure)

    ax_d = r.plot_regions(label="abbrev", label_offset={"W": (2.0, 3.0)})
    assert ax_d.texts[0].get_position() == pytest.approx((r.centroids[0][0] + 2.0, r.centroids[0][1] + 3.0))
    assert ax_d.texts[1].get_position() == pytest.approx(r.centroids[1])
    plt.close(ax_d.figure)


def test_new_wave_c_defined_regions() -> None:
    """Verify defined_regions.climate_indices, continents, and htap on -180..180 and 0..360 grids."""
    ci = rmx.defined_regions.climate_indices
    assert len(ci) == 11
    assert ci.overlap is True
    assert ci["NINO34"].abbrev == "NINO34"
    assert ci["PDO"].abbrev == "PDO"

    # Nino 4 spans [160..210], PDO spans [110..260] -> works on both conventions
    lon_180 = np.array([-165.0, 170.0, -140.0], dtype=np.float64)
    lon_360 = np.array([195.0, 170.0, 220.0], dtype=np.float64)
    lat_eq = np.array([0.0, 40.0], dtype=np.float64)
    m_180 = ci.mask_3D(lon_180, lat_eq, drop=False, as_numpy=True)
    m_360 = ci.mask_3D(lon_360, lat_eq, drop=False, as_numpy=True)
    np.testing.assert_array_equal(m_180, m_360)
    # (-165, 0) / (195, 0) hits both NINO34 and NINO4
    nino34_idx = ci.abbrevs.index("NINO34")
    nino4_idx = ci.abbrevs.index("NINO4")
    pdo_idx = ci.abbrevs.index("PDO")
    assert m_180[nino34_idx, 0, 0] and m_180[nino4_idx, 0, 0]
    assert m_180[pdo_idx, 1, 0]

    cont = rmx.defined_regions.continents
    assert len(cont) == 7
    assert cont.overlap is False
    assert set(cont.abbrevs) == {"AF", "AN", "AS", "EU", "NA", "OC", "SA"}
    # South Pole (-90) must be Antarctica ("AN")
    m_pole = cont.mask(np.array([0.0, 116.4]), np.array([-90.0, 40.0]), dtype="str", as_numpy=True)
    assert m_pole[0, 0] == "AN"
    assert m_pole[1, 1] == "AS"

    htap = rmx.defined_regions.htap
    assert len(htap) == 15
    assert htap.overlap is False
    assert htap["EAS"].abbrev == "EAS"
    # North Pole (+90) -> ARC, South Pole (-90) -> ANT
    m_htap = htap.mask(np.array([0.0, 115.0]), np.array([-90.0, 90.0]), dtype="str", as_numpy=True)
    assert m_htap[0, 0] == "ANT"
    assert m_htap[1, 0] == "ARC"
