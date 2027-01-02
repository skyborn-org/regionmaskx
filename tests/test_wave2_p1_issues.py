"""Wave 2 tests covering all P1 issues: #25, #26, #27, #28, #34, #35, #36."""

from __future__ import annotations

import builtins
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from regionmaskx import (
    Regions,
    defined_regions,
    flatten_3D_mask,
    from_geopandas,
    mask_3D_geopandas,
    mask_geopandas,
    set_options,
    wgs84_to_gcj02,
)


def _two_box_regions() -> Regions:
    box_a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    box_b = np.array([[10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0], [10.0, 0.0]])
    return Regions(
        [box_a, box_b],
        numbers=[1, 2],
        names=["Alpha", "Beta"],
        abbrevs=["ALP", "BET"],
        iso_a3s=["AAA", "BBB"],
        metadata={"macro": ["West", "East"], "tier": [10, 20]},
        name="two_boxes",
        overlap=False,
    )


def test_mask_2d_naming_compat_issue_35() -> None:
    """#35: Regions.mask(..., name='region') & set_options(mask_2d_name=...) work across grids and Dask."""
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask.array")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 12.5, 17.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    da = xr.DataArray(
        np.ones((lat.size, lon.size), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    assert regs.mask(da).name == "mask"
    assert regs.mask(da, name="region").name == "region"
    assert regs[1].mask(da, name="region").name == "region"
    assert flatten_3D_mask(regs.mask_3D(da)).name == "mask"

    with set_options(mask_2d_name="region"):
        assert regs.mask(da).name == "region"
        assert regs.mask(da, name="custom_mask").name == "custom_mask"
        assert flatten_3D_mask(regs.mask_3D(da)).name == "region"

        # Curvilinear, unstructured, HEALPix, Dask, and mask_geopandas
        lon2d, lat2d = np.meshgrid(lon, lat)
        da_curv = xr.DataArray(
            np.ones((2, 4)),
            dims=("y", "x"),
            coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)},
        )
        assert regs.mask(da_curv).name == "region"

        da_unstr = xr.DataArray(
            np.ones(4),
            dims=("cell",),
            coords={"lon": ("cell", lon[:4]), "lat": ("cell", np.array([2.5, 2.5, 7.5, 7.5]))},
        )
        assert regs.mask(da_unstr).name == "region"

        da_hp = xr.DataArray(
            np.zeros(12 * 4 * 4, dtype=np.float64),
            dims=("cell",),
            attrs={"grid_mapping_name": "healpix", "healpix_nside": 4, "healpix_order": "nested"},
        )
        assert regs.mask(da_hp).name == "region"
        assert regs.mask_healpix(4, as_numpy=False).name == "region"

        da_dask = da.chunk({"lat": 1, "lon": 2})
        lazy_m = regs.mask(da_dask)
        assert dask.is_dask_collection(lazy_m.data)
        assert lazy_m.name == "region"

        gdf = gpd.GeoDataFrame(
            {"geometry": [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])]},
            crs="EPSG:4326",
        )
        assert mask_geopandas(gdf, da).name == "region"

    assert regs.mask(da).name == "mask"
    with pytest.raises(ValueError):
        set_options(mask_2d_name="")


def test_geodataframe_crs_reprojection_and_include_metadata_issue_27() -> None:
    """#27: auto_reproject/target_crs on from_geodataframe() & include_metadata coords on reductions."""
    xr = pytest.importorskip("xarray")
    gpd = pytest.importorskip("geopandas")
    dask = pytest.importorskip("dask")
    from shapely.geometry import box

    # Build a GeoDataFrame in Web Mercator EPSG:3857 covering lon [0, 10] x lat [0, 10] in WGS84
    gdf_wgs = gpd.GeoDataFrame(
        {
            "num": [1, 2],
            "name": ["ZoneA", "ZoneB"],
            "abbr": ["ZA", "ZB"],
            "basin_group": ["North", "South"],
            "area_rank": [101, 202],
            "geometry": [box(0.0, 0.0, 10.0, 10.0), box(10.0, 0.0, 20.0, 10.0)],
        },
        crs="EPSG:4326",
    )
    gdf_3857 = gdf_wgs.to_crs("EPSG:3857")

    with pytest.warns(UserWarning, match="projected CRS"):
        regs_proj = Regions.from_geodataframe(
            gdf_3857, numbers="num", names="name", abbrevs="abbr", overlap=False
        )
    assert "3857" in (regs_proj.crs or "")

    regs_reproj = from_geopandas(
        gdf_3857,
        numbers="num",
        names="name",
        abbrevs="abbr",
        overlap=False,
        auto_reproject=True,
    )
    assert regs_reproj.crs == "EPSG:4326"
    b = regs_reproj.bounds_global
    assert -0.1 < b[0] < 0.1 and 19.9 < b[2] < 20.1

    regs_custom = Regions.from_geodataframe(
        gdf_3857, numbers="num", names=None, abbrevs=None, target_crs="EPSG:4326", overlap=False
    )
    assert regs_custom.crs == "EPSG:4326"

    lon = np.array([2.5, 7.5, 12.5, 17.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    da = xr.DataArray(
        np.array([[1.0, 3.0, 5.0, 7.0], [2.0, 4.0, 6.0, 8.0]], dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="tas",
    )

    out_all = regs_reproj.regional_mean(da, include_metadata=True)
    assert "basin_group" in out_all.coords
    assert "area_rank" in out_all.coords
    assert list(out_all.coords["basin_group"].values) == ["North", "South"]

    out_sel = regs_reproj.regional_mean(da, include_metadata=["area_rank"])
    assert "area_rank" in out_sel.coords
    assert "basin_group" not in out_sel.coords

    plan = regs_reproj.compile_reducer(da)
    ds_stats = regs_reproj.regional_stats(da, stats=("mean", "count"), include_metadata=["basin_group"])
    assert list(ds_stats.coords["basin_group"].values) == ["North", "South"]
    gb_mean = regs_reproj.groupby(da, include_metadata=["basin_group"]).mean()
    assert list(gb_mean.coords["basin_group"].values) == ["North", "South"]
    assert np.allclose(plan.mean(da, include_metadata=True).values, out_all.values)

    da_dask = da.chunk({"lat": 1, "lon": 2})
    lazy = regs_reproj.regional_mean(da_dask, include_metadata=["basin_group"])
    assert dask.is_dask_collection(lazy.data)
    assert list(lazy.coords["basin_group"].values) == ["North", "South"]

    with pytest.raises(KeyError):
        regs_reproj.regional_mean(da, include_metadata=["nonexistent_col"])


def test_regions_merge_and_dissolve_issue_28(monkeypatch: pytest.MonkeyPatch) -> None:
    """#28: Regions.merge() and Regions.dissolve() aggregate polygons with and without Shapely."""
    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 12.5, 17.5, 25.0], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)

    merged = regs.merge(["ALP", "BET"], number=10, name="Combined", abbrev="CMB")
    assert len(merged) == 1
    assert merged.numbers == [10]
    assert merged.abbrevs == ["CMB"]
    assert merged.names == ["Combined"]
    m = merged.mask(lon, lat)
    expected = np.array([[10, 10, 10, 10, -1], [10, 10, 10, 10, -1]], dtype=np.int16)
    assert np.array_equal(m, expected)

    # Dissolve AR6 macro groups via mapping (defaults to unmapped="drop")
    ar6 = defined_regions.ar6.land
    partial_map = {
        "WNA": "NorthAmerica",
        "CNA": "NorthAmerica",
        "ENA": "NorthAmerica",
        "EAS": "EastSouthAsia",
        "SAS": "EastSouthAsia",
    }
    macro = ar6.dissolve(partial_map)
    assert len(macro) == 2
    assert set(macro.names) == {"NorthAmerica", "EastSouthAsia"}

    macro_keep = ar6.dissolve(partial_map, unmapped="keep")
    assert len(macro_keep) == len(ar6) - 5 + 2
    with pytest.raises(KeyError):
        ar6.dissolve(partial_map, unmapped="raise")
    with pytest.raises(ValueError):
        ar6.dissolve({"NONEXISTENT": "X"})

    # Dissolve by metadata column, callable, and sequence
    by_col = regs.dissolve("macro")
    assert len(by_col) == 2
    by_fn = regs.dissolve(lambda r: "ALL")
    assert len(by_fn) == 1
    assert np.array_equal(by_fn.mask(lon, lat) >= 0, expected >= 0)

    # Verify pure-Rust MultiPolygon fallback works even if shapely import raises ImportError
    real_import = builtins.__import__

    def _block_shapely(name: str, *args: object, **kwargs: object) -> object:
        if name.startswith("shapely"):
            raise ImportError("blocked for fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_shapely)
    fallback_merged = regs.merge([1, 2], number=5, abbrev="FB")
    assert np.array_equal(fallback_merged.mask(lon, lat), np.where(expected == 10, 5, -1))


def test_explicit_1d_bounds_and_cf_autodetect_issue_26() -> None:
    """#26: Explicit 1D bounds (n+1) / (n, 2) and CF bounds auto-detection across fractional APIs."""
    xr = pytest.importorskip("xarray")
    box_a = np.array([[2.0, 10.0], [8.0, 10.0], [8.0, 20.0], [2.0, 20.0], [2.0, 10.0]])
    regs = Regions([box_a], numbers=[1], names=["Target"], abbrevs=["TGT"], overlap=False)

    lon = np.array([1.0, 5.0, 9.0], dtype=np.float64)
    lat = np.array([12.0, 18.0], dtype=np.float64)
    lon_b_n1 = np.array([0.0, 3.0, 10.0, 12.0], dtype=np.float64)
    lat_b_n1 = np.array([8.0, 16.0, 24.0], dtype=np.float64)
    lon_b_n2 = np.column_stack((lon_b_n1[:-1], lon_b_n1[1:]))
    lat_b_n2 = np.column_stack((lat_b_n1[:-1], lat_b_n1[1:]))

    frac_n1 = regs.mask_3D_frac(lon, lat, lon_b=lon_b_n1, lat_b=lat_b_n1, area_mode="planar", dtype="float64")
    frac_n2 = regs.mask_3D_frac(lon, lat, lon_b=lon_b_n2, lat_b=lat_b_n2, area_mode="planar", dtype="float64")
    frac_bounds_only = regs.mask_3D_frac(lon_b=lon_b_n1, lat_b=lat_b_n1, area_mode="planar", dtype="float64")
    assert np.isclose(frac_n1[0, 0, 0], 0.25)
    assert np.isclose(frac_n1[0, 0, 1], 30.0 / 56.0)
    assert np.allclose(frac_n1, frac_n2)
    assert np.allclose(frac_n1, frac_bounds_only)

    sp = regs.mask_3D_frac(lon, lat, lon_b=lon_b_n1, lat_b=lat_b_n1, area_mode="planar", sparse=True)
    assert np.allclose(sp.to_dense_frac(), frac_n1.astype(np.float32), atol=1e-6)

    # ReductionPlan & regional_mean / regional_stats / groupby honor explicit 1D bounds
    data = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float64)
    expected_mean = float(np.sum(frac_n1[0] * data) / np.sum(frac_n1[0]))
    plan = regs.compile_reducer(lon, lat, lon_b=lon_b_n1, lat_b=lat_b_n1, fractional=True, area_mode="planar")
    assert np.isclose(plan.mean(data)[0], expected_mean)
    assert np.isclose(
        regs.regional_mean(
            data, lon, lat, lon_b=lon_b_n1, lat_b=lat_b_n1, fractional=True, area_mode="planar"
        )[0],
        expected_mean,
    )
    assert np.isclose(
        regs.groupby(
            data, lon, lat, lon_b=lon_b_n1, lat_b=lat_b_n1, fractional=True, area_mode="planar"
        ).mean()[0],
        expected_mean,
    )

    # CF `bounds` auto-detection on xarray Dataset & DataArray
    ds = xr.Dataset(
        data_vars={
            "tas": (("lat", "lon"), data),
            "lon_bnds": (("lon", "bnds"), lon_b_n2),
            "lat_bnds": (("lat", "bnds"), lat_b_n2),
        },
        coords={
            "lon": ("lon", lon, {"bounds": "lon_bnds", "units": "degrees_east"}),
            "lat": ("lat", lat, {"bounds": "lat_bnds", "units": "degrees_north"}),
        },
    )
    ds_res = regs.regional_mean(ds, fractional=True, area_mode="planar")
    assert np.isclose(ds_res["tas"].values[0], expected_mean)

    ds_coords = xr.Dataset(
        data_vars={"tas": (("lat", "lon"), data)},
        coords={
            "lon": ("lon", lon, {"bounds": "lon_bnds"}),
            "lat": ("lat", lat, {"bounds": "lat_bnds"}),
            "lon_bnds": (("lon", "bnds"), lon_b_n2),
            "lat_bnds": (("lat", "bnds"), lat_b_n2),
        },
    )
    assert np.isclose(
        regs.mask_3D_frac(ds_coords, area_mode="planar", dtype="float64").values[0, 0, 1],
        30.0 / 56.0,
    )
    assert np.isclose(
        regs.regional_mean(ds_coords, fractional=True, area_mode="planar")["tas"].values[0],
        expected_mean,
    )


def test_categorical_value_counts_and_majority_issue_25() -> None:
    """#25: regional_value_counts & regional_majority across NumPy, MaskedArray, xarray, and GroupBy."""
    xr = pytest.importorskip("xarray")
    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 12.5, 17.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)

    # Region 1 (Alpha): [10, 10; 20, -999] with weights [1, 2; 3, 1] -> 10: 3.0, 20: 3.0 -> tie-break 10
    # Region 2 (Beta): [5, 5; 6, 5] with weights [1, 1; 1, 1] -> 5: 3.0, 6: 1.0 -> majority 5
    cats = np.array(
        [
            [[10, 10, 5, 5], [20, -999, 6, 5]],
            [[-999, -999, 8, 8], [-999, -999, 8, 9]],
        ],
        dtype=np.int32,
    )
    weights = np.array([[1.0, 2.0, 1.0, 1.0], [3.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    da = xr.DataArray(
        cats,
        dims=("time", "lat", "lon"),
        coords={"time": [2000, 2001], "lat": lat, "lon": lon},
        name="lulc",
    )

    vc_raw = regs.regional_value_counts(da, weights=weights, nodata=-999, include_metadata=["macro"])
    assert vc_raw.shape == (2, 2)
    assert vc_raw.values[0, 0] == {10: 3.0, 20: 3.0}
    assert vc_raw.values[0, 1] == {5: 3.0, 6: 1.0}
    assert vc_raw.values[1, 0] == {}
    assert list(vc_raw.coords["macro"].values) == ["West", "East"]

    vc_norm = regs.regional_value_counts(da, weights=weights, nodata=-999, normalize=True)
    assert vc_norm.values[0, 0] == pytest.approx({10: 0.5, 20: 0.5})
    assert vc_norm.values[0, 1] == pytest.approx({5: 0.75, 6: 0.25})

    maj = regs.regional_majority(da, weights=weights, nodata=-999)
    assert maj.values[0, 0] == 10.0
    assert maj.values[0, 1] == 5.0
    assert np.isnan(maj.values[1, 0])
    assert maj.values[1, 1] == 8.0

    # min_valid_frac gate
    maj_strict = regs.regional_majority(da, weights=weights, nodata=-999, min_valid_frac=0.9)
    assert np.isnan(maj_strict.values[0, 0])  # 6/7 < 0.9
    assert maj_strict.values[0, 1] == 5.0

    # MaskedArray & float-with-NaN support
    masked = np.ma.masked_array(np.where(cats[0] == -999, 999, cats[0]), mask=(cats[0] == -999))
    assert np.allclose(
        regs.regional_majority(masked, lon, lat, weights=weights),
        maj.values[0],
        equal_nan=True,
    )
    flt = np.where(cats[0] == -999, np.nan, cats[0].astype(np.float64))
    assert np.allclose(
        regs.regional_majority(flt, lon, lat, weights=weights),
        maj.values[0],
        equal_nan=True,
    )

    # Dataset, GroupBy, _OneRegion, and fractional weights support
    ds = xr.Dataset({"lulc": da, "meta_scalar": 42})
    ds_maj = regs.regional_majority(ds, nodata=-999, index_coords=True)
    assert "lulc" in ds_maj.data_vars and int(ds_maj["meta_scalar"]) == 42

    gb = regs.groupby(da, weights=weights)
    assert np.allclose(gb.majority(nodata=-999).values, maj.values, equal_nan=True)
    assert gb.value_counts(nodata=-999).values[0, 1] == {5: 3.0, 6: 1.0}
    assert regs[2].regional_majority(da, nodata=-999).values[0, 0] == 5.0

    frac_vc = regs.regional_value_counts(da.isel(time=0), fractional=True, nodata=-999)
    assert frac_vc.shape == (2,)
    assert frac_vc.values[1] == pytest.approx({5: 3.0, 6: 1.0})


def test_regions_from_mask_roundtrip_and_shapely_validity_issue_34() -> None:
    """#34: Regions.from_mask vectorizes 2D int/bool/MaskedArray/xarray masks with valid polygons."""
    xr = pytest.importorskip("xarray")
    gpd = pytest.importorskip("geopandas")
    pytest.importorskip("shapely")

    # Mask containing: region 1 surrounding an interior hole AND diagonal saddle of region 2
    mask = np.array(
        [
            [1, 1, 1, 1, 1],
            [1, -1, 1, 2, -1],
            [1, 1, 1, -1, 2],
            [1, -1, 1, 1, 1],
            [1, 1, -1, 1, 1],
        ],
        dtype=np.int32,
    )
    lon = np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    lat = np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)

    da = xr.DataArray(
        mask.T,
        dims=("lon", "lat"),
        coords={"lon": lon, "lat": lat},
        name="basins",
    )
    regs = Regions.from_mask(
        da,
        names={1: "Ocean", 2: "Shelf"},
        abbrevs={1: "OCN", 2: "SHF"},
        name="from_da",
    )
    assert regs.numbers == [1, 2]
    assert regs.names == ["Ocean", "Shelf"]
    assert regs.abbrevs == ["OCN", "SHF"]

    # Every reconstructed Shapely polygon must be topologically valid (no self-intersections)
    for poly in regs.polygons:
        assert poly.is_valid

    # Export to GeoDataFrame and exact roundtrip re-masking onto the original grid
    gdf = regs.to_geodataframe()
    assert isinstance(gdf, gpd.GeoDataFrame) and len(gdf) == 2

    remasked = regs.mask(lon, lat)
    assert np.array_equal(remasked, mask.astype(np.int16))

    # Bool, float-NaN, MaskedArray, and simplification variants
    bool_regs = Regions.from_mask(mask == 1, lon, lat)
    assert bool_regs.numbers == [1]

    flt_mask = np.where(mask == -1, np.nan, mask.astype(np.float64))
    flt_regs = Regions.from_mask(flt_mask, lon, lat)
    assert flt_regs.numbers == [1, 2]

    ma_mask = np.ma.masked_array(np.where(mask == -1, 0, mask), mask=(mask == -1))
    ma_regs = Regions.from_mask(ma_mask, lon, lat, fill_value=-1)
    assert ma_regs.numbers == [1, 2]

    simp_regs = Regions.from_mask(mask, lon, lat, simplify_tol=0.05)
    assert simp_regs.numbers == [1, 2]


def test_curvilinear_ar6_all_parallel_serial_parity_and_lazy_imports_issue_36() -> None:
    """#36: Curvilinear adaptive batching + polar envelope fast-path match serial output cleanly."""
    # Coarse curvilinear grid covering both poles and tropical concave regions
    lon1d = np.linspace(-175.0, 175.0, 36)
    lat1d = np.linspace(-88.0, 88.0, 19)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)

    ar6 = defined_regions.ar6.all
    m_par = ar6.mask_3D(lon2d, lat2d, drop=True, as_numpy=True)
    with set_options(parallel=False):
        m_seq = ar6.mask_3D(lon2d, lat2d, drop=True, as_numpy=True)
    assert np.array_equal(m_par, m_seq)

    f_par = ar6.mask_3D_frac(lon2d, lat2d, drop=True, dtype="float64", as_numpy=True)
    with set_options(parallel=False):
        f_seq = ar6.mask_3D_frac(lon2d, lat2d, drop=True, dtype="float64", as_numpy=True)
    assert np.allclose(f_par, f_seq, atol=1e-12)

    # Strict zero eager heavy imports even after importing Wave 2 public APIs
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys; sys.dont_write_bytecode = True; "
        "import regionmaskx; "
        "from regionmaskx.core.regions import Regions; "
        "heavy = {'xarray','pandas','geopandas','shapely','matplotlib','cartopy','dask','pyproj'}; "
        "loaded = sorted(m for m in heavy if m in sys.modules); "
        "assert not loaded, f'Eager heavy imports found: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_geopandas_helpers_forward_crs_gcj02_source_and_mask_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """from_geopandas, mask_geopandas, and mask_3D_geopandas forward CRS, gcj02, source, and mask kwargs."""
    import warnings

    xr = pytest.importorskip("xarray")
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon, box

    import regionmaskx.core as rmx_core

    gdf_wgs = gpd.GeoDataFrame(
        {
            "num": [1, 2],
            "name": ["ZoneA", "ZoneB"],
            "abbr": ["ZA", "ZB"],
            "geometry": [box(0.0, 0.0, 10.0, 10.0), box(10.0, 0.0, 20.0, 10.0)],
        },
        crs="EPSG:4326",
    )
    gdf_3857 = gdf_wgs.to_crs("EPSG:3857")

    lon = np.array([2.5, 7.5, 12.5, 17.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    da = xr.DataArray(
        np.ones((lat.size, lon.size), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    ref_2d = mask_geopandas(gdf_wgs, da, numbers="num", names="name", abbrevs="abbr")
    ref_3d = mask_3D_geopandas(gdf_wgs, da, numbers="num", names="name", abbrevs="abbr")

    # Projected EPSG:3857 with auto_reproject=True, target_crs="EPSG:4326", and both together
    for crs_kwargs in (
        {"auto_reproject": True},
        {"target_crs": "EPSG:4326"},
        {"auto_reproject": True, "target_crs": "EPSG:4326"},
    ):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            m2d = mask_geopandas(
                gdf_3857,
                da,
                numbers="num",
                names="name",
                abbrevs="abbr",
                **crs_kwargs,
            )
            m3d = mask_3D_geopandas(
                gdf_3857,
                da,
                numbers="num",
                names="name",
                abbrevs="abbr",
                **crs_kwargs,
            )
        assert not [w for w in rec if "projected CRS" in str(w.message)]
        assert np.array_equal(m2d.values, ref_2d.values)
        assert np.array_equal(m3d.values, ref_3d.values)

    # GCJ-02 polygon in mainland China (Beijing area) shifted from WGS-84
    wgs_ring = [
        (116.30, 39.85),
        (116.45, 39.85),
        (116.45, 39.95),
        (116.30, 39.95),
        (116.30, 39.85),
    ]
    gcj_ring = [wgs84_to_gcj02(x, y) for x, y in wgs_ring]
    gdf_gcj = gpd.GeoDataFrame(
        {"num": [1], "name": ["BeijingBox"], "abbr": ["BJ"], "geometry": [Polygon(gcj_ring)]},
        crs="EPSG:4326",
    )

    regs_gcj = from_geopandas(gdf_gcj, numbers="num", names="name", abbrevs="abbr", gcj02=True)
    regs_raw = from_geopandas(gdf_gcj, numbers="num", names="name", abbrevs="abbr", gcj02=False)
    assert np.allclose(
        regs_gcj.bounds_global,
        (116.30, 39.85, 116.45, 39.95),
        atol=1e-4,
    )
    assert not np.allclose(
        regs_raw.bounds_global,
        (116.30, 39.85, 116.45, 39.95),
        atol=1e-4,
    )

    # A WGS-84 point just inside the western edge (GCJ-02 shifts lon east by ~+0.006 deg in Beijing)
    test_lon = np.array([116.302, 116.375], dtype=np.float64)
    test_lat = np.array([39.90], dtype=np.float64)
    m2d_gcj = mask_geopandas(
        gdf_gcj,
        test_lon,
        test_lat,
        numbers="num",
        names="name",
        abbrevs="abbr",
        gcj02=True,
        as_numpy=True,
    )
    m2d_raw = mask_geopandas(
        gdf_gcj,
        test_lon,
        test_lat,
        numbers="num",
        names="name",
        abbrevs="abbr",
        gcj02=False,
        as_numpy=True,
    )
    assert m2d_gcj[0, 0] == 1 and m2d_gcj[0, 1] == 1
    assert m2d_raw[0, 0] == -1 and m2d_raw[0, 1] == 1

    m3d_gcj = mask_3D_geopandas(
        gdf_gcj,
        test_lon,
        test_lat,
        numbers="num",
        names="name",
        abbrevs="abbr",
        gcj02=True,
        as_numpy=True,
    )
    assert bool(m3d_gcj[0, 0, 0]) is True and bool(m3d_gcj[0, 0, 1]) is True

    # source is forwarded to from_geopandas without raising TypeError
    seen_sources: list[str | None] = []
    orig_from_geopandas = rmx_core.from_geopandas

    def _spy_from_geopandas(*args: object, **kwargs: object) -> Regions:
        seen_sources.append(kwargs.get("source"))  # type: ignore[arg-type]
        return orig_from_geopandas(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rmx_core, "from_geopandas", _spy_from_geopandas)
    m2d_src = mask_geopandas(
        gdf_3857,
        da,
        numbers="num",
        names="name",
        abbrevs="abbr",
        source="natural-earth-custom",
        auto_reproject=True,
        name="custom_region_mask",
    )
    m3d_src = mask_3D_geopandas(
        gdf_3857,
        da,
        numbers="num",
        names="name",
        abbrevs="abbr",
        source="natural-earth-custom-3d",
        auto_reproject=True,
    )
    assert seen_sources == ["natural-earth-custom", "natural-earth-custom-3d"]
    assert m2d_src.name == "custom_region_mask"
    assert np.array_equal(m2d_src.values, ref_2d.values)
    assert np.array_equal(m3d_src.values, ref_3d.values)

    # name and overlap still forward through **mask_kwargs to Regions.mask / Regions.mask_3D
    gdf_overlap = gpd.GeoDataFrame(
        {
            "num": [1, 2],
            "name": ["Left", "Right"],
            "abbr": ["L", "R"],
            "geometry": [box(0.0, 0.0, 12.0, 10.0), box(8.0, 0.0, 20.0, 10.0)],
        },
        crs="EPSG:4326",
    )
    m2d_ov = mask_geopandas(
        gdf_overlap,
        da,
        numbers="num",
        names="name",
        abbrevs="abbr",
        name="resolved_mask",
        overlap=False,
    )
    assert m2d_ov.name == "resolved_mask"
    m3d_ov = mask_3D_geopandas(
        gdf_overlap,
        da,
        numbers="num",
        names="name",
        abbrevs="abbr",
        overlap=True,
    )
    assert m3d_ov.shape[0] == 2
