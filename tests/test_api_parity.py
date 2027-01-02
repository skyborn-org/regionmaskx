"""API parity, lazy-import invariant, key disambiguation, union, file/geo transforms, and xarray/dask tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import regionmaskx as rmx  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def test_strict_lazy_import_invariant() -> None:
    """Verify `import regionmaskx` only imports stdlib + numpy + _regionmaskx_rs."""
    code = (
        "import json, sys, regionmaskx; "
        "forbidden = ['xarray', 'pandas', 'geopandas', 'shapely', 'matplotlib', 'cartopy', 'dask']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []


def test_key_lookup_disambiguation_and_union() -> None:
    """Verify O(1) map_keys/__getitem__, frykit-style ambiguous key table, and + / union()."""
    r = rmx.Regions(
        [_box(0, 0, 5, 5), _box(10, 0, 15, 5)],
        numbers=[110105, 220104],
        names=["朝阳区", "朝阳区"],
        abbrevs=["BJ_CY", "CC_CY"],
        metadata={"province": ["Beijing", "Jilin"]},
    )
    assert r["BJ_CY"].number == 110105
    assert r[220104].abbrev == "CC_CY"
    assert r.map_keys(["BJ_CY", 220104]) == [110105, 220104]

    with pytest.raises(KeyError, match="Ambiguous region key"):
        _ = r["朝阳区"]

    r2 = rmx.Regions([_box(20, 0, 25, 5)], numbers=[310101], names=["黄浦区"], abbrevs=["SH_HP"])
    merged = r + r2
    assert len(merged) == 3
    assert merged["SH_HP"].number == 310101
    assert merged.metadata["province"] == ["Beijing", "Jilin", None]


def test_geojson_roundtrip_and_gcj02_transform(tmp_path: Path) -> None:
    """Verify pure-Rust GeoJSON file ingestion with metadata columns and WGS84<->GCJ02 roundtrip."""
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"number": 1, "name": "BeijingBox", "abbrev": "BJ", "iso_a3": "CHN"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [[116.0, 39.5], [116.8, 39.5], [116.8, 40.2], [116.0, 40.2], [116.0, 39.5]]
                    ],
                },
            }
        ],
    }
    p = tmp_path / "test_bj.geojson"
    p.write_text(json.dumps(fc), encoding="utf-8")

    r = rmx.Regions.from_file(p)
    assert len(r) == 1
    assert r["BJ"].name == "BeijingBox"
    assert r["CHN"].number == 1

    # WGS-84 <-> GCJ-02 roundtrip precision matches regionmaskx-core (< 1e-10 deg)
    lon0, lat0 = 116.397128, 39.916527
    glon, glat = rmx.wgs84_to_gcj02(lon0, lat0)
    assert abs(glon - lon0) > 1e-3  # Non-trivial shift inside China
    assert abs(glat - lat0) > 1e-4
    rlon, rlat = rmx.gcj02_to_wgs84(glon, glat)
    assert abs(rlon - lon0) < 1e-10
    assert abs(rlat - lat0) < 1e-10

    # Outside China -> exact identity (scalar and array)
    out_lon, out_lat = -74.0, 40.7
    assert rmx.wgs84_to_gcj02(out_lon, out_lat) == (out_lon, out_lat)
    assert rmx.gcj02_to_wgs84(out_lon, out_lat) == (out_lon, out_lat)

    lons_arr = np.array([lon0, out_lon], dtype=np.float64)
    lats_arr = np.array([lat0, out_lat], dtype=np.float64)
    glons_arr, glats_arr = rmx.wgs84_to_gcj02(lons_arr, lats_arr)
    rlons_arr, rlats_arr = rmx.gcj02_to_wgs84(glons_arr, glats_arr)
    assert abs(float(rlons_arr[0]) - lon0) < 1e-10
    assert abs(float(rlats_arr[0]) - lat0) < 1e-10
    assert (float(glons_arr[1]), float(glats_arr[1])) == (out_lon, out_lat)
    assert (float(rlons_arr[1]), float(rlats_arr[1])) == (out_lon, out_lat)


def test_provider_registry() -> None:
    """Verify register_provider and defined_regions dynamic lookup."""
    rmx.register_provider(
        "test_custom_box",
        lambda: rmx.Regions([_box(1, 1, 3, 3)], numbers=[99], names=["Custom"], abbrevs=["CST"]),
    )
    assert "test_custom_box" in rmx.list_providers()
    reg = rmx.defined_regions.test_custom_box
    assert reg["CST"].number == 99


def test_xarray_and_transposed_reduction_parity() -> None:
    """Verify xarray DataArray masking and transposed (time, lon, lat) regional_mean parity."""
    xr = pytest.importorskip("xarray")

    r = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[0], names=["Box"], abbrevs=["BX"])
    lon = np.array([5.0, 15.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)
    # Transposed MODIS-style (time, lon, lat) order
    data = xr.DataArray(
        np.array([[[2.0, 100.0], [50.0, 50.0]]], dtype=np.float32),
        dims=("time", "lon", "lat"),
        coords={"time": [2000], "lon": lon, "lat": lat},
        name="aod",
    )

    m = r.mask(data)
    assert isinstance(m, xr.DataArray)
    assert m.dims == ("lat", "lon")
    assert m.dtype == np.int16

    m64 = r.mask(data, dtype="float64")
    assert m64.dtype == np.float64
    assert np.isnan(m64.values[1, 1])

    rmean = r.regional_mean(data)
    assert rmean.dims == ("time", "region")
    np.testing.assert_allclose(rmean.values, [[2.0]], rtol=1e-6)


def test_dask_spatial_chunk_masking() -> None:
    """Verify Dask-backed DataArray preserves lazy chunks on mask(), mask_3D(), and mask_3D_frac()."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    r = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[0], names=["Box"], abbrevs=["BX"])
    lon = np.linspace(-15.0, 15.0, 8)
    lat = np.linspace(-15.0, 15.0, 6)
    arr = da.zeros((2, 6, 8), chunks=(1, 3, 4), dtype=np.float32)
    data = xr.DataArray(arr, dims=("time", "lat", "lon"), coords={"lat": lat, "lon": lon})

    m = r.mask(data)
    assert hasattr(m.data, "chunks")
    assert m.chunksizes == {"lat": (3, 3), "lon": (4, 4)}
    np.testing.assert_array_equal(m.compute().values, r.mask(lon, lat, as_numpy=True))

    m3d = r.mask_3D(data, drop=False)
    assert hasattr(m3d.data, "chunks")
    assert m3d.chunksizes == {"region": (1,), "lat": (3, 3), "lon": (4, 4)}
    np.testing.assert_array_equal(m3d.compute().values, r.mask_3D(lon, lat, drop=False, as_numpy=True))

    mfrac = r.mask_3D_frac(data, drop=False)
    assert hasattr(mfrac.data, "chunks")
    assert mfrac.chunksizes == {"region": (1,), "lat": (3, 3), "lon": (4, 4)}
    np.testing.assert_allclose(
        mfrac.compute().values, r.mask_3D_frac(lon, lat, drop=False, as_numpy=True), atol=1e-6
    )


def test_geodataframe_shapefile_and_plotting(tmp_path: Path) -> None:
    """Verify GeoDataFrame/Shapefile roundtrip, metadata preservation, and lazy closed plotting."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"number": [10, 20], "name": ["Alpha", "Beta"], "abbrev": ["AL", "BT"], "tag": ["t1", "t2"]},
        geometry=[
            Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
            Polygon([(10, 0), (15, 0), (15, 5), (10, 5)]),
        ],
        crs="EPSG:4326",
    )
    r = rmx.from_geopandas(gdf, numbers="number", names="name", abbrevs="abbrev")
    assert r.metadata["tag"] == ["t1", "t2"]
    df = r.to_dataframe()
    assert list(df["tag"]) == ["t1", "t2"]
    gdf_back = r.to_geodataframe()
    assert len(gdf_back) == 2

    shp_path = tmp_path / "regions.shp"
    try:
        gdf.to_file(shp_path)
    except Exception:
        shp_path = None
    if shp_path is not None and shp_path.exists():
        r_shp = rmx.Regions.from_file(shp_path, numbers="number", names="name", abbrevs="abbrev")
        assert len(r_shp) == 2
        assert r_shp["AL"].number == 10
        assert r_shp.metadata["tag"] == ["t1", "t2"]

    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ax = r.plot_regions(label="abbrev")
    assert len(ax.collections) == 1
    assert len(ax.collections[0].get_paths()) == 2
    mini = rmx.add_mini_axes(ax)
    rmx.add_nine_dash_line(mini, review_number="GS(2024)0000")
    plt.close(ax.figure)


def test_geoseries_and_all_geopandas_entrypoints() -> None:
    """Verify GeoSeries support across from_geodataframe, from_geopandas, mask_geopandas, and mask_3D_geopandas."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gs = gpd.GeoSeries(
        [
            Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
            Polygon([(10, 0), (15, 0), (15, 5), (10, 5)]),
        ],
        index=[10, 20],
        crs="EPSG:4326",
    )

    r_cls = rmx.Regions.from_geodataframe(gs, names=None, abbrevs=None)
    r_fn_default = rmx.from_geopandas(gs)
    r_fn = rmx.from_geopandas(gs, names=["North Basin", "North Bank"], abbrevs="_from_name")

    assert r_cls.numbers == [10, 20]
    assert r_cls.names == ["Region10", "Region20"]
    assert r_cls.abbrevs == ["r10", "r20"]
    assert r_cls.iso_a3s == [None, None]
    assert r_cls.metadata == {}
    assert r_cls.crs == "EPSG:4326"
    assert r_fn_default.numbers == r_cls.numbers
    assert r_fn_default.names == r_cls.names
    assert r_fn_default.abbrevs == r_cls.abbrevs

    assert r_fn.numbers == [10, 20]
    assert len(set(r_fn.abbrevs)) == 2
    assert r_fn[r_fn.abbrevs[0]].number == 10
    assert r_fn[r_fn.abbrevs[1]].number == 20

    lon = np.array([2.5, 7.5, 12.5])
    lat = np.array([2.5])

    m2d = rmx.mask_geopandas(gs, lon, lat, names=["North Basin", "North Bank"], abbrevs="_from_name")
    m2d_arr = np.asarray(m2d)
    assert m2d_arr.shape == (1, 3)
    assert m2d_arr[0, 0] == 10
    assert m2d_arr[0, 1] == -1
    assert m2d_arr[0, 2] == 20

    xr = pytest.importorskip("xarray")
    grid = xr.Dataset(coords={"lon": lon, "lat": lat})
    m2d_xr = rmx.mask_geopandas(gs, grid, names=["North Basin", "North Bank"], abbrevs="_from_name")
    assert m2d_xr.values[0, 0] == 10
    assert m2d_xr.values[0, 1] == -1
    assert m2d_xr.values[0, 2] == 20

    m3d = rmx.mask_3D_geopandas(gs, grid, names=["North Basin", "North Bank"], abbrevs="_from_name")
    assert list(m3d.coords["region"].values) == [10, 20]
    assert list(m3d.coords["abbrevs"].values) == r_fn.abbrevs
    assert bool(m3d.sel(region=10).values[0, 0]) is True
    assert bool(m3d.sel(region=20).values[0, 2]) is True

    # Column-name strings for numbers/names/abbrevs must fail cleanly on GeoSeries
    with pytest.raises(ValueError, match="has no columns"):
        rmx.from_geopandas(gs, numbers="num")
    with pytest.raises(ValueError, match="has no columns"):
        rmx.from_geopandas(gs, names="name")
    with pytest.raises(ValueError, match="has no columns"):
        rmx.from_geopandas(gs, abbrevs="abbr")


def test_from_geodataframe_abbrevs_from_name_and_deprecated_alias() -> None:
    """Verify abbrevs='_from_name' uniqueness/whitespace handling and deprecated 'from_names' alias."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    polys = [Polygon([(i * 10, 0), (i * 10 + 5, 0), (i * 10 + 5, 5), (i * 10, 5)]) for i in range(6)]
    gdf = gpd.GeoDataFrame(
        {
            "name": [
                "  Northland  ",
                "Northeast",
                "northland",
                "  South   Basin ",
                "South Bank",
                "   ",
            ]
        },
        geometry=polys,
        index=[101, 102, 103, 104, 105, 106],
        crs="EPSG:4326",
    )

    r = rmx.from_geopandas(gdf, names="name", abbrevs="_from_name")
    assert r.numbers == [101, 102, 103, 104, 105, 106]
    assert len(r.abbrevs) == 6
    assert all(a and a == a.strip() and " " not in a for a in r.abbrevs)
    assert len({a.lower() for a in r.abbrevs}) == 6
    # Every generated abbreviation must resolve unambiguously via _build_key_indices
    for expected_num, abbr in zip(r.numbers, r.abbrevs):
        assert r[abbr].number == expected_num

    # Deprecated 'from_names' alias warns when no such column exists
    with pytest.warns(DeprecationWarning, match="_from_name"):
        r_dep = rmx.Regions.from_geodataframe(gdf, names="name", abbrevs="from_names")
    assert r_dep.abbrevs == r.abbrevs

    # If a column is literally named 'from_names', read it directly without deprecation warning
    gdf_with_col = gdf.copy()
    gdf_with_col["from_names"] = [f"C{i}" for i in range(6)]
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        r_col = rmx.Regions.from_geodataframe(gdf_with_col, names="name", abbrevs="from_names")
    assert not any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert r_col.abbrevs == [f"C{i}" for i in range(6)]


def test_from_geodataframe_default_numbers_index_validation() -> None:
    """Verify numbers=None uses integer index and rejects non-integer or duplicate indexes."""
    gpd = pytest.importorskip("geopandas")
    import pandas as pd
    from shapely.geometry import Polygon

    polys = [
        Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]),
        Polygon([(10, 0), (15, 0), (15, 5), (10, 5)]),
    ]

    # Custom integer index (including negative numbers)
    gdf_int = gpd.GeoDataFrame({"label": ["A", "B"]}, geometry=polys, index=[-5, 42], crs="EPSG:4326")
    r_int = rmx.from_geopandas(gdf_int, names="label")
    assert r_int.numbers == [-5, 42]
    assert r_int.abbrevs == ["r-5", "r42"]

    # Non-integer indexes must fail with ValueError when numbers=None
    for bad_index in (["a", "b"], [1.0, 2.0], [True, False], pd.MultiIndex.from_tuples([(0, 1), (0, 2)])):
        gdf_bad = gpd.GeoDataFrame({"label": ["A", "B"]}, geometry=polys, index=bad_index, crs="EPSG:4326")
        with pytest.raises(ValueError, match="integer index"):
            rmx.from_geopandas(gdf_bad, names="label")

    # Explicit numbers still succeed even when the GeoDataFrame has a string index
    gdf_str = gpd.GeoDataFrame(
        {"num": [7, 8], "label": ["A", "B"]},
        geometry=polys,
        index=["first", "second"],
        crs="EPSG:4326",
    )
    r_explicit = rmx.from_geopandas(gdf_str, numbers="num", names="label")
    assert r_explicit.numbers == [7, 8]

    # Duplicate integer index must fail with ValueError
    gdf_dup = gpd.GeoDataFrame({"label": ["A", "B"]}, geometry=polys, index=[3, 3], crs="EPSG:4326")
    with pytest.raises(ValueError, match="unique"):
        rmx.from_geopandas(gdf_dup, names="label")


def test_geopandas_roundtrip_contract() -> None:
    """Verify upstream regionmask GeoPandas round-trip contract, index, attrs, and warning."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    polys = [
        Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
        Polygon([(5, 0), (15, 0), (15, 10), (5, 10)]),
        Polygon([(20, 0), (25, 0), (25, 5), (20, 5)]),
    ]
    r = rmx.Regions(
        polys,
        numbers=[-10, 5, 42],
        names=["West Overlap", "East Overlap", "Isolated"],
        abbrevs=["WO", "EO", "ISO"],
        name="CustomRegions",
        source="unit-test-source",
        overlap=True,
        crs="EPSG:4326",
        iso_a3s=["AAA", "BBB", None],
        metadata={"tag": ["t1", "t2", "t3"], "rank": [100, 200, 300], "numbers": [0, 1, 2]},
    )

    df = r.to_dataframe()
    assert df.index.name == "numbers"
    assert list(df.index) == [-10, 5, 42]
    assert "numbers" not in df.columns
    assert list(df["names"]) == ["West Overlap", "East Overlap", "Isolated"]
    assert list(df["abbrevs"]) == ["WO", "EO", "ISO"]
    assert list(df["tag"]) == ["t1", "t2", "t3"]
    assert list(df["rank"]) == [100, 200, 300]

    gs = r.to_geoseries()
    assert gs.index.name == "numbers"
    assert list(gs.index) == [-10, 5, 42]
    assert gs.attrs == {"name": "CustomRegions", "source": "unit-test-source", "overlap": True}

    gdf = r.to_geodataframe()
    assert gdf.index.name == "numbers"
    assert list(gdf.index) == [-10, 5, 42]
    assert "numbers" not in gdf.columns
    assert gdf.attrs == {"name": "CustomRegions", "source": "unit-test-source", "overlap": True}

    # Lossless round-trip via Regions.from_geodataframe
    r_rt = rmx.Regions.from_geodataframe(gdf)
    assert r_rt.numbers == [-10, 5, 42]
    assert r_rt.names == ["West Overlap", "East Overlap", "Isolated"]
    assert r_rt.abbrevs == ["WO", "EO", "ISO"]
    assert r_rt.name == "CustomRegions"
    assert r_rt.source == "unit-test-source"
    assert r_rt.overlap is True
    assert r_rt.crs == "EPSG:4326"
    assert r_rt.iso_a3s == ["AAA", "BBB", None]
    assert r_rt.metadata["tag"] == ["t1", "t2", "t3"]
    assert r_rt.metadata["rank"] == [100, 200, 300]

    # Explicit arguments override values in gdf.attrs
    r_override = rmx.Regions.from_geodataframe(
        gdf,
        name="OverrideName",
        source="override-source",
        overlap=False,
    )
    assert r_override.name == "OverrideName"
    assert r_override.source == "override-source"
    assert r_override.overlap is False

    # Stripping gdf.attrs still preserves numbers, names, and abbrevs, falling back name to "unnamed"
    gdf_no_attrs = gdf.copy()
    gdf_no_attrs.attrs.clear()
    r_no_attrs = rmx.Regions.from_geodataframe(gdf_no_attrs)
    assert r_no_attrs.numbers == [-10, 5, 42]
    assert r_no_attrs.names == ["West Overlap", "East Overlap", "Isolated"]
    assert r_no_attrs.abbrevs == ["WO", "EO", "ISO"]
    assert r_no_attrs.name == "unnamed"
    assert r_no_attrs.source is None

    # from_geopandas warns when given a GeoDataFrame or GeoSeries carrying round-trip attrs
    with pytest.warns(UserWarning, match=r"Regions\.from_geodataframe"):
        r_warn = rmx.from_geopandas(gdf)
    assert r_warn.numbers == [-10, 5, 42]
    assert r_warn.names == ["Region-10", "Region5", "Region42"]
    assert r_warn.abbrevs == ["r-10", "r5", "r42"]

    with pytest.warns(UserWarning, match=r"Regions\.from_geodataframe"):
        rmx.from_geopandas(gs)

    # Arbitrary GeoDataFrame without 'names'/'abbrevs' columns requires explicit args in Regions.from_geodataframe
    gdf_arb = gpd.GeoDataFrame({"label": ["A", "B"]}, geometry=polys[:2], index=[1, 2], crs="EPSG:4326")
    with pytest.raises(KeyError):
        rmx.Regions.from_geodataframe(gdf_arb)
    r_arb_explicit = rmx.Regions.from_geodataframe(gdf_arb, names=None, abbrevs=None)
    assert r_arb_explicit.numbers == [1, 2]
    assert r_arb_explicit.names == ["Region1", "Region2"]
    assert r_arb_explicit.abbrevs == ["r1", "r2"]


def test_all_builtin_catalog_namespaces() -> None:
    """Verify all Tier 1 defined_regions namespaces and region counts."""
    assert len(rmx.defined_regions.ar6.land) == 46
    assert len(rmx.defined_regions.ar6.ocean) == 15
    assert len(rmx.defined_regions.natural_earth.countries_110) == 177
    assert len(rmx.defined_regions.natural_earth_v5_0_0.countries_110) == 177
    assert len(rmx.defined_regions.natural_earth_v5_1_2.land_110) == 1
    assert len(rmx.defined_regions.natural_earth_v5_1_2.countries_50) == 242
    assert len(rmx.defined_regions.natural_earth_v5_1_2.land_50) == 1
    assert len(rmx.defined_regions.natural_earth_v5_1_2.ocean_basins_50) == 117
    assert len(rmx.defined_regions.natural_earth_v5_1_2.us_states_50) == 51


def test_regions_lookup_error_suggestions_and_hints() -> None:
    """Verify close-match suggestions, bounded samples, and discovery hints on Regions lookup errors."""
    from regionmaskx.core import _format_unknown_key_error, _format_unknown_number_error

    r = rmx.Regions(
        [_box(0, 0, 5, 5), _box(10, 0, 15, 5), _box(20, 0, 25, 5)],
        numbers=[10, 20, 30],
        names=["China", "United States", "Brazil"],
        abbrevs=["CN", "US", "BR"],
        iso_a3s=["CHN", "USA", "BRA"],
        name="sample_countries",
    )

    # Case-insensitive string typo maps back to canonical casing across names/abbrevs/iso_a3s
    with pytest.raises(KeyError) as exc_typo:
        _ = r["chian"]
    msg_typo = exc_typo.value.args[0]
    assert "Did you mean:" in msg_typo
    assert "'China'" in msg_typo
    assert ".abbrevs" in msg_typo and ".names" in msg_typo and ".numbers" in msg_typo

    # ISO A3 typo via subset() and map_keys()
    with pytest.raises(KeyError) as exc_iso:
        _ = r.subset(["usb"])
    assert "'USA'" in exc_iso.value.args[0]

    with pytest.raises(KeyError) as exc_map:
        _ = r.map_keys("brazli")
    assert "'Brazil'" in exc_map.value.args[0]

    # Unrelated string and empty query string omit noisy suggestions and show sample keys + hints
    for query in ("zzzz_unrelated_999", ""):
        with pytest.raises(KeyError) as exc_unrel:
            _ = r[query]
        msg = exc_unrel.value.args[0]
        assert "Did you mean:" not in msg
        assert "Sample keys:" in msg
        assert ".abbrevs" in msg and ".names" in msg and ".numbers" in msg

    # Unknown integer number includes available numbers and discovery hints
    with pytest.raises(KeyError) as exc_num:
        _ = r[999]
    msg_num = exc_num.value.args[0]
    assert "Region number 999 not found" in msg_num
    assert "10, 20, 30" in msg_num
    assert ".numbers" in msg_num

    # Large catalog (242 regions) truncates sample lists cleanly
    countries_50 = rmx.defined_regions.natural_earth_v5_1_2.countries_50
    with pytest.raises(KeyError) as exc_big_num:
        _ = countries_50[999999]
    assert "(242 total)" in exc_big_num.value.args[0]

    with pytest.raises(KeyError) as exc_big_str:
        _ = countries_50["zzzz_no_such_country"]
    assert "(242 total)" in exc_big_str.value.args[0]

    # Empty catalog formatting does not raise
    empty_key_msg = _format_unknown_key_error("China", "empty_cat", [], [], [])
    assert "catalog is empty" in empty_key_msg
    assert ".abbrevs" in empty_key_msg
    empty_num_msg = _format_unknown_number_error(1, "empty_cat", [])
    assert "catalog is empty" in empty_num_msg
    assert ".numbers" in empty_num_msg

    # __contains__ returns False cleanly on misses and preserves TypeError on invalid types
    assert "China" in r
    assert "chian" not in r
    assert 999 not in r
    with pytest.raises(TypeError):
        _ = r[3.14]


def test_defined_regions_attribute_error_suggestions_and_dunder_guard() -> None:
    """Verify defined_regions unknown attributes suggest built-ins/providers and guard dunders."""
    from regionmaskx import defined as defined_mod

    # Mistyped built-in dataset (case-insensitive)
    with pytest.raises(AttributeError) as exc_builtin:
        _ = rmx.defined_regions.GORGI
    msg_builtin = exc_builtin.value.args[0]
    assert "Did you mean:" in msg_builtin
    assert "'giorgi'" in msg_builtin
    assert "Built-in datasets/namespaces:" in msg_builtin
    assert "natural_earth_v5_1_2" in msg_builtin
    assert "Registered providers:" in msg_builtin

    # Mistyped custom provider is also suggested
    prov_name = "_test_lookup_suggestion_prov"
    rmx.register_provider(prov_name, lambda: rmx.defined_regions.giorgi)
    try:
        with pytest.raises(AttributeError) as exc_prov:
            _ = getattr(rmx.defined_regions, "_test_lookup_suggestion_prv")
        msg_prov = exc_prov.value.args[0]
        assert f"{prov_name!r}" in msg_prov
        assert "Did you mean:" in msg_prov
        assert "Built-in datasets/namespaces:" in msg_prov
    finally:
        defined_mod._CUSTOM_PROVIDERS.pop(prov_name, None)
        defined_mod._CACHE.pop(f"provider:{prov_name}", None)

    # Unrelated attribute lists built-in datasets without spurious suggestions
    with pytest.raises(AttributeError) as exc_unrel:
        _ = rmx.defined_regions.zzzz_nonexistent_dataset
    msg_unrel = exc_unrel.value.args[0]
    assert "Did you mean:" not in msg_unrel
    assert "giorgi" in msg_unrel
    assert "ar6" in msg_unrel

    # Dunder lookup raises a plain AttributeError
    with pytest.raises(AttributeError) as exc_dunder:
        _ = getattr(rmx.defined_regions, "__nonexistent_dunder__")
    msg_dunder = exc_dunder.value.args[0]
    assert "Built-in datasets/namespaces:" not in msg_dunder
    assert "Did you mean:" not in msg_dunder
    assert hasattr(rmx.defined_regions, "__nonexistent_dunder__") is False
