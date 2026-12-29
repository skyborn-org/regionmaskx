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
