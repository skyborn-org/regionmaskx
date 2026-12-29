"""Regression tests for synthetic tripolar grids, polar/antimeridian CRS, all_touched, 1D NaN, and CF metadata."""

from __future__ import annotations

import numpy as np
import pytest

import regionmaskx as rmx


def _box(x0: float, y0: float, x1: float, y1: float) -> object:
    from shapely.geometry import Polygon

    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])


def _box_ring(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], dtype=np.float64)


def _synthetic_tripolar_grid(n_lat: int = 24, n_lon: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic (24, 36) tripolar-like grid with seam jumps, north fold, and land-pole pinch."""
    lon = np.zeros((n_lat, n_lon), dtype=np.float64)
    lat = np.zeros((n_lat, n_lon), dtype=np.float64)
    for r in range(n_lat):
        for c in range(n_lon):
            raw = 170.0 + c * (360.0 / n_lon)
            wrapped = ((raw + 180.0) % 360.0) - 180.0
            if c == 1:
                lx = 180.00002
            elif c == 2:
                lx = -180.00002
            else:
                lx = wrapped
            ly = -60.0 + r * (149.95 / (n_lat - 1))
            if r == n_lat - 1 and (c % 2 == 1):
                ly = 89.95
                lx = ((lx + 180.0 + 180.0) % 360.0) - 180.0
            lon[r, c] = lx
            lat[r, c] = ly
    # Degenerate land-pole pinch (NaN neighbor next to finite ocean border)
    lon[12, 10] = np.nan
    lat[12, 10] = np.nan
    return lon, lat


def test_synthetic_tripolar_curvilinear_suite() -> None:
    """Verify synthetic (24, 36) tripolar grid across mask, 3D, frac, min_frac, all_touched, weights, 4D f32, and Dask."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    lon2d, lat2d = _synthetic_tripolar_grid(24, 36)

    # Synthetic Arctic cap + subpolar band + antimeridian ocean box
    arctic_poly = np.array(
        [
            (-180.0, 70.0),
            (-90.0, 70.0),
            (0.0, 70.0),
            (90.0, 70.0),
            (176.0, 72.0),
            (-176.0, 74.0),
            (180.0, 70.0),
            (180.0, 90.0),
            (-180.0, 90.0),
            (-180.0, 70.0),
        ],
        dtype=np.float64,
    )
    # Use open polar loop too via explicit coords
    pacific_poly = _box_ring(165.0, -15.0, 195.0, 30.0)
    atlantic_poly = _box_ring(-50.0, 0.0, -10.0, 45.0)
    reg = rmx.Regions(
        [arctic_poly, pacific_poly, atlantic_poly],
        numbers=[0, 1, 2],
        names=["Arctic", "Pacific", "Atlantic"],
        abbrevs=["ARO", "PAC", "ATL"],
        overlap=False,
    )

    # Swapped 2D lon_obj dims should auto-transpose to lat_obj.dims
    lon_swapped = xr.DataArray(lon2d.T, dims=("x", "y"), name="nav_lon")
    lat_std = xr.DataArray(lat2d, dims=("y", "x"), name="nav_lat")
    ds_swapped = xr.Dataset(
        {
            "votemp": xr.DataArray(
                np.ones((2, 3, 24, 36), dtype=np.float32),
                dims=("time", "depth", "y", "x"),
                coords={"nav_lon": lon_swapped, "nav_lat": lat_std},
            )
        }
    )

    m2 = reg.mask(ds_swapped["votemp"])
    assert m2.dims == ("y", "x")
    assert m2.attrs.get("standard_name") == "region"
    # Polar cells near 89°N must belong to ARO (0)
    assert np.all(m2.values[-2, :] == 0)
    # NaN coordinate cell stays fill_value (-1)
    assert int(m2.values[12, 10]) == -1

    m3_drop = reg.mask_3D(ds_swapped["votemp"], drop=True)
    m3_full = reg.mask_3D(ds_swapped["votemp"], drop=False)
    np.testing.assert_array_equal(m3_drop.values, m3_full.values)

    # Fractional overlap f32/f64 parity & conservation (no polar double counting)
    f64_full = reg.mask_3D_frac(lon2d, lat2d, drop=False, dtype="float64", as_numpy=True)
    f64_drop = reg.mask_3D_frac(lon2d, lat2d, drop=True, dtype="float64", as_numpy=True)
    f32_drop = reg.mask_3D_frac(lon2d, lat2d, drop=True, dtype="float32", as_numpy=True)
    np.testing.assert_array_equal(f64_drop, f64_full)
    assert np.all((f64_full >= 0.0) & (f64_full <= 1.0))
    assert float(np.max(np.sum(f64_full, axis=0))) <= 1.0 + 1e-12
    np.testing.assert_allclose(f32_drop, f64_drop.astype(np.float32), atol=1e-6)

    # min_frac and all_touched=True (strictly > 0.0)
    m_at = reg.mask_3D(lon2d, lat2d, drop=False, all_touched=True, as_numpy=True)
    m_mf0 = reg.mask_3D(lon2d, lat2d, drop=False, min_frac=0.0, as_numpy=True)
    np.testing.assert_array_equal(m_at, m_mf0)
    np.testing.assert_array_equal(m_at, f64_full > 0.0)

    # Weights distinction in regional_mean(fractional=True) and compile_reducer(fractional=True)
    rng = np.random.default_rng(7)
    field4d = xr.DataArray(
        rng.normal(15.0, 4.0, size=(2, 3, 24, 36)).astype(np.float32),
        dims=("time", "depth", "y", "x"),
        coords={
            "nav_lon": (("y", "x"), lon2d),
            "nav_lat": (("y", "x"), lat2d),
        },
    )
    field4d.data[0, 1, 5, 5] = np.nan

    mean_none = reg.regional_mean(field4d, fractional=True, weights=None)
    mean_cos = reg.regional_mean(field4d, fractional=True, weights="cos_lat")
    mean_area = reg.regional_mean(field4d, fractional=True, weights="area")
    assert not np.allclose(mean_none.values, mean_cos.values)
    assert not np.allclose(mean_cos.values, mean_area.values)

    plan_cos = reg.compile_reducer(field4d, fractional=True, weights="cos_lat")
    plan_area = reg.compile_reducer(field4d, fractional=True, weights="area")
    np.testing.assert_allclose(plan_cos.mean(field4d).values, mean_cos.values, rtol=1e-12)
    np.testing.assert_allclose(plan_area.mean(field4d).values, mean_area.values, rtol=1e-12)

    # Dask curvilinear lazy mask(), mask_3D(drop=False), mask_3D_frac(drop=False), and dask_reduce
    d_field = field4d.copy(data=da.from_array(field4d.data, chunks=(1, 2, 12, 18)))
    d_m2 = reg.mask(d_field)
    d_m3 = reg.mask_3D(d_field, drop=False)
    d_mf = reg.mask_3D_frac(d_field, drop=False, dtype="float64")
    assert hasattr(d_m2.data, "chunks") and hasattr(d_m3.data, "chunks") and hasattr(d_mf.data, "chunks")
    np.testing.assert_array_equal(d_m2.compute().values, m2.values)
    np.testing.assert_array_equal(d_m3.compute().values, m3_full.values)
    np.testing.assert_allclose(d_mf.compute().values, f64_full, rtol=1e-12, atol=1e-12)

    d_mean_cos = reg.regional_mean(d_field, fractional=True, weights="cos_lat")
    d_mean_area = reg.regional_mean(d_field, fractional=True, weights="area")
    assert hasattr(d_mean_cos.data, "chunks") and hasattr(d_mean_area.data, "chunks")
    np.testing.assert_allclose(d_mean_cos.compute().values, mean_cos.values, rtol=1e-12)
    np.testing.assert_allclose(d_mean_area.compute().values, mean_area.values, rtol=1e-12)


def test_polar_and_antimeridian_to_crs_and_grid_crs() -> None:
    """Verify geopandas#1142 & regionmask#675: EPSG:3031 & EPSG:32601 via to_crs and grid_crs."""
    pyproj = pytest.importorskip("pyproj")
    gpd = pytest.importorskip("geopandas")
    xr = pytest.importorskip("xarray")

    # 1. EPSG:3031 polar-enclosing square around South Pole -> to_crs("EPSG:4326")
    polar_3031 = _box(-1_000_000.0, -1_000_000.0, 1_000_000.0, 1_000_000.0)
    r_3031 = rmx.Regions([polar_3031], numbers=[1], names=["SouthCap"], abbrevs=["SC"], crs="EPSG:3031")
    r_4326 = r_3031.to_crs("EPSG:4326", densify_km=50.0, fix_antimeridian=True)

    gdf = r_4326.to_geodataframe()
    assert gdf.geometry.iloc[0].geom_type == "Polygon"
    assert gdf.geometry.iloc[0].is_valid
    minx, miny, maxx, maxy = gdf.total_bounds
    assert minx >= -180.0 and maxx <= 180.0
    assert miny <= -89.9

    # Check no horizontal stripe segments > 180° in polygon rings
    for part in r_4326.prepared.ring_coords(0):
        for lons, _ in part:
            assert np.all(np.abs(np.diff(lons)) <= 360.0 + 1e-6)
            assert np.min(lons) >= -180.0 - 1e-6 and np.max(lons) <= 180.0 + 1e-6

    # South Pole (-90°S) MUST be inside (no pole hole / donut inversion!)
    geo_lon = np.array([-175.0, 0.0, 175.0], dtype=np.float64)
    geo_lat = np.array([-90.0, -85.0, -70.0], dtype=np.float64)
    m_polar = r_4326.mask(geo_lon, geo_lat, as_numpy=True)
    assert np.all(m_polar[0, :] == 1)
    assert np.all(m_polar[1, :] == 1)
    assert np.all(m_polar[2, :] == -1)

    # grid_crs on EPSG:3031 Regions with EPSG:4326 grid (native wrap_lon=False)
    m_via_grid_crs = r_3031.mask(geo_lon, geo_lat, grid_crs="EPSG:4326", as_numpy=True)
    np.testing.assert_array_equal(m_via_grid_crs, m_polar)

    # 2. EPSG:32601 (UTM Zone 1N, antimeridian) -> to_crs("EPSG:4326") splits cleanly at ±180°
    utm_antimeridian = _box(150_000.0, 1_000_000.0, 500_000.0, 2_000_000.0)
    r_utm = rmx.Regions([utm_antimeridian], numbers=[5], names=["UTM1"], abbrevs=["U1"], crs="EPSG:32601")
    r_utm_geo = r_utm.to_crs("EPSG:4326", densify_km=50.0, fix_antimeridian=True)
    geom = r_utm_geo.polygons[0]
    assert geom.geom_type == "MultiPolygon"
    assert geom.is_valid
    for sub in geom.geoms:
        xs = np.asarray(sub.exterior.coords)[:, 0]
        assert np.max(np.abs(np.diff(xs))) < 180.0
        assert np.min(xs) >= -180.0 - 1e-9 and np.max(xs) <= 180.0 + 1e-9

    tr_inv = pyproj.Transformer.from_crs("EPSG:32601", "EPSG:4326", always_xy=True)
    in_lon_w, in_lat_w = tr_inv.transform(160_000.0, 1_500_000.0)
    in_lon_e, in_lat_e = tr_inv.transform(450_000.0, 1_500_000.0)
    assert in_lon_w > 170.0 and in_lon_e < -170.0
    m_utm = r_utm_geo.mask(np.array([in_lon_w, in_lon_e]), np.array([in_lat_w, in_lat_e]), as_numpy=True)
    assert m_utm[0, 0] == 5 and m_utm[1, 1] == 5

    # 3. 1D rectilinear grid in EPSG:3031 projected onto EPSG:4326 Regions via grid_crs preserves xarray dims/coords
    xs_3031 = np.array([-500_000.0, 0.0, 500_000.0, 2_500_000.0], dtype=np.float64)
    ys_3031 = np.array([-500_000.0, 0.0, 500_000.0], dtype=np.float64)
    da_3031 = xr.DataArray(
        np.arange(12, dtype=np.float64).reshape(3, 4),
        dims=("y_proj", "x_proj"),
        coords={
            "y_proj": ("y_proj", ys_3031, {"standard_name": "projection_y_coordinate"}),
            "x_proj": ("x_proj", xs_3031, {"standard_name": "projection_x_coordinate"}),
        },
    )
    m_proj_out = r_4326.mask(da_3031, grid_crs="EPSG:3031")
    assert m_proj_out.dims == ("y_proj", "x_proj")
    np.testing.assert_array_equal(m_proj_out.coords["y_proj"].values, ys_3031)
    np.testing.assert_array_equal(m_proj_out.coords["x_proj"].values, xs_3031)
    assert np.all(m_proj_out.values[:, :3] == 1)
    assert np.all(np.isnan(m_proj_out.values[:, 3]) | (m_proj_out.values[:, 3] == -1))

    m3_proj = r_4326.mask_3D(da_3031, grid_crs="EPSG:3031")
    assert m3_proj.dims == ("region", "y_proj", "x_proj")
    mf_proj = r_4326.mask_3D_frac(da_3031, grid_crs="EPSG:3031", dtype="float64")
    assert mf_proj.dims == ("region", "y_proj", "x_proj")
    assert float(mf_proj.values[0, 0, 0]) > 0.99
    assert float(mf_proj.values[0, 0, 1]) > 0.99
    assert float(mf_proj.values[0, 0, 3]) == 0.0

    # Reductions and _OneRegion and geopandas helpers with grid_crs
    plan = r_4326.compile_reducer(da_3031, grid_crs="EPSG:3031")
    assert plan.mean(da_3031).shape == (1,)
    assert float(r_4326.regional_mean(da_3031, grid_crs="EPSG:3031").values[0]) == pytest.approx(
        float(np.mean(da_3031.values[:, :3]))
    )
    assert float(r_4326.regional_sum(da_3031, grid_crs="EPSG:3031").values[0]) == pytest.approx(
        float(np.sum(da_3031.values[:, :3]))
    )
    assert int(r_4326.regional_count(da_3031, grid_crs="EPSG:3031").values[0]) == 9
    assert np.isfinite(float(r_4326.regional_std(da_3031, grid_crs="EPSG:3031").values[0]))
    assert np.isfinite(float(r_4326.regional_var(da_3031, grid_crs="EPSG:3031").values[0]))
    assert float(r_4326.regional_min(da_3031, grid_crs="EPSG:3031").values[0]) == 0.0
    assert float(r_4326.regional_max(da_3031, grid_crs="EPSG:3031").values[0]) == 10.0
    assert np.isfinite(float(r_4326.regional_quantile(da_3031, q=0.5, grid_crs="EPSG:3031").values[0]))
    assert r_4326[1].mask(da_3031, grid_crs="EPSG:3031").dims == ("y_proj", "x_proj")

    gdf_3031 = gpd.GeoDataFrame(
        {"num": [1], "name": ["SouthCap"], "abbrev": ["SC"]}, geometry=[polar_3031], crs="EPSG:3031"
    )
    m_gpd = rmx.mask_geopandas(gdf_3031, geo_lon, geo_lat, numbers="num", grid_crs="EPSG:4326", as_numpy=True)
    np.testing.assert_array_equal(m_gpd, m_polar)
    m3_gpd = rmx.mask_3D_geopandas(
        gdf_3031, geo_lon, geo_lat, numbers="num", grid_crs="EPSG:4326", as_numpy=True
    )
    assert m3_gpd.shape == (1, 3, 3)

    # validate_bounds_and_crs error mentions grid_crs and to_crs
    with pytest.raises(ValueError, match="grid_crs"):
        r_4326.mask(xs_3031, ys_3031, wrap_lon=True)
    with pytest.raises(ValueError, match="to_crs"):
        r_3031.mask(geo_lon, geo_lat, wrap_lon=True)


def test_all_touched_1d_nan_and_cf_standard_name() -> None:
    """Verify all_touched (#225/#583), 1D NaN rectilinear (#426), and CF standard_name (#346)."""
    gpd = pytest.importorskip("geopandas")
    xr = pytest.importorskip("xarray")

    # Small polygon strictly inside a cell around (5.2..5.4, 5.2..5.4) so point-in-polygon misses center (5.0, 5.0)
    # Wait: grid points at 0.0, 2.0, 4.0, 6.0 (cell [5.0, 7.0] x [5.0, 7.0] around center (6.0, 6.0))
    tiny = _box(5.1, 5.1, 5.4, 5.4)
    reg = rmx.Regions([tiny], numbers=[3], names=["Tiny"], abbrevs=["TY"])

    lon = np.array([-180.0, 0.0, 6.0, 10.0], dtype=np.float64)
    lat = np.array([0.0, 6.0, 10.0], dtype=np.float64)
    m_def = reg.mask(lon, lat, as_numpy=True)
    assert np.all(m_def == -1)

    m_at = reg.mask(lon, lat, all_touched=True, as_numpy=True)
    assert m_at[1, 2] == 3
    m3_at = reg.mask_3D(lon, lat, all_touched=True, as_numpy=True)
    assert bool(m3_at[0, 1, 2]) is True
    assert bool(reg[3].mask_3D(lon, lat, all_touched=True, as_numpy=True)[0, 1, 2]) is True

    gdf = gpd.GeoDataFrame({"num": [3]}, geometry=[tiny], crs="EPSG:4326")
    assert rmx.mask_geopandas(gdf, lon, lat, numbers="num", all_touched=True, as_numpy=True)[1, 2] == 3
    assert (
        bool(rmx.mask_3D_geopandas(gdf, lon, lat, numbers="num", all_touched=True, as_numpy=True)[0, 1, 2])
        is True
    )

    with pytest.raises(ValueError, match="all_touched"):
        reg.mask(lon, lat, all_touched=True, min_frac=0.5)
    with pytest.raises(ValueError, match="all_touched"):
        reg.mask_3D(lon, lat, all_touched=True, min_frac=0.5)

    # 1D NaN in rectilinear lon/lat (#426) keeping -180° and 0° edgepoints identical
    edge_poly = _box(-180.0, -10.0, 0.0, 10.0)
    r_edge = rmx.Regions([edge_poly], numbers=[1], names=["Edge"], abbrevs=["ED"])
    lon_clean = np.array([-180.0, -90.0, 0.0, 90.0], dtype=np.float64)
    lat_clean = np.array([-10.0, 0.0, 10.0], dtype=np.float64)
    lon_nan = np.array([-180.0, np.nan, -90.0, 0.0, 90.0], dtype=np.float64)
    lat_nan = np.array([-10.0, np.nan, 0.0, 10.0], dtype=np.float64)

    ref_2d = r_edge.mask(lon_clean, lat_clean, as_numpy=True)
    got_2d = r_edge.mask(lon_nan, lat_nan, as_numpy=True)
    assert got_2d.shape == (4, 5)
    assert np.all(got_2d[1, :] == -1) and np.all(got_2d[:, 1] == -1)
    np.testing.assert_array_equal(got_2d[np.ix_([0, 2, 3], [0, 2, 3, 4])], ref_2d)

    got_f64 = r_edge.mask(lon_nan, lat_nan, dtype="float64", as_numpy=True)
    assert np.isnan(got_f64[1, 0]) and np.isnan(got_f64[0, 1])

    ref_3d = r_edge.mask_3D(lon_clean, lat_clean, drop=False, as_numpy=True)
    got_3d = r_edge.mask_3D(lon_nan, lat_nan, drop=False, as_numpy=True)
    assert got_3d.shape == (1, 4, 5)
    assert not np.any(got_3d[:, 1, :]) and not np.any(got_3d[:, :, 1])
    np.testing.assert_array_equal(
        got_3d[:, np.array([0, 2, 3])[:, None], np.array([0, 2, 3, 4])[None, :]], ref_3d
    )

    got_frac = r_edge.mask_3D_frac(lon_nan, lat_nan, drop=False, dtype="float64", as_numpy=True)
    assert got_frac.shape == (1, 4, 5)
    assert np.all(got_frac[:, 1, :] == 0.0) and np.all(got_frac[:, :, 1] == 0.0)

    # CF standard_name="region" (#346)
    da_grid = xr.DataArray(np.zeros((3, 4)), dims=("lat", "lon"), coords={"lat": lat_clean, "lon": lon_clean})
    da_abbrevs = r_edge.mask(da_grid, flag="abbrevs")
    da_names = r_edge.mask(da_grid, flag="names")
    da_none = r_edge.mask(da_grid, flag=None)
    assert da_abbrevs.attrs.get("standard_name") == "region"
    assert da_names.attrs.get("standard_name") == "region"
    assert "standard_name" not in da_none.attrs
