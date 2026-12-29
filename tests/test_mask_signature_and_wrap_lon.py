"""Tests for regionmask-compatible masking signatures, method validation, float64 frac_approx, and wrap_lon."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import regionmaskx as rmx  # noqa: E402
from regionmaskx.coords import extract_grid_coords  # noqa: E402


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)


def _sample_regions(*, overlap: bool = False) -> rmx.Regions:
    return rmx.Regions(
        [_box(-20.0, 0.0, -5.0, 10.0), _box(10.0, 0.0, 25.0, 10.0)],
        numbers=[10, 20],
        names=["WestBox", "EastBox"],
        abbrevs=["WB", "EB"],
        overlap=overlap,
    )


def test_mask_and_mask_3d_positional_signatures_and_methods() -> None:
    """Regions.mask and Regions.mask_3D accept regionmask positional args and valid method names."""
    r = _sample_regions()
    # 350 deg E == -10 deg E (inside WestBox), 15 deg E (inside EastBox), 50 deg E (outside)
    lon = np.array([350.0, 15.0, 50.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)

    expected_2d = np.array([[10, 20, -1], [-1, -1, -1]], dtype=np.int16)
    expected_3d = np.array(
        [
            [[True, False, False], [False, False, False]],
            [[False, True, False], [False, False, False]],
        ],
        dtype=bool,
    )

    m2d = r.mask(lon, lat, "rasterize", 180, "names", False, as_numpy=True)
    np.testing.assert_array_equal(m2d, expected_2d)

    m3d = r.mask_3D(lon, lat, False, "shapely", 360, False, as_numpy=True)
    np.testing.assert_array_equal(m3d, expected_3d)

    for method in (None, "rasterize", "shapely", "pygeos", "rust"):
        np.testing.assert_array_equal(
            r.mask(lon, lat, method=method, wrap_lon=180, as_numpy=True),
            expected_2d,
        )
        np.testing.assert_array_equal(
            r.mask_3D(lon, lat, False, method, 360, as_numpy=True),
            expected_3d,
        )

    # Keyword-only regionmaskx extensions continue to work alongside positional args
    m_str = r.mask(lon, lat, "rasterize", 180, "names", False, dtype="str", as_numpy=True)
    assert m_str[0, 0] == "WestBox"
    assert m_str[0, 1] == "EastBox"
    assert m_str[0, 2] == ""

    sp = r.mask_3D(lon, lat, False, "rust", 180, sparse=True)
    np.testing.assert_array_equal(sp.to_dense_bool(), expected_3d)


@pytest.mark.parametrize("bad_method", ["invalid", "", "RASTERIZE", 123])
def test_mask_and_mask_3d_reject_invalid_method(bad_method: object) -> None:
    """Unknown method values raise ValueError on both Regions.mask and Regions.mask_3D."""
    r = _sample_regions()
    lon = np.array([15.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)

    with pytest.raises(ValueError, match="Unsupported mask method"):
        r.mask(lon, lat, method=bad_method)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported mask method"):
        r.mask_3D(lon, lat, method=bad_method)  # type: ignore[arg-type]


def test_mask_3d_frac_approx_positional_float64_and_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    """mask_3D_frac_approx accepts positional drop, returns float64 by default, and forwards overlap/dtype."""
    r = rmx.Regions(
        [_box(0.25, 0.0, 1.5, 1.0), _box(0.5, 0.0, 1.75, 1.0)],
        numbers=[0, 1],
        names=["A", "B"],
        abbrevs=["A", "B"],
        overlap=True,
    )
    lon = np.array([0.5, 1.5], dtype=np.float64)
    lat = np.array([0.5, 1.5], dtype=np.float64)

    # mask_3D_frac retains compact float32 default
    f32 = r.mask_3D_frac(lon, lat, area_mode="planar", drop=False, as_numpy=True)
    assert f32.dtype == np.float32

    # mask_3D_frac_approx accepts positional drop=False and defaults to float64
    approx = r.mask_3D_frac_approx(lon, lat, False, as_numpy=True)
    assert approx.dtype == np.float64
    assert approx.shape == (2, 2, 2)
    np.testing.assert_allclose(approx[0, 0, :], [0.75, 0.50], atol=1e-12)
    np.testing.assert_allclose(approx[1, 0, :], [0.50, 0.75], atol=1e-12)

    # Explicit dtype="float32" override and overlap forwarding to mask_3D_frac
    approx_f32 = r.mask_3D_frac_approx(
        lon, lat, False, None, None, overlap=False, dtype="float32", as_numpy=True
    )
    assert approx_f32.dtype == np.float32
    np.testing.assert_allclose(
        approx_f32,
        r.mask_3D_frac(
            lon, lat, drop=False, area_mode="planar", overlap=False, dtype="float32", as_numpy=True
        ),
        atol=1e-6,
    )

    captured: dict[str, object] = {}
    orig_frac = rmx.Regions.mask_3D_frac

    def _spy(self: rmx.Regions, *args: object, **kwargs: object) -> object:
        captured.update(kwargs)
        return orig_frac(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rmx.Regions, "mask_3D_frac", _spy)
    _ = r.mask_3D_frac_approx(lon, lat, False, 180, False, overlap=False, dtype="float64", as_numpy=True)
    assert captured["overlap"] is False
    assert captured["dtype"] == "float64"
    assert captured["drop"] is False
    assert captured["wrap_lon"] == 180
    assert captured["use_cf"] is False


def test_mask_3d_frac_approx_wrap_lon_180_and_360_across_seam() -> None:
    """wrap_lon=180/360 works on mask_3D_frac_approx even when wrapping breaks 1D monotonicity."""
    r = rmx.Regions([_box(-10.0, 0.0, 10.0, 10.0)], numbers=[0], names=["Prime"], abbrevs=["PM"])
    lon_360 = np.array([5.0, 175.0, 185.0, 355.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)

    f_180 = r.mask_3D_frac_approx(lon_360, lat, False, 180, as_numpy=True)
    assert f_180.dtype == np.float64
    assert f_180.shape == (1, 1, 4)
    assert f_180[0, 0, 0] > 0.0
    assert f_180[0, 0, 1] == 0.0
    assert f_180[0, 0, 2] == 0.0
    assert f_180[0, 0, 3] > 0.0

    lon_180 = np.array([-175.0, -5.0, 5.0, 175.0], dtype=np.float64)
    f_360 = r.mask_3D_frac_approx(lon_180, lat, False, 360, as_numpy=True)
    assert f_360.dtype == np.float64
    assert f_360[0, 0, 0] == 0.0
    assert f_360[0, 0, 1] > 0.0
    assert f_360[0, 0, 2] > 0.0
    assert f_360[0, 0, 3] == 0.0


def test_wrap_lon_validation_and_domain_normalization() -> None:
    """wrap_lon accepts None/True/False/180/360, rejects 0/1/90/invalid, and normalizes domains."""
    r = _sample_regions()
    lon = np.array([-180.0, -10.0, 0.0, 180.0, 350.0, 360.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)

    # Verify _prepare_grid_for_regions normalizes grid.lon into [-180, 180) and [0, 360)
    raw_grid = extract_grid_coords(lon, lat)
    g180, w180, _, _ = r._prepare_grid_for_regions(raw_grid, wrap_lon=180)
    assert w180 is True
    assert bool(np.all((g180.lon >= -180.0) & (g180.lon < 180.0)))
    np.testing.assert_allclose(g180.lon, [-180.0, -10.0, 0.0, -180.0, -10.0, 0.0])

    g360, w360, _, _ = r._prepare_grid_for_regions(raw_grid, wrap_lon=360)
    assert w360 is True
    assert bool(np.all((g360.lon >= 0.0) & (g360.lon < 360.0)))
    np.testing.assert_allclose(g360.lon, [180.0, 350.0, 0.0, 180.0, 350.0, 0.0])

    # Valid values succeed
    for valid_wrap in (None, True, False, 180, 360, np.bool_(True), np.int64(180)):
        r.mask(lon, lat, wrap_lon=valid_wrap, as_numpy=True)  # type: ignore[arg-type]

    # Invalid values raise ValueError across masking methods
    for bad_wrap in (0, 1, 90, -180, 180.0, 360.0, "180", np.int64(0), np.int64(1)):
        with pytest.raises(ValueError, match="wrap_lon must be one of"):
            r.mask(lon, lat, wrap_lon=bad_wrap, as_numpy=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="wrap_lon must be one of"):
            r.mask_3D(lon, lat, wrap_lon=bad_wrap, as_numpy=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="wrap_lon must be one of"):
            r.mask_3D_frac(lon[:2], lat, wrap_lon=bad_wrap, as_numpy=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="wrap_lon must be one of"):
            r.mask_3D_frac_approx(lon[:2], lat, wrap_lon=bad_wrap, as_numpy=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="wrap_lon must be one of"):
            r.mask_points(np.array([15.0]), np.array([5.0]), wrap_lon=bad_wrap)  # type: ignore[arg-type]

    # Projected grid coordinates with wrap_lon=180 still trigger geographic bounds diagnostic
    with pytest.raises(ValueError, match="Cannot apply wrap_lon=True"):
        r.mask(np.array([500_000.0, 600_000.0]), np.array([4_500_000.0]), wrap_lon=180, as_numpy=True)


def test_mask_geopandas_and_mask_3d_geopandas_positional_and_method() -> None:
    """mask_geopandas and mask_3D_geopandas accept positional numbers/names/abbrevs and forward method."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {
            "num": [10, 20],
            "nm": ["WestBox", "EastBox"],
            "ab": ["WB", "EB"],
        },
        geometry=[
            Polygon([(-20, 0), (-5, 0), (-5, 10), (-20, 10)]),
            Polygon([(10, 0), (25, 0), (25, 10), (10, 10)]),
        ],
        crs="EPSG:4326",
    )
    lon = np.array([350.0, 15.0, 50.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)

    m2d = rmx.mask_geopandas(gdf, lon, lat, "num", method="rasterize", wrap_lon=180, as_numpy=True)
    np.testing.assert_array_equal(m2d, np.array([[10, 20, -1], [-1, -1, -1]], dtype=np.int16))

    m2d_str = rmx.mask_geopandas(
        gdf, lon, lat, "num", "nm", "ab", method="pygeos", flag="names", dtype="str", as_numpy=True
    )
    assert m2d_str[0, 0] == "WestBox"
    assert m2d_str[0, 1] == "EastBox"

    m3d = rmx.mask_3D_geopandas(
        gdf, lon, lat, "num", drop=False, method="shapely", wrap_lon=360, as_numpy=True
    )
    assert m3d.shape == (2, 2, 3)
    assert bool(m3d[0, 0, 0]) is True
    assert bool(m3d[1, 0, 1]) is True

    with pytest.raises(ValueError, match="Unsupported mask method"):
        rmx.mask_geopandas(gdf, lon, lat, "num", method="invalid", as_numpy=True)

    with pytest.raises(ValueError, match="wrap_lon must be one of"):
        rmx.mask_3D_geopandas(gdf, lon, lat, "num", wrap_lon=0, as_numpy=True)


def test_dask_fast_path_with_wrap_lon_180_and_360() -> None:
    """Dask spatial chunk fast paths remain lazy and preserve original xarray coords for wrap_lon=180/360."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    r = _sample_regions()
    lon = np.array([5.0, 15.0, 185.0, 350.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)
    data = xr.DataArray(
        da.zeros((2, 4), chunks=(1, 2), dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    for wrap_val in (180, 360):
        m2d = r.mask(data, method="rasterize", wrap_lon=wrap_val)
        assert hasattr(m2d.data, "chunks")
        assert m2d.chunksizes == {"lat": (1, 1), "lon": (2, 2)}
        np.testing.assert_array_equal(m2d.coords["lon"].values, lon)
        np.testing.assert_array_equal(
            m2d.compute().values,
            r.mask(lon, lat, method="rasterize", wrap_lon=wrap_val, as_numpy=True),
        )

        m3d = r.mask_3D(data, drop=False, method="shapely", wrap_lon=wrap_val)
        assert hasattr(m3d.data, "chunks")
        assert m3d.chunksizes == {"region": (2,), "lat": (1, 1), "lon": (2, 2)}
        np.testing.assert_array_equal(m3d.coords["lon"].values, lon)
        np.testing.assert_array_equal(
            m3d.compute().values,
            r.mask_3D(lon, lat, drop=False, method="shapely", wrap_lon=wrap_val, as_numpy=True),
        )


def test_seam_crossing_wrap_lon_rectilinear_all_touched_min_frac_and_sparse() -> None:
    """Seam-crossing wrap_lon=180/360 preserves rectilinear monotonicity across all_touched, min_frac, and sparse."""
    r = rmx.Regions([_box(-10.0, 0.0, 10.0, 10.0)], numbers=[1], names=["Prime"], abbrevs=["PM"])
    lon_360 = np.array([5.0, 175.0, 185.0, 355.0], dtype=np.float64)
    lon_180 = np.array([-175.0, -5.0, 5.0, 175.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)

    for lon_arr, wrap_val in ((lon_360, 180), (lon_180, 360)):
        np.testing.assert_array_equal(
            r.mask(lon_arr, lat, all_touched=True, wrap_lon=wrap_val, as_numpy=True),
            r.mask(lon_arr, lat, all_touched=True, wrap_lon=True, as_numpy=True),
        )
        np.testing.assert_array_equal(
            r.mask(lon_arr, lat, min_frac=0.25, wrap_lon=wrap_val, as_numpy=True),
            r.mask(lon_arr, lat, min_frac=0.25, wrap_lon=True, as_numpy=True),
        )
        np.testing.assert_array_equal(
            r.mask(lon_arr, lat, edge_rule="all_touched", wrap_lon=wrap_val, as_numpy=True),
            r.mask(lon_arr, lat, edge_rule="all_touched", wrap_lon=True, as_numpy=True),
        )
        np.testing.assert_array_equal(
            r.mask_3D(lon_arr, lat, drop=False, all_touched=True, wrap_lon=wrap_val, as_numpy=True),
            r.mask_3D(lon_arr, lat, drop=False, all_touched=True, wrap_lon=True, as_numpy=True),
        )
        np.testing.assert_array_equal(
            r.mask_3D(lon_arr, lat, drop=False, min_frac=0.25, wrap_lon=wrap_val, as_numpy=True),
            r.mask_3D(lon_arr, lat, drop=False, min_frac=0.25, wrap_lon=True, as_numpy=True),
        )
        np.testing.assert_array_equal(
            r.mask_3D(
                lon_arr, lat, drop=False, edge_rule="all_touched", wrap_lon=wrap_val, sparse=True
            ).to_dense_bool(),
            r.mask_3D(lon_arr, lat, drop=False, edge_rule="all_touched", wrap_lon=True, as_numpy=True),
        )
        np.testing.assert_array_equal(
            r.mask_3D(lon_arr, lat, drop=False, min_frac=0.25, wrap_lon=wrap_val, bitpacked=True).unpack(),
            r.mask_3D(lon_arr, lat, drop=False, min_frac=0.25, wrap_lon=True, as_numpy=True),
        )
        sp_frac = r.mask_3D_frac(lon_arr, lat, wrap_lon=wrap_val, sparse=True)
        np.testing.assert_allclose(
            sp_frac.to_dense_frac(),
            r.mask_3D_frac(lon_arr, lat, drop=False, wrap_lon=True, as_numpy=True),
            atol=1e-6,
        )


def test_seam_crossing_wrap_lon_dask_frac_and_reducers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seam-crossing wrap_lon=180/360 stays lazy in Dask mask_3D_frac and matches wrap_lon=True in reducers."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")
    import regionmaskx.coords as coords_mod

    r = rmx.Regions([_box(-10.0, 0.0, 10.0, 10.0)], numbers=[1], names=["Prime"], abbrevs=["PM"])
    lon = np.array([5.0, 175.0, 185.0, 355.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)
    data = xr.DataArray(
        da.from_array(np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float64), chunks=(1, 2)),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    dask_calls = 0
    orig_dask_rect = coords_mod.dask_mask_rectilinear

    def _spy_dask_rect(*args: object, **kwargs: object) -> object:
        nonlocal dask_calls
        dask_calls += 1
        return orig_dask_rect(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("regionmaskx.core.dask_mask_rectilinear", _spy_dask_rect)

    mfrac = r.mask_3D_frac(data, drop=False, wrap_lon=180)
    assert dask_calls == 1
    assert hasattr(mfrac.data, "chunks")
    assert mfrac.chunksizes == {"region": (1,), "lat": (1,), "lon": (2, 2)}
    np.testing.assert_array_equal(mfrac.coords["lon"].values, lon)
    np.testing.assert_allclose(
        mfrac.compute().values,
        r.mask_3D_frac(lon, lat, drop=False, wrap_lon=True, as_numpy=True),
        atol=1e-6,
    )

    # Fractional/area/all_touched reducers match wrap_lon=True across seam-crossing wrap_lon=180
    np_data = data.compute().values
    plan_180 = r.compile_reducer(lon, lat, fractional=True, wrap_lon=180)
    plan_true = r.compile_reducer(lon, lat, fractional=True, wrap_lon=True)
    np.testing.assert_allclose(plan_180.mean(np_data), plan_true.mean(np_data), atol=1e-12)
    np.testing.assert_allclose(plan_180.sum(np_data), plan_true.sum(np_data), atol=1e-12)

    np.testing.assert_allclose(
        r.regional_mean(np_data, lon, lat, fractional=True, wrap_lon=180),
        r.regional_mean(np_data, lon, lat, fractional=True, wrap_lon=True),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        r.regional_sum(np_data, lon, lat, weights="area", wrap_lon=180),
        r.regional_sum(np_data, lon, lat, weights="area", wrap_lon=True),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        r.regional_area_km2(lon, lat, fractional=True, wrap_lon=180),
        r.regional_area_km2(lon, lat, fractional=True, wrap_lon=True),
        atol=1e-12,
    )
    dask_mean = r.regional_mean(data, fractional=True, wrap_lon=180)
    assert hasattr(dask_mean.data, "chunks")
    np.testing.assert_allclose(
        dask_mean.compute().values,
        r.regional_mean(np_data, lon, lat, fractional=True, wrap_lon=True),
        atol=1e-12,
    )


def test_oneregion_masking_signature_parity() -> None:
    """_OneRegion masking methods accept positional regionmask arguments consistently with Regions."""
    r = _sample_regions()
    one = r[10]
    lon = np.array([350.0, 15.0, 50.0], dtype=np.float64)
    lat = np.array([5.0, 15.0], dtype=np.float64)

    np.testing.assert_array_equal(
        one.mask(lon, lat, "rasterize", 180, "names", False, as_numpy=True),
        r[[10]].mask(lon, lat, "rasterize", 180, "names", False, as_numpy=True),
    )
    np.testing.assert_array_equal(
        one.mask_3D(lon, lat, False, "shapely", 360, False, as_numpy=True),
        r[[10]].mask_3D(lon, lat, False, "shapely", 360, False, as_numpy=True),
    )
    np.testing.assert_allclose(
        one.mask_3D_frac_approx(lon[:2], lat, False, 180, False, as_numpy=True),
        r[[10]].mask_3D_frac_approx(lon[:2], lat, False, 180, False, as_numpy=True),
        atol=1e-12,
    )
