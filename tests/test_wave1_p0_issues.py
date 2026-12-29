"""Wave 1 tests covering P0 issues #21, #22, #23, #24, #32, #33 and upstream PR #663."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from regionmaskx import RegionGroupBy, Regions, defined_regions, register_provider


def _two_box_regions() -> Regions:
    box_a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    box_b = np.array([[20.0, 0.0], [30.0, 0.0], [30.0, 10.0], [20.0, 10.0], [20.0, 0.0]])
    return Regions(
        [box_a, box_b],
        numbers=[1, 2],
        names=["Alpha", "Beta"],
        abbrevs=["ALP", "BET"],
        iso_a3s=["AAA", "BBB"],
        name="two_boxes",
        overlap=False,
    )


def _rect_grid() -> tuple[np.ndarray, np.ndarray]:
    lon = np.array([2.5, 7.5, 22.5, 27.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    return lon, lat


def test_min_valid_frac_thresholding_across_paths() -> None:
    """#21: Enforce valid-weight fraction thresholds across plans, fastpaths, and Dask."""
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask.array")
    regs = _two_box_regions()
    lon, lat = _rect_grid()

    # Region 1 (Alpha): 4 cells; set 1 cell to NaN => 0.75 unweighted coverage
    # Region 2 (Beta): 4 cells; set 3 cells to NaN => 0.25 unweighted coverage
    arr = np.array(
        [
            [
                [10.0, 20.0, 100.0, np.nan],
                [30.0, np.nan, np.nan, np.nan],
            ],
            [
                [1.0, 2.0, 5.0, 6.0],
                [3.0, 4.0, 7.0, 8.0],
            ],
        ],
        dtype=np.float64,
    )
    da = xr.DataArray(
        arr,
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        name="tas",
    )

    plan = regs.compile_reducer(da)
    assert np.allclose(plan.region_total_weights, [4.0, 4.0])

    # Threshold 0.5: Alpha passes (0.75 >= 0.5), Beta fails at t=0 (0.25 < 0.5) but passes at t=1 (1.0)
    mean_50 = regs.regional_mean(da, min_valid_frac=0.5)
    assert np.isclose(mean_50.values[0, 0], 20.0)
    assert np.isnan(mean_50.values[0, 1])
    assert np.isclose(mean_50.values[1, 0], 2.5)
    assert np.isclose(mean_50.values[1, 1], 6.5)

    # Count stays valid cell count even when threshold fails
    cnt_50 = plan.count(da, min_valid_frac=0.5)
    assert np.allclose(cnt_50.values, [[3.0, 1.0], [4.0, 4.0]])

    # Threshold 0.8: Alpha fails at t=0 (0.75 < 0.8) across std/var/min/max/quantile too
    for meth in ("mean", "sum", "std", "var", "min", "max", "quantile"):
        res = getattr(plan, meth)(arr, min_valid_frac=0.8)
        assert np.isnan(res[0, 0])
        assert np.isnan(res[0, 1])
        assert np.isfinite(res[1, 0])
        assert np.isfinite(res[1, 1])

    # Single-region view and float32 contiguous + strided slices match
    one_alpha = regs[1].regional_mean(da, min_valid_frac=0.5)
    assert np.allclose(one_alpha.values[:, 0], mean_50.values[:, 0], equal_nan=True)

    f32_strided = np.asfortranarray(arr.astype(np.float32))[::-1]
    res_strided = plan.mean(f32_strided, min_valid_frac=0.5)
    assert np.isnan(res_strided[1, 1])
    assert np.isclose(res_strided[1, 0], 20.0, rtol=1e-5)

    # Curvilinear & unstructured direct paths + fractional path
    lon2d, lat2d = np.meshgrid(lon, lat)
    curv_res = regs.regional_mean(arr, lon2d, lat2d, min_valid_frac=0.5)
    assert np.allclose(curv_res, mean_50.values, equal_nan=True)

    unstr_res = regs.regional_mean(
        arr.reshape(2, -1),
        lon2d.ravel(),
        lat2d.ravel(),
        unstructured=True,
        min_valid_frac=0.5,
    )
    assert np.allclose(unstr_res, mean_50.values, equal_nan=True)

    # Multi-spatial-chunk Dask DataArray stays lazy and matches eager result
    da_dask = da.chunk({"time": 1, "lat": 1, "lon": 2})
    assert dask.is_dask_collection(da_dask.data)
    lazy_50 = regs.regional_mean(da_dask, min_valid_frac=0.5)
    assert dask.is_dask_collection(lazy_50.data)
    assert np.allclose(lazy_50.compute().values, mean_50.values, equal_nan=True)

    with pytest.raises(ValueError):
        plan.mean(arr, min_valid_frac=1.5)
    with pytest.raises(ValueError):
        plan.mean(arr, min_valid_frac=np.nan)
    with pytest.raises(TypeError):
        plan.mean(arr, min_valid_frac=True)  # type: ignore[arg-type]


def test_reduce_multi_and_regional_stats_single_pass() -> None:
    """#22: Multi-stat single-pass aggregation matches per-stat calls across backends."""
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask.array")
    regs = _two_box_regions()
    lon, lat = _rect_grid()

    arr = np.array(
        [
            [[10.0, 20.0, 100.0, np.nan], [30.0, 40.0, 200.0, 300.0]],
            [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]],
        ],
        dtype=np.float64,
    )
    da = xr.DataArray(
        arr,
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        name="tas",
    )
    plan = regs.compile_reducer(da, weights="cos_lat")
    specs = ["mean", "std", "var", "min", "max", "count", "median", ("quantile", 0.9)]

    stats_xr = plan.reduce_multi(da, specs, ddof=1, min_valid_frac=0.5)
    assert isinstance(stats_xr, xr.Dataset)
    assert set(stats_xr.data_vars) == {"mean", "std", "var", "min", "max", "count", "median", "q90"}
    assert np.allclose(stats_xr["mean"].values, plan.mean(da, min_valid_frac=0.5).values, equal_nan=True)
    assert np.allclose(
        stats_xr["std"].values, plan.std(da, ddof=1, min_valid_frac=0.5).values, equal_nan=True
    )
    assert np.allclose(
        stats_xr["var"].values, plan.var(da, ddof=1, min_valid_frac=0.5).values, equal_nan=True
    )
    assert np.allclose(stats_xr["min"].values, plan.min(da, min_valid_frac=0.5).values, equal_nan=True)
    assert np.allclose(stats_xr["max"].values, plan.max(da, min_valid_frac=0.5).values, equal_nan=True)
    assert np.allclose(stats_xr["count"].values, plan.count(da, min_valid_frac=0.5).values, equal_nan=True)
    assert np.allclose(
        stats_xr["median"].values, plan.quantile(da, 0.5, min_valid_frac=0.5).values, equal_nan=True
    )
    assert np.allclose(
        stats_xr["q90"].values, plan.quantile(da, 0.9, min_valid_frac=0.5).values, equal_nan=True
    )

    # Regions.regional_stats + _OneRegion.regional_stats + NumPy dict output
    reg_stats = regs.regional_stats(da, weights="cos_lat", stats=specs, ddof=1, min_valid_frac=0.5)
    for k in stats_xr.data_vars:
        assert np.allclose(reg_stats[k].values, stats_xr[k].values, equal_nan=True)

    np_stats = plan.stats(arr.astype(np.float32), ["mean", "p95"], min_valid_frac=0.5)
    assert isinstance(np_stats, dict)
    assert np.allclose(np_stats["mean"], stats_xr["mean"].values, rtol=1e-5, equal_nan=True)
    assert np.allclose(
        np_stats["p95"], plan.quantile(arr, 0.95, min_valid_frac=0.5), rtol=1e-5, equal_nan=True
    )

    # Dataset input prefixes variable names
    ds = xr.Dataset({"tas": da, "pr": da * 2.0})
    ds_stats = regs.regional_stats(ds, stats=["mean", "count"])
    assert {"tas_mean", "tas_count", "pr_mean", "pr_count"} <= set(ds_stats.data_vars)
    assert np.allclose(ds_stats["pr_mean"].values, 2.0 * ds_stats["tas_mean"].values, equal_nan=True)

    # Dask lazy reduce_multi returns a lazy xr.Dataset whose compute() matches eager
    lazy_stats = regs.regional_stats(
        da.chunk({"time": 1, "lat": 1, "lon": 2}),
        weights="cos_lat",
        stats=["mean", "std", "min", "max", "q90"],
        ddof=1,
        min_valid_frac=0.5,
    )
    assert isinstance(lazy_stats, xr.Dataset)
    assert dask.is_dask_collection(lazy_stats["mean"].data)
    computed = lazy_stats.compute()
    for k in ("mean", "std", "min", "max", "q90"):
        assert np.allclose(computed[k].values, stats_xr[k].values, equal_nan=True)

    one_stats = regs[2].regional_stats(da, stats=["mean", "count"])
    assert one_stats.sizes["region"] == 1


def test_masked_array_support_and_coordinate_validation() -> None:
    """#23 & PR #663: MaskedArray data masking + explicit TypeError on non-numeric coords."""
    regs = _two_box_regions()
    lon, lat = _rect_grid()

    raw = np.array([[10.0, 20.0, 100.0, 999.0], [30.0, 40.0, 999.0, 999.0]], dtype=np.float64)
    mask = np.array([[False, False, False, True], [False, False, True, True]])
    ma_f64 = np.ma.masked_array(raw, mask=mask)
    ma_f32 = np.ma.masked_array(raw.astype(np.float32), mask=mask)
    ma_i32 = np.ma.masked_array(raw.astype(np.int32), mask=mask)

    expected = np.array([25.0, 100.0])
    assert np.allclose(regs.regional_mean(ma_f64, lon, lat), expected)
    assert np.allclose(regs.regional_mean(ma_f32, lon, lat), expected, rtol=1e-5)
    assert np.allclose(regs.regional_mean(ma_i32, lon, lat), expected)

    plan = regs.compile_reducer(lon, lat)
    assert np.allclose(plan.mean(ma_f64), expected)
    assert np.allclose(plan.reduce_multi(ma_f64, ["mean", "count"])["count"], [4.0, 1.0])
    assert np.allclose(regs.groupby(ma_f64, lon, lat).mean(), expected)

    # Masked coordinates never leak underlying coordinate values: strict helper rejects them
    # and rectilinear/swath masking fills masked coordinates as NaN (unmasked -1).
    from regionmaskx.coords import _as_f64_contiguous

    bad_lon = np.ma.masked_array(lon, mask=[True, False, False, False])
    with pytest.raises(ValueError, match="masked"):
        _as_f64_contiguous(bad_lon, "lon")
    m_bad = regs.mask(bad_lon, lat, as_numpy=True)
    assert np.all(m_bad[:, 0] == -1)
    assert np.all(m_bad[:, 1] == 1)

    # PR #663: non-numeric coordinates raise explicit TypeError
    with pytest.raises(TypeError):
        regs.mask("not_a_coord")
    with pytest.raises(TypeError):
        regs.mask(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        regs.mask(["a", "b"], [0.0, 1.0])
    with pytest.raises(TypeError):
        regs.mask([True, False], [0.0, 1.0])


def test_region_groupby_api_and_migration_docs() -> None:
    """#32: RegionGroupBy parity + migration guide int16 -1 sentinel documentation."""
    xr = pytest.importorskip("xarray")
    regs = _two_box_regions()
    lon, lat = _rect_grid()
    arr = np.array(
        [
            [[10.0, 20.0, 100.0, 200.0], [30.0, 40.0, 300.0, 400.0]],
            [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]],
        ],
        dtype=np.float64,
    )
    da = xr.DataArray(
        arr,
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        name="tas",
    )

    gb = regs.groupby(da, weights="cos_lat")
    assert isinstance(gb, RegionGroupBy)
    assert len(gb) == 2
    assert np.allclose(gb.mean().values, regs.regional_mean(da, weights="cos_lat").values)
    assert np.allclose(gb.sum().values, regs.regional_sum(da, weights="cos_lat").values)
    assert np.allclose(gb.count().values, regs.regional_count(da).values)
    assert np.allclose(gb.std(ddof=1).values, regs.regional_std(da, ddof=1, weights="cos_lat").values)
    assert np.allclose(gb.var(ddof=1).values, regs.regional_var(da, ddof=1, weights="cos_lat").values)
    assert np.allclose(gb.min().values, regs.regional_min(da).values)
    assert np.allclose(gb.max().values, regs.regional_max(da).values)
    assert np.allclose(gb.quantile(0.9).values, regs.regional_quantile(da, 0.9, weights="cos_lat").values)
    assert np.allclose(gb.median().values, regs.regional_quantile(da, 0.5, weights="cos_lat").values)
    assert np.allclose(gb.agg("mean").values, gb.mean().values)

    agg_ds = gb.agg(["mean", "std", "min", "max"])
    assert isinstance(agg_ds, xr.Dataset)
    assert set(agg_ds.data_vars) == {"mean", "std", "min", "max"}
    assert np.allclose(agg_ds["mean"].values, gb.mean().values)

    one_gb = regs[1].groupby(da)
    assert np.allclose(one_gb.mean().values[:, 0], [25.0, 2.5])

    mig_path = Path(__file__).resolve().parents[1] / "docs" / "migration.md"
    mig_text = mig_path.read_text(encoding="utf-8")
    assert "regions.groupby" in mig_text
    assert "!= -1" in mig_text


def test_region_ids_natural_earth_v4_1_0_and_10m_provider() -> None:
    """#33: region_ids mapping, natural_earth_v4_1_0 fallback, and 10m provider hook."""
    regs = _two_box_regions()
    rids = regs.region_ids
    assert rids[1] == 1
    assert rids["ALP"] == 1
    assert rids["Alpha"] == 1
    assert rids["AAA"] == 1
    assert rids[2] == 2
    assert rids["BET"] == 2

    ne4 = defined_regions.natural_earth_v4_1_0
    c110 = ne4.countries_110
    assert len(c110) > 100

    # Custom 10m provider registration works seamlessly and missing 10m gives actionable KeyError
    custom = _two_box_regions()
    register_provider("natural_earth_v5_1_2.countries_10", lambda: custom)
    try:
        loaded = defined_regions.natural_earth.countries_10
        assert loaded is custom
    finally:
        from regionmaskx import defined as _def

        _def._CUSTOM_PROVIDERS.pop("natural_earth_v5_1_2.countries_10", None)
        _def._CACHE.pop("provider:natural_earth_v5_1_2.countries_10", None)

    with pytest.raises(KeyError, match="register_provider"):
        _ = defined_regions.natural_earth_v5_1_2.us_states_10


def test_core_subpackage_shims_and_strict_lazy_imports() -> None:
    """#24/#33: Subpackage compatibility shims work cleanly with zero eager heavy imports."""
    from regionmaskx.core import mask as core_mask
    from regionmaskx.core import options as core_options
    from regionmaskx.core import plot as core_plot
    from regionmaskx.core import regions as core_regions
    from regionmaskx.core import utils as core_utils

    assert core_regions.Regions is Regions
    assert core_regions.RegionGroupBy is RegionGroupBy
    assert callable(core_utils.flatten_3D_mask)
    assert callable(core_mask.mask_geopandas)
    assert callable(core_options.get_options)
    assert "plot_regions_axes" in dir(core_plot)

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(root / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys; sys.dont_write_bytecode = True; "
        "import regionmaskx; "
        "from regionmaskx.core.regions import Regions; "
        "from regionmaskx.core.plot import clip_by_region; "
        "heavy = {'xarray','pandas','geopandas','shapely','matplotlib','cartopy','dask'}; "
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


def test_build_wheels_workflow_linux_aarch64_and_subpackage_allowlist() -> None:
    """#24/#45: CI workflow targets Linux aarch64, allows regionmaskx/core/*.py, and verifies 35 wheels."""
    wf_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "build-wheels.yml"
    text = wf_path.read_text(encoding="utf-8")
    assert "ubuntu-24.04-arm" in text
    assert "manylinux2014_aarch64" in text
    assert "cp314-cp314t" in text
    assert "len(whls) == 35" in text

    pat_matches = re.findall(r'allow = re\.compile\(\s*r"([^"]+)"\s*\)', text)
    assert len(pat_matches) >= 3
    for pat_str in pat_matches:
        rx = re.compile(pat_str)
        assert rx.match("regionmaskx/__init__.py")
        assert rx.match("regionmaskx/core/__init__.py")
        assert rx.match("regionmaskx/core/regions.py")
        assert rx.match("regionmaskx/core/plot.py")
        assert not rx.match("regionmaskx/extra.sh")
