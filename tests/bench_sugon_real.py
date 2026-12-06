"""Parameterized benchmark comparing regionmaskx vs regionmask on real climate/satellite grids.

All dataset globs are supplied via CLI flags or environment variables (zero hardcoded private paths).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import time
from typing import Any

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402


def _peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def _time_fn(fn: Any, n_runs: int = 3) -> tuple[float, Any]:
    times: list[float] = []
    res = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return min(times), res


def bench_cesm2le(path_glob: str, n_runs: int) -> dict[str, Any]:
    import xarray as xr
    import regionmaskx as rmx

    files = sorted(glob.glob(path_glob))[:5]
    if not files:
        return {"status": "skipped", "reason": f"no files matched {path_glob!r}"}

    ds = xr.open_mfdataset(files, combine="by_coords", chunks=None)
    var_name = "AODVISdn" if "AODVISdn" in ds.data_vars else next(iter(ds.data_vars))
    da = ds[var_name].load()  # e.g. (time, lat, lon) float32

    countries_rmx = rmx.defined_regions.natural_earth_v5_1_2.countries_110[["China", "India"]]
    lat_w = np.cos(np.deg2rad(da["lat"].values))

    t_rmx, res_rmx = _time_fn(
        lambda: countries_rmx.regional_mean(da, weights=lat_w), n_runs=n_runs
    )

    out: dict[str, Any] = {
        "status": "ok",
        "shape": list(da.shape),
        "dtype": str(da.dtype),
        "regionmaskx_s": round(t_rmx, 5),
    }

    try:
        import regionmask

        countries_rm = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
        idx_cn = countries_rm.map_keys("China")
        idx_in = countries_rm.map_keys("India")
        sub_rm = countries_rm[[idx_cn, idx_in]]

        def _run_rm() -> np.ndarray:
            m3d = sub_rm.mask_3D(da)
            w = xr.DataArray(lat_w, dims=("lat",), coords={"lat": da["lat"]})
            return da.where(m3d).weighted(w).mean(["lat", "lon"]).values

        t_rm, res_rm = _time_fn(_run_rm, n_runs=n_runs)
        max_diff = float(np.nanmax(np.abs(res_rmx.values - res_rm)))
        out["regionmask_s"] = round(t_rm, 5)
        out["speedup"] = round(t_rm / max(t_rmx, 1e-9), 2)
        out["max_abs_diff"] = max_diff
    except ImportError:
        pass
    return out


def bench_seawifs(path_glob: str, n_runs: int) -> dict[str, Any]:
    import xarray as xr
    import regionmaskx as rmx

    files = sorted(glob.glob(path_glob))[:12]
    if not files:
        return {"status": "skipped", "reason": f"no files matched {path_glob!r}"}

    arrays = []
    lat_vals = None
    lon_vals = None
    for fp in files:
        ds = xr.open_dataset(fp)
        vname = next(v for v in ds.data_vars if ds[v].ndim == 2)
        arrays.append(ds[vname].values)
        if lat_vals is None:
            lat_key = "latitude" if "latitude" in ds.coords else "lat"
            lon_key = "longitude" if "longitude" in ds.coords else "lon"
            lat_vals = ds[lat_key].values
            lon_vals = ds[lon_key].values
        ds.close()

    stack = np.stack(arrays, axis=0)
    countries_rmx = rmx.defined_regions.natural_earth_v5_1_2.countries_110[["China", "India"]]
    t_rmx, res_rmx = _time_fn(
        lambda: countries_rmx.regional_mean(stack, lon_vals, lat_vals, weights="cos_lat"),
        n_runs=n_runs,
    )

    out: dict[str, Any] = {
        "status": "ok",
        "shape": list(stack.shape),
        "dtype": str(stack.dtype),
        "regionmaskx_s": round(t_rmx, 5),
    }

    try:
        import regionmask

        countries_rm = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
        sub_rm = countries_rm[[countries_rm.map_keys("China"), countries_rm.map_keys("India")]]
        da = xr.DataArray(
            stack,
            dims=("time", "lat", "lon"),
            coords={"lat": lat_vals, "lon": lon_vals},
        )
        w = xr.DataArray(np.cos(np.deg2rad(lat_vals)), dims=("lat",), coords={"lat": lat_vals})

        def _run_rm() -> np.ndarray:
            m3d = sub_rm.mask_3D(da)
            return da.where(m3d).weighted(w).mean(["lat", "lon"]).values

        t_rm, res_rm = _time_fn(_run_rm, n_runs=n_runs)
        out["regionmask_s"] = round(t_rm, 5)
        out["speedup"] = round(t_rm / max(t_rmx, 1e-9), 2)
        out["max_abs_diff"] = float(np.nanmax(np.abs(res_rmx - res_rm)))
    except ImportError:
        pass
    return out


def bench_modis(path_glob: str, n_runs: int) -> dict[str, Any]:
    import xarray as xr
    import regionmaskx as rmx

    files = sorted(glob.glob(path_glob))[:3]
    if not files:
        return {"status": "skipped", "reason": f"no files matched {path_glob!r}"}

    ds = xr.open_dataset(files[0])
    vname = next(
        v
        for v in ds.data_vars
        if set(ds[v].dims) >= {"Latitude", "Longitude"} or set(ds[v].dims) >= {"lat", "lon"}
    )
    da = ds[vname].load()

    countries_rmx = rmx.defined_regions.natural_earth_v5_1_2.countries_110[["China", "India"]]
    t_rmx, res_rmx = _time_fn(
        lambda: countries_rmx.regional_mean(da, weights="cos_lat"),
        n_runs=n_runs,
    )

    out: dict[str, Any] = {
        "status": "ok",
        "shape": list(da.shape),
        "dims": list(da.dims),
        "dtype": str(da.dtype),
        "regionmaskx_s": round(t_rmx, 5),
    }

    try:
        import regionmask

        countries_rm = regionmask.defined_regions.natural_earth_v5_0_0.countries_110
        sub_rm = countries_rm[[countries_rm.map_keys("China"), countries_rm.map_keys("India")]]
        lat_name = "Latitude" if "Latitude" in da.coords else "lat"
        lon_name = "Longitude" if "Longitude" in da.coords else "lon"
        w = xr.DataArray(
            np.cos(np.deg2rad(da[lat_name].values)),
            dims=(lat_name,),
            coords={lat_name: da[lat_name]},
        )

        def _run_rm() -> np.ndarray:
            m3d = sub_rm.mask_3D(da[lon_name], da[lat_name])
            return da.where(m3d).weighted(w).mean([lat_name, lon_name]).values

        t_rm, res_rm = _time_fn(_run_rm, n_runs=n_runs)
        out["regionmask_s"] = round(t_rm, 5)
        out["speedup"] = round(t_rm / max(t_rmx, 1e-9), 2)
        out["max_abs_diff"] = float(np.nanmax(np.abs(res_rmx.values - res_rm)))
    except ImportError:
        pass
    return out


def bench_synthetic_highres_and_unstructured(n_runs: int) -> dict[str, Any]:
    import regionmaskx as rmx

    ar6 = rmx.defined_regions.ar6.all
    lon_hr = np.linspace(-179.95, 179.95, 3600)
    lat_hr = np.linspace(-89.95, 89.95, 1800)

    t_mask2d, m2d = _time_fn(lambda: ar6.mask(lon_hr, lat_hr, as_numpy=True), n_runs=n_runs)
    t_frac, mfrac = _time_fn(
        lambda: ar6.mask_3D_frac(lon_hr[:720], lat_hr[:360], as_numpy=True), n_runs=n_runs
    )

    rng = np.random.default_rng(42)
    lon_u = rng.uniform(-180.0, 180.0, 200_000)
    lat_u = rng.uniform(-90.0, 90.0, 200_000)
    t_unstr, mu = _time_fn(
        lambda: ar6.mask(lon_u, lat_u, unstructured=True, as_numpy=True), n_runs=n_runs
    )

    return {
        "highres_0p1deg_2d_s": round(t_mask2d, 5),
        "highres_0p1deg_nbytes": int(m2d.nbytes),
        "frac_3d_360x720_s": round(t_frac, 5),
        "frac_3d_shape": list(mfrac.shape),
        "unstructured_200k_s": round(t_unstr, 5),
        "unstructured_hit_rate": round(float(np.mean(mu >= 0)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark regionmaskx on real/high-res grids")
    parser.add_argument(
        "--cesm-glob",
        default=os.environ.get("REGIONMASKX_BENCH_CESM_GLOB", ""),
        help="Glob pattern for CESM2LE NetCDF files",
    )
    parser.add_argument(
        "--seawifs-glob",
        default=os.environ.get("REGIONMASKX_BENCH_SEAWIFS_GLOB", ""),
        help="Glob pattern for SeaWiFS HDF5 files",
    )
    parser.add_argument(
        "--modis-glob",
        default=os.environ.get("REGIONMASKX_BENCH_MODIS_GLOB", ""),
        help="Glob pattern for MODIS NetCDF files",
    )
    parser.add_argument("--n-runs", type=int, default=3, help="Number of timed repetitions")
    parser.add_argument("--out-json", default="", help="Optional JSON output path")
    args = parser.parse_args()

    import regionmaskx as rmx

    t0 = time.perf_counter()
    _ = rmx.defined_regions.natural_earth_v5_1_2.countries_110
    load_s = time.perf_counter() - t0

    results: dict[str, Any] = {
        "version": rmx.__version__,
        "load_countries_110_s": round(load_s, 6),
        "synthetic": bench_synthetic_highres_and_unstructured(args.n_runs),
    }
    if args.cesm_glob:
        results["cesm2le"] = bench_cesm2le(args.cesm_glob, args.n_runs)
    if args.seawifs_glob:
        results["seawifs"] = bench_seawifs(args.seawifs_glob, args.n_runs)
    if args.modis_glob:
        results["modis"] = bench_modis(args.modis_glob, args.n_runs)
    results["peak_rss_mib"] = round(_peak_rss_mib(), 2)

    payload = json.dumps(results, indent=2)
    print(payload)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(payload + "\n")


if __name__ == "__main__":
    main()
