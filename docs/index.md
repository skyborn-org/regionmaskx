# regionmaskx

**regionmaskx** is a pure-Rust drop-in replacement for `regionmask` built for `xarray`, `NumPy`, `Dask`, and unstructured climate and Earth-observation grids (Python `>= 3.10`). It removes C/C++ geospatial dependencies (`GDAL`, `GEOS`, `PROJ`, `rasterio`, `shapely`, `pooch`), ships 16 offline `RMXR` v2 built-in region packs inside a `< 4 MiB` wheel, computes exact analytical fractional overlap (`mask_3D_frac`), and executes fused Rayon-parallel regional reductions directly in Rust with the Python GIL released.

## User & Technical Guides

- [Migrating from `regionmask` to `regionmaskx`](migration.md)
- [Curvilinear, Unstructured, and Native HEALPix Grids](unstructured_and_healpix.md)
- [China Standard Boundaries, Custom Packs, and Cartography](china_boundaries_and_packs.md)
- [Benchmarks & Performance Methodology](benchmarks.md)

## Key Capabilities

- **Zero C Geospatial Runtime**: Powered by four pure-Rust crates (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, `regionmaskx-py`) with `numpy` as the only required Python dependency.
- **RMXR v2 Lazy Offline Built-In Registry (16 Datasets)**: Bundles `giorgi`, `srex`, `prudence`, `climate_indices`, `continents`, `htap`, IPCC `ar6` (`all`, `land`, `ocean`), and Natural Earth `110m`/`50m` (`v5_1_2` and `v5_0_0`) in a `<= 1.5 MiB` `zstd -19` binary pack with a per-dataset Table of Contents (TOC), BLAKE3 checksums, and sub-millisecond lazy per-dataset decoding.
- **Compact Memory Representation**: Defaults to `int16` 2D masks (`-1` outside regions, `4×` smaller than `float64` + `NaN`, auto-promoted to `int32` if needed, plus `dtype="str"` label arrays), `bool` 3D masks, CSR `SparseMask3D` (`sparse=True`), and Rust-native bounding-box pre-filtered `drop=True`.
- **Exact Analytical Fractional Overlap & `min_frac`**: Sutherland–Hodgman polygon-cell clipping in both `planar` and exact `spherical` (`y = sin(lat)`) area modes across `float32` and native `float64` (`< 1e-14` conservation), analytical 2D curvilinear quad-cell fractional overlap, and `min_frac` containment thresholds on `mask()` and `mask_3D()`.
- **Fused Regional Reductions & `ReductionPlan`**: Streams `regional_mean`, `regional_sum`, `regional_count`, `regional_std`, `regional_var`, `regional_min`, `regional_max`, and `regional_quantile` over contiguous or strided arrays without materializing `.where()` copies. Compile reusable plans once with `Regions.compile_reducer(...)` or `ReductionPlan.from_mask_array(...)`, and stream lazy Dask arrays via `dask.array.blockwise`.
- **Native HEALPix, Curvilinear & Unstructured Meshes**: Pure-Rust Gorski et al. (2005) HEALPix nested quadtree engine (`mask_healpix`, `healpix_centers`, `xdggs` / CF `crs` detection), `8×8` tile polygon-interior fast-fill for 2D curvilinear grids, and CF/ICON/MPAS/UGRID coordinate auto-detection.
- **Extensible Boundaries, `_OneRegion` & Cartographic Helpers**: Pure-Rust `.shp`, `.geojson`, WKB, and `__geo_interface__` ingestion, `compile_pack` to build `.rmx.zst` bundles, `regionmaskx.data_providers` plugin discovery, `_OneRegion` direct masking/reductions/plotting, `Regions.to_crs()`, `compare_regions()`, pure-Rust `gcj02_to_wgs84` / `wgs84_to_gcj02`, and lazy Matplotlib/Cartopy helpers (`clip_by_region`, `add_mini_axes`, `add_nine_dash_line`, `label_offset`).

## Installation

```bash
pip install regionmaskx
```

Optional extras:

```bash
pip install "regionmaskx[xarray]"      # xarray integration
pip install "regionmaskx[cf]"          # xarray + cf-xarray CF coordinate detection
pip install "regionmaskx[dask]"        # xarray + Dask lazy chunked workflows
pip install "regionmaskx[plot]"        # matplotlib, cartopy & shapely plotting / clip_by_region
pip install "regionmaskx[geopandas]"   # GeoDataFrame & shapely interop
pip install "regionmaskx[crs]"         # pyproj CRS reprojection (to_crs / grid_crs)
pip install "regionmaskx[all]"         # all optional dependencies
```

## Quick Start

```python
import numpy as np
import regionmaskx as rmx

countries = rmx.defined_regions.natural_earth.countries_110[["China", "India"]]
lon = np.linspace(-179.5, 179.5, 360)
lat = np.linspace(-89.5, 89.5, 180)

# Compact int16 mask (-1 outside regions)
mask_i16 = countries.mask(lon, lat)

# Exact analytical spherical fractional overlap (float64)
frac_3d = countries.mask_3D_frac(lon, lat, area_mode="spherical", dtype="float64")

# Fused regional weighted statistics without data.where() copies
data = np.random.default_rng(0).random((120, 180, 360), dtype=np.float32)
plan = countries.compile_reducer(lon, lat, weights="cos_lat")
ts_mean = plan.mean(data)
ts_std = plan.std(data, ddof=1)
ts_p90 = plan.quantile(data, 0.9)
```
