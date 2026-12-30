<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/regionmaskx-wordmark-dark.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/regionmaskx-wordmark.svg" alt="REGIONMASKX" height="32" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/regionmaskx-logo.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/regionmaskx-logo.svg" alt="regionmaskx emblem" width="112" height="112" />
  </picture>
</p>

<h1 align="center">regionmaskx</h1>

<p align="center">
  <strong>Pure-Rust drop-in <code>regionmask</code> replacement for xarray, NumPy, Dask, and unstructured climate grids.</strong><br />
  <sub>Exact analytical fractional overlap, compact <code>int16</code> / CSR / <code>str</code> masks, zero GDAL/GEOS dependencies, 16 offline <code>RMXR</code> v2 datasets, native HEALPix, and fused regional reductions (Python &ge; 3.10).</sub>
</p>

<p align="center">
  <a href="https://pypi.org/project/regionmaskx/"><img src="https://img.shields.io/pypi/v/regionmaskx?style=flat-square&color=1E6AF5" alt="PyPI" /></a>
  <a href="https://github.com/skyborn-org/regionmaskx/actions/workflows/ci.yml"><img src="https://github.com/skyborn-org/regionmaskx/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/skyborn-org/regionmaskx/actions/workflows/security.yml"><img src="https://github.com/skyborn-org/regionmaskx/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://github.com/skyborn-org/regionmaskx/actions/workflows/build-wheels.yml"><img src="https://github.com/skyborn-org/regionmaskx/actions/workflows/build-wheels.yml/badge.svg" alt="Build Wheels" /></a>
  <a href="https://regionmaskx.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-036BA0?style=flat-square" alt="docs: Read the Docs" /></a>
  <img src="https://img.shields.io/badge/macOS_%C2%B7_Linux_%C2%B7_Windows-101014?style=flat-square" alt="macOS · Linux · Windows" />
  <a href="https://github.com/skyborn-org/regionmaskx/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569?style=flat-square" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <a href="https://regionmaskx.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#datasets">16 Offline Datasets</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#skyborn-ecosystem">Ecosystem</a> ·
  <a href="#license-attribution">License</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/regionmaskx-demo.gif" alt="regionmaskx overview — pure-Rust spatial masking, analytical fractional overlap, HEALPix quadtree, and fused zonal stats" width="100%" />
</p>
<p align="center">
  <sub><i>22.50 s launch film showcase — <a href="https://github.com/skyborn-org/regionmaskx/blob/main/docs/assets/regionmaskx-promo.mp4">watch 1080p60 MP4 with soundtrack</a></i></sub>
</p>

---

<a id="highlights"></a>
## Highlights

- **Zero C/GDAL/GEOS Runtime Dependencies**: Powered by a 4-crate pure-Rust workspace (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, `regionmaskx-py`) inside a `< 4 MiB` wheel (`cp310–cp315`, 30 cross-platform wheels including Linux `x86_64` + `aarch64`), with `numpy` as the only required Python dependency and strict PEP 562 lazy imports (`~13.6 ms` cold import).
- **16-Dataset Offline `RMXR` v2 Region Registry**: Ships `giorgi`, `srex`, `prudence`, `climate_indices` (11 NOAA/WMO indices), `continents` (7), `htap` (15 Tier-1 receptor regions), IPCC `ar6` (`all`, `land`, `ocean`), and Natural Earth `110m`/`50m` (`v5_1_2` and `v5_0_0`) in a single `<= 1.5 MiB` `RMXR` v2 `zstd -19` pack with a per-dataset Table of Contents (TOC), BLAKE3 checksums, and sub-millisecond lazy decoding (`< 0.6 ms`).
- **Low-Memory Masks, `min_frac` & Native `drop=True`**:
  - 2D masks default to `int16` (`-1` sentinel, `4×` smaller than `float64` + `NaN`), with `int32` auto-promotion, `dtype="str"` label arrays, and opt-in `dtype="float64"` parity.
  - 3D masks return `bool` (`8×` smaller), CSR `SparseMask3D` (`sparse=True`), `index_coords=True` for `.sel(abbrevs=...)` / `.sel(names=...)`, or zero-copy 2-phase active `drop=True` pre-filtering.
  - `min_frac` threshold on `mask()` and `mask_3D()` selects strictly contained (`min_frac=1.0`) or majority-covered (`min_frac=0.5`) cells analytically in Rust.
- **Exact Analytical Fractional Overlap (`mask_3D_frac`)**: Sutherland–Hodgman polygon-cell clipping in `planar` and exact `spherical` (`y = sin(lat)`) modes across `float32` and native `float64` (`< 1e-14` conservation), plus analytical 2D curvilinear quad-cell fractional overlap (`lon_b`, `lat_b`).
- **Fused Regional Reductions, `compile_reducer` & `from_mask_array`**: Rayon-parallel, GIL-released reductions (`regional_mean`, `regional_sum`, `regional_count`, `regional_std`, `regional_var`, `regional_min`, `regional_max`, `regional_quantile`) supporting contiguous and strided `(..., lon, lat)` arrays, reusable `ReductionPlan` objects via `compile_reducer` or `ReductionPlan.from_mask_array`, per-grid `xarray.Dataset` plan sharing, and two-stage lazy Dask streaming (`dask.array.blockwise`).
- **Native HEALPix, Curvilinear & Unstructured Meshes**: Pure-Rust Gorski et al. (2005) HEALPix nested quadtree engine (`mask_healpix`, `healpix_centers`, `xdggs` / CF `crs` auto-detection — `zoom=10` `12.58M` cells in `507 ms` with `0` lon/lat alloc), `8×8` tile polygon-interior fast-fill for 2D curvilinear grids, N-D swath handling, NaN-safe non-rectilinear coordinates, and CF/ICON/MPAS/UGRID (`clon`/`clat`, `lonCell`/`latCell`, `face_lon`/`face_lat`, `node_lon`/`node_lat`, auto radian conversion) detection.
- **Zero-Copy Antimeridian, CRS & Spatial Diff**: Modular longitude wrapping (`-180..180` and `0..360`), `PoleMode` polar-cap support, exact `(lon_min, lon_max] × (lat_min, lat_max]` tie-breaking, lazy `Regions.to_crs()`, `compare_regions()` per-region IoU diagnostics, and `_OneRegion` direct masking, reductions, and plotting.
- **Custom Packs, China Cartography & Lazy Plotting**: Pure-Rust `.shp`, `.geojson`, WKB, and `__geo_interface__` ingestion, `compile_pack` (GeoJSON/Shapefile to `RMXR` v2 `.rmx.zst`), `regionmaskx.data_providers` plugins (`register_provider`), `+` / `.union()`, ambiguous-key disambiguation tables, pure-Rust `gcj02_to_wgs84` / `wgs84_to_gcj02`, and lazy Matplotlib/Cartopy helpers (`closed=True` borders, `transform`, `label_offset`, `clip_by_region`, `add_mini_axes`, `add_nine_dash_line`).

---

<a id="benchmarks"></a>
## Benchmarks

Measured against `regionmask 0.13.0` (`xarray 2026.2.0`, `numpy 2.4.2`) in isolated child processes on a 40-core `x86_64` Linux server (median of 3 runs; full methodology in [`docs/benchmarks.md`](https://github.com/skyborn-org/regionmaskx/blob/main/docs/benchmarks.md)):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/benchmarks.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/benchmarks.svg" alt="regionmaskx vs regionmask 0.13.0 speedup and peak RSS benchmarks" width="100%" />
  </picture>
</p>

| Workload | `regionmask 0.13.0` (Time / Peak RSS) | `regionmaskx` (Time / Peak RSS) | Speedup | RSS Saving |
| :--- | ---: | ---: | ---: | ---: |
| Model ensemble `(600, 192, 288)` `f32` · AR6 mean (58) | `22.906 s` / `17,152.4 MiB` | **`11.06 ms`** / **`629.8 MiB`** | **`2,070×`** | **`27.2×`** |
| Model ensemble `(600, 192, 288)` `f32` · AR6 `regional_std(ddof=1)` | `46.985 s` / `932.3 MiB` | **`23.61 ms`** / **`599.0 MiB`** | **`1,990×`** | `1.6×` |
| Model ensemble `(600, 192, 288)` `f32` · AR6 `regional_quantile(0.9)` | `22.648 s` / `616.3 MiB` | **`84.07 ms`** / **`598.7 MiB`** | **`269×`** | `1.0×` |
| `0.25° (721 × 1440)` `ar6.all` `mask_3D_frac` vs `frac_approx` | `35.769 s` / `13,273.5 MiB` | **`0.1459 s`** / **`576.1 MiB`** | **`245×`** | **`23.0×`** |
| `0.1°` transposed `(3, 3600, 1800)` `(t, lon, lat)` · CN + IN | `4.710 s` / `2,370.2 MiB` | **`28.96 ms`** / **`462.3 MiB`** | **`163×`** | **`5.1×`** |
| `0.1° (1801 × 3600)` `countries_50` (242) 2D `mask` | `1.1492 s` / `475.8 MiB` | **`20.4 ms`** / **`173.1 MiB`** | **`56×`** | `2.7×` |
| Native HEALPix `zoom=10` (`12.58M` cells, `nside=1024`) | — | **`507 ms`** / **`182.7 MiB`** | **`0` lon/lat alloc** | Quadtree |

---

<a id="quick-start"></a>
## Quick Start

```bash
pip install regionmaskx
```

```python
import numpy as np
import regionmaskx as rmx  # drop-in style replacement for regionmask

# Offline built-in regions (zero network / pooch / geopandas required)
countries = rmx.defined_regions.natural_earth_v5_1_2.countries_110
sub = countries[["China", "India"]]

lon = np.linspace(-179.5, 179.5, 360)
lat = np.linspace(-89.5, 89.5, 180)

# Compact int16 mask (-1 outside regions), string labels, or float64 NaN parity
mask_i16 = sub.mask(lon, lat)
mask_str = sub.mask(lon, lat, dtype="str", flag="abbrevs")
mask_strict = sub.mask(lon, lat, min_frac=1.0)  # strictly contained cells only

# Exact analytical spherical fractional overlap (float32, float64, or sparse CSR)
frac_3d = sub.mask_3D_frac(lon, lat, area_mode="spherical", dtype="float64")

# Reusable ReductionPlan + fused regional statistics (zero .where() copy)
data = np.random.default_rng(0).random((120, 180, 360), dtype=np.float32)
plan = sub.compile_reducer(lon, lat, weights="cos_lat")
ts_mean = plan.mean(data)               # shape (120, 2)
ts_std = plan.std(data, ddof=1)         # shape (120, 2)
ts_p90 = plan.quantile(data, 0.9)       # shape (120, 2)
```

### xarray, Lazy Dask, Native HEALPix & Custom Packs

```python
import xarray as xr
import regionmaskx as rmx

ar6 = rmx.defined_regions.ar6.land

# Works with DataArrays/Datasets in any dim order and streams lazily on Dask arrays
regional_ts = ar6.regional_mean(ds["var"], weights="cos_lat")

# Native HEALPix nested quadtree masking (zero lon/lat allocation)
hp_mask = ar6.mask_healpix(nside=1024, nest=True)

# Single-region _OneRegion masking, reduction, and plotting directly
china_mean = rmx.defined_regions.natural_earth.countries_110["China"].regional_mean(ds["var"], weights="cos_lat")

# Pure-Rust file loading & RMXR v2 pack compilation (no GDAL/GeoPandas needed)
custom = rmx.Regions.from_file("boundaries.geojson")
combined = custom + rmx.defined_regions.climate_indices[["Nino 3.4", "PDO"]]
rmx.compile_pack("boundaries_gcj02.geojson", "custom.rmx.zst", dataset_id="custom.reg", gcj02_to_wgs84=True)
```

For full interactive examples and API documentation, see the [Documentation on Read the Docs](https://regionmaskx.readthedocs.io/en/latest/).

---

<a id="datasets"></a>
## 16 Offline `RMXR` v2 Built-In Datasets

| Dataset ID / Attribute | Regions | Category | Coverage & Notes |
| :--- | ---: | :--- | :--- |
| `giorgi` | `21` | Climate | Giorgi & Francisco (2000) subcontinental climate regions |
| `srex` | `26` | Climate | IPCC SREX (Seneviratne et al., 2012) extreme event regions |
| `prudence` | `8` | Climate | PRUDENCE European regions (`overlap=True`) |
| `climate_indices` | `11` | Oscillations | NOAA/WMO indices: Nino 1+2, 3, 3.4, 4, IOD W/E, TNA, TSA, AMO, PDO, WP |
| `continents` | `7` | Continents | Africa, Antarctica, Asia, Europe, North America, Oceania, South America |
| `htap` | `15` | Atmospheric | HTAP Tier-1 receptor regions (`NAM`, `EUR`, `SAS`, `EAS`, `SEA`, etc.) |
| `ar6.all` | `58` | IPCC AR6 | IPCC WGI AR6 v4 reference regions (all land + ocean) |
| `ar6.land` | `46` | IPCC AR6 | IPCC WGI AR6 v4 land regions (preserving `0..57` numbering) |
| `ar6.ocean` | `15` | IPCC AR6 | IPCC WGI AR6 v4 ocean regions |
| `natural_earth_v5_1_2.countries_110` | `177` | Natural Earth 5.1.2 | 110m countries (`NAME`, `POSTAL`, `ISO_A3`) |
| `natural_earth_v5_1_2.land_110` | `1` | Natural Earth 5.1.2 | 110m combined land mask |
| `natural_earth_v5_1_2.countries_50` | `242` | Natural Earth 5.1.2 | 50m countries (`-90°S` Antarctica snapped) |
| `natural_earth_v5_1_2.land_50` | `1` | Natural Earth 5.1.2 | 50m combined land mask |
| `natural_earth_v5_1_2.ocean_basins_50` | `117` | Natural Earth 5.1.2 | 50m marine basins (`+180°E` snapped) |
| `natural_earth_v5_1_2.us_states_50` | `51` | Natural Earth 5.1.2 | 50m US states + DC |
| `natural_earth_v5_0_0.countries_110` | `177` | Natural Earth 5.0.0 | 110m countries (legacy parity) |

---

<a id="architecture"></a>
## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/architecture-pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/architecture-pipeline.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/regionmaskx/main/docs/assets/architecture-pipeline.svg" alt="Pure-Rust spatial masking and fused zonal reduction pipeline" width="100%" />
  </picture><br />
  <sub>4-crate Rust workspace: <code>RMXR</code> v2 lazy TOC decoding, spatial engines (scanline, Sutherland–Hodgman, HEALPix quadtree), zero-copy strided / lazy Dask streaming, and GIL-released fused reductions. (<a href="https://github.com/skyborn-org/regionmaskx/blob/main/ARCHITECTURE.md">ARCHITECTURE.md</a>)</sub>
</p>

---

<a id="development"></a>
## Development & RAM-Disk Builds

On macOS, [`tools/with_ramdisk.sh`](https://github.com/skyborn-org/regionmaskx/blob/main/tools/with_ramdisk.sh) mounts a 3 GiB APFS RAM disk (`RegionmaskxRAM`) with `.metadata_never_index` and `PYTHONDONTWRITEBYTECODE=1` to avoid SSD write amplification:

```bash
./tools/with_ramdisk.sh cargo test --release --workspace
./tools/with_ramdisk.sh cargo clippy --workspace --all-targets -- -D warnings
./tools/with_ramdisk.sh pytest -p no:cacheprovider
```

See [`CONTRIBUTING.md`](https://github.com/skyborn-org/regionmaskx/blob/main/CONTRIBUTING.md) and [`ARCHITECTURE.md`](https://github.com/skyborn-org/regionmaskx/blob/main/ARCHITECTURE.md) for full developer documentation.

---

<a id="skyborn-ecosystem"></a>
## Skyborn Ecosystem

`regionmaskx` is part of the [Skyborn (`skyborn-org`)](https://github.com/skyborn-org) scientific Python ecosystem. Each package is independently installable without requiring the umbrella `skyborn` package.

| Package / Repo | PyPI (`pip install`) | Python Import | Core Role | Links |
| :--- | :--- | :--- | :--- | :--- |
| **`gribx`** | `gribx` | `import gribx` | Pure-Rust GRIB1/GRIB2 reader, writer &amp; `xarray` backend | [GitHub](https://github.com/skyborn-org/gribx) · [Docs](https://gribx.readthedocs.io/en/latest/) |
| **`netcdf-rust`** | `netcdf-rust` | `import netcdfrust` | Pure-Rust NetCDF-3/4 (HDF5) reader, writer &amp; `xarray` backend | [GitHub](https://github.com/skyborn-org/netcdf-rust) · [Docs](https://netcdf-rust.readthedocs.io/en/latest/) |
| **`regionmaskx`** | `regionmaskx` | `import regionmaskx` | Pure-Rust spatial masking, fractional overlap &amp; zonal reductions | [GitHub](https://github.com/skyborn-org/regionmaskx) · [Docs](https://regionmaskx.readthedocs.io/en/latest/) |
| **`skyborn-plot`** | `skyborn-plot` | `import skybornplot` | Pure-Rust NCL-style vector, streamline, LIC, raster &amp; contour plotting | [GitHub](https://github.com/skyborn-org/skyborn-plot) · [Docs](https://skyborn-plot.readthedocs.io/en/latest/) |
| **`skyborn-tutorials`** | — *(tutorials)* | `skyborn_tutorials` | Executed end-to-end notebooks &amp; offline synthetic scientific workflows | [GitHub](https://github.com/skyborn-org/skyborn-tutorials) |

---

<a id="license-attribution"></a>
## License & Attribution

- Code: [Apache-2.0](https://github.com/skyborn-org/regionmaskx/blob/main/LICENSE)
- Third-party boundary data attributions and upstream notices: [NOTICE](https://github.com/skyborn-org/regionmaskx/blob/main/NOTICE)
- Security policy: [SECURITY.md](https://github.com/skyborn-org/regionmaskx/blob/main/SECURITY.md)
