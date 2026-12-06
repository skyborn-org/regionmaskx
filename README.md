<h1 align="center">regionmaskx</h1>

<p align="center">
  <strong>Pure-Rust drop-in <code>regionmask</code> replacement for xarray, NumPy, Dask, and unstructured climate grids.</strong><br />
  <sub>Exact analytical fractional overlap, compact <code>int16</code> / CSR sparse masks, zero GDAL/GEOS dependencies, offline <code>RMXR</code> v2 regions, native HEALPix, and fused regional reductions.</sub>
</p>

<p align="center">
  <a href="https://pypi.org/project/regionmaskx/"><img src="https://img.shields.io/pypi/v/regionmaskx?style=flat-square&color=1E6AF5" alt="PyPI" /></a>
  <a href="https://github.com/skyborn-org/regionmaskx/actions/workflows/ci.yml"><img src="https://github.com/skyborn-org/regionmaskx/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/skyborn-org/regionmaskx/actions/workflows/security.yml"><img src="https://github.com/skyborn-org/regionmaskx/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://github.com/skyborn-org/regionmaskx/actions/workflows/build-wheels.yml"><img src="https://github.com/skyborn-org/regionmaskx/actions/workflows/build-wheels.yml/badge.svg" alt="Build Wheels" /></a>
  <a href="https://regionmaskx.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-0D4F8B?style=flat-square" alt="docs: Read the Docs" /></a>
  <img src="https://img.shields.io/badge/macOS_%C2%B7_Linux_%C2%B7_Windows-101014?style=flat-square" alt="macOS · Linux · Windows" />
  <a href="https://github.com/skyborn-org/regionmaskx/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569?style=flat-square" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <a href="https://regionmaskx.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#development">Development</a> ·
  <a href="#license-attribution">License</a>
</p>

---

<a id="highlights"></a>
## Highlights

- **Zero C/GDAL/GEOS Runtime Dependencies**: Powered by a 4-crate pure-Rust workspace (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, `regionmaskx-py`) inside a `< 3 MiB` wheel, with `numpy` as the only required Python dependency and strict PEP 562 lazy imports (`~13.6 ms` cold import).
- **Offline `RMXR` v2 Region Registry**: Ships `giorgi`, `srex`, `prudence`, IPCC `ar6` (`all`, `land`, `ocean`), and Natural Earth `110m`/`50m` (`v5_1_2` and `v5_0_0`, 13 datasets / 940 regions) in a `1.22 MiB` `RMXR` v2 `zstd -19` pack with a per-dataset Table of Contents (TOC), BLAKE3 checksums, and sub-millisecond lazy per-dataset decoding (`< 0.6 ms`).
- **Low-Memory Masks & Native `drop=True`**:
  - 2D masks default to `int16` (`-1` sentinel, `4×` smaller than `float64` + `NaN`), with `int32` auto-promotion and opt-in `dtype="float64"` parity.
  - 3D masks return `bool` (`8×` smaller), CSR `SparseMask3D` (`sparse=True`), or bounding-box pre-filtered active planes (`drop=True`) avoiding empty-region allocations.
- **Exact Analytical Fractional Overlap (`mask_3D_frac`)**: Sutherland–Hodgman polygon-cell clipping in `planar` and exact `spherical` (`y = sin(lat)`) modes across `float32` and native `float64` (`< 1e-14` conservation), plus analytical 2D curvilinear quad-cell fractional overlap (`lon_b`, `lat_b`).
- **Fused Regional Reductions & `compile_reducer`**: Rayon-parallel, GIL-released reductions (`regional_mean`, `regional_sum`, `regional_count`, `regional_std`, `regional_var`, `regional_min`, `regional_max`, `regional_quantile`) supporting contiguous and strided `(..., lon, lat)` arrays, reusable `ReductionPlan` objects via `compile_reducer`, per-grid `xarray.Dataset` plan sharing, and two-stage lazy Dask streaming (`dask.array.blockwise`).
- **Native HEALPix, Curvilinear & Unstructured Meshes**: Pure-Rust Gorski et al. (2005) HEALPix nested quadtree engine (`mask_healpix`, `healpix_centers`, `xdggs` / CF `crs` auto-detection), `8×8` tile polygon-interior fast-fill for 2D curvilinear grids, native overlap-preserving 3D unstructured/curvilinear masking, N-D swath coordinate handling, NaN-safe non-rectilinear coordinates, and CF/ICON/MPAS/UGRID (`clon`/`clat`, `lonCell`/`latCell`, `face_lon`/`face_lat`, `node_lon`/`node_lat`, auto radian conversion) detection.
- **Zero-Copy Antimeridian & Polar Handling**: Modular longitude wrapping (`-180..180` and `0..360`, ascending or descending), `PoleMode` polar-cap support, and exact `(lon_min, lon_max] × (lat_min, lat_max]` tie-breaking without `1e-8` float-offset hacks.
- **Custom Packs, China Cartography & Lazy Plotting**: Pure-Rust `.shp`, `.geojson`, WKB, and `__geo_interface__` ingestion, `compile_pack` (GeoJSON/Shapefile to `RMXR` v2 `.rmx.zst`), `regionmaskx.data_providers` plugins (`register_provider`), `+` / `.union()`, ambiguous-key disambiguation tables, pure-Rust `gcj02_to_wgs84` / `wgs84_to_gcj02`, and lazy Matplotlib/Cartopy helpers (`closed=True` borders, `transform`, `clip_by_region`, `add_mini_axes`, `add_nine_dash_line`).

---

<a id="benchmarks"></a>
## Benchmarks

Measured against `regionmask 0.13.0` (`xarray 2026.2.0`, `numpy 2.4.2`) in isolated child processes on a 40-core `x86_64` Linux server (median of 3 runs; full details in [`docs/benchmarks.md`](docs/benchmarks.md)):

| Workload | `regionmask` (Time / Peak RSS) | `regionmaskx` (Time / Peak RSS) | Speedup | RSS Saving |
| :--- | ---: | ---: | ---: | ---: |
| Model ensemble `(600, 192, 288)` `f32` · China + India | `0.767 s` / `1,200.5 MiB` | **`3.03 ms`** / **`630.7 MiB`** | **`253×`** | `1.9×` |
| Model ensemble `(600, 192, 288)` `f32` · AR6 (58) | `22.906 s` / `17,152.4 MiB` | **`11.06 ms`** / **`629.8 MiB`** | **`2,070×`** | `27.2×` |
| `0.5°` global `(12, 360, 720)` `f32` · AR6 (58) | `1.897 s` / `1,816.8 MiB` | **`12.75 ms`** / **`236.9 MiB`** | **`148.8×`** | `7.7×` |
| `0.1°` transposed `(3, 3600, 1800)` `(t, lon, lat)` · CN + IN | `4.710 s` / `2,370.2 MiB` | **`28.96 ms`** / **`462.3 MiB`** | **`162.7×`** | `5.1×` |
| `0.25° (721 × 1440)` `ar6.all` `mask_3D_frac` vs `frac_approx` | `35.769 s` / `13,273.5 MiB` | **`0.1459 s`** / **`576.1 MiB`** | **`245.2×`** | `23.0×` |
| `0.1° (1801 × 3600)` `countries_50` (242) 2D `mask` | `1.1492 s` / `475.8 MiB` | **`20.4 ms`** / **`173.1 MiB`** | **`56.3×`** | `2.7×` |
| Unstructured `500,000` pts `countries_110` 2D `mask` | `0.6073 s` / `330.1 MiB` | **`0.0374 s`** / **`124.9 MiB`** | **`16.2×`** | `2.6×` |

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

# Compact int16 mask (-1 outside regions), or dtype="float64" for NaN parity
mask_i16 = sub.mask(lon, lat)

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

# Pure-Rust file loading & RMXR v2 pack compilation (no GDAL/GeoPandas needed)
custom = rmx.Regions.from_file("boundaries.geojson")
combined = custom + rmx.defined_regions.giorgi[["EAS", "SAS"]]
rmx.compile_pack("boundaries_gcj02.geojson", "custom.rmx.zst", dataset_id="custom.reg", gcj02_to_wgs84=True)
```

---

<a id="development"></a>
## Development & RAM-Disk Builds

On macOS, [`tools/with_ramdisk.sh`](tools/with_ramdisk.sh) mounts a 3 GiB APFS RAM disk (`RegionmaskxRAM`) with `.metadata_never_index` and `PYTHONDONTWRITEBYTECODE=1` to avoid SSD write amplification:

```bash
./tools/with_ramdisk.sh cargo test --release --workspace
./tools/with_ramdisk.sh cargo clippy --workspace --all-targets -- -D warnings
./tools/with_ramdisk.sh pytest -p no:cacheprovider
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`docs/index.md`](docs/index.md) for full developer and user documentation.

---

<a id="license-attribution"></a>
## License & Attribution

- Code: [Apache-2.0](LICENSE)
- Third-party boundary data attributions and upstream notices: [NOTICE](NOTICE)
- Security policy: [SECURITY.md](SECURITY.md)
