# Benchmarks

All benchmarks compare `regionmaskx` against `regionmask 0.13.0` (with `xarray 2026.2.0` and `numpy 2.4.2`) in isolated child processes, reporting **median wall-clock runtime across 3 runs** and **isolated subprocess peak RSS (`ru_maxrss`)**.

Because `regionmask 0.13.0` requires online `pooch` downloads on cold environments, identical in-memory polygon geometries were supplied to `regionmask` for head-to-head masking and reduction parity, while `regionmaskx` loaded all built-in regions offline from its embedded `RMXR` v2 asset.

## 1. Climate & Earth-Observation Reductions (40-Core `x86_64` Linux Server)

Comparing `regionmask` + `data.where(mask).weighted(cos_lat).mean(...)` vs. `regionmaskx` fused `regional_mean(..., weights="cos_lat")`:

| Workload (Shape, Dtype, Layout) | Regions | `regionmask` (Time / Peak RSS) | `regionmaskx` Fused (Time / Peak RSS) | Speedup | RSS Saving | Numerical Parity (`max_abs`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Model ensemble `(600, 192, 288)` `f32` `(t, lat, lon)` | China + India (2) | `0.767 s` / `1,200.5 MiB` | **`3.03 ms`** / **`630.7 MiB`** | **`253×`** | `1.9×` | `2.66e-15` |
| Model ensemble `(600, 192, 288)` `f32` `(t, lat, lon)` | AR6 (58) | `22.906 s` / `17,152.4 MiB` | **`11.06 ms`** / **`629.8 MiB`** | **`2,070×`** | `27.2×` | `9.47e-4` (4 AR6 overlap cells) |
| `0.5°` global `(12, 360, 720)` `f32` `(t, lat, lon)` | China + India (2) | `0.0755 s` / `297.6 MiB` | **`1.62 ms`** / **`231.3 MiB`** | **`46.6×`** | `1.3×` | `1.42e-7` |
| `0.5°` global `(12, 360, 720)` `f32` `(t, lat, lon)` | AR6 (58) | `1.897 s` / `1,816.8 MiB` | **`12.75 ms`** / **`236.9 MiB`** | **`148.8×`** | `7.7×` | `1.01e-3` (AR6 overlap cells) |
| `0.1°` transposed `(3, 3600, 1800)` `f32` `(t, lon, lat)` | China + India (2) | `4.710 s` / `2,370.2 MiB` | **`28.96 ms`** / **`462.3 MiB`** | **`162.7×`** | `5.1×` | `1.23e-7` |
| `0.1°` transposed `(3, 3600, 1800)` `f32` `(t, lon, lat)` | AR6 (58) | `21.469 s` / `10,972.6 MiB` | **`0.3963 s`** / **`624.3 MiB`** | **`54.2×`** | `17.6×` | `4.32e-4` |

*(Note: On transposed `(time, lon, lat)` arrays, `regionmaskx` uses a zero-copy Rayon-parallel strided gather touching only active region cells, avoiding full-array transposes or intermediate copies.)*

## 2. High-Resolution Global, Analytical Fractional, Curvilinear & Unstructured Grids

Measured on the same 40-core `x86_64` Linux server:

| Benchmark | `regionmask` (Time / Peak RSS) | `regionmaskx` (Time / Peak RSS) | Speedup | RSS Saving | Parity / Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `0.25° (721 × 1440)` `countries_110` 2D `mask` | `0.1539 s` / `187.5 MiB` | **`4.34 ms`** / **`118.7 MiB`** | **`35.5×`** | `1.6×` | 2 edge cells / 1.04M |
| `0.25° (721 × 1440)` `countries_50` (242) 2D `mask` | `0.4140 s` / `212.4 MiB` | **`7.90 ms`** / **`128.7 MiB`** | **`52.4×`** | `1.6×` | `0` diffs |
| `0.25° (721 × 1440)` `ar6.all` `mask_3D_frac` vs `frac_approx` | `35.769 s` / `13,273.5 MiB` | **`0.1459 s`** / **`576.1 MiB`** | **`245.2×`** | `23.0×` | Exact analytical vs `10×10` step |
| `0.1° (1801 × 3600)` `countries_110` 2D `mask` | `0.5978 s` / `451.4 MiB` | **`20.0 ms`** / **`162.1 MiB`** | **`29.9×`** | `2.8×` | 2 edge cells / 6.48M |
| `0.1° (1801 × 3600)` `countries_50` (242) 2D `mask` | `1.1492 s` / `475.8 MiB` | **`20.4 ms`** / **`173.1 MiB`** | **`56.3×`** | `2.7×` | `0` diffs |
| `0.1° (1801 × 3600)` `ar6.all` `mask_3D` | `1.2179 s` / `1,270.7 MiB` | **`0.2120 s`** / **`834.2 MiB`** | **`5.7×`** | `1.5×` | — |
| Curvilinear `720 × 720` (`518,400` cells) `countries_110` | `0.5620 s` / `345.0 MiB` | **`0.1121 s`** / **`134.6 MiB`** | **`5.0×`** | `2.6×` | `0` diffs |
| Curvilinear `720 × 720` (`518,400` cells) `ar6.all` | `0.6181 s` / `346.0 MiB` | **`0.2350 s`** / **`136.4 MiB`** | **`2.6×`** | `2.5×` | 18 overlap/edge cells |
| Unstructured `500,000` pts `countries_110` | `0.6073 s` / `330.1 MiB` | **`0.0374 s`** / **`124.9 MiB`** | **`16.2×`** | `2.6×` | `0` diffs |
| Unstructured `500,000` pts `ar6.all` | `0.7431 s` / `331.3 MiB` | **`0.0720 s`** / **`126.5 MiB`** | **`10.3×`** | `2.6×` | 31 overlap/edge pts |

## 3. Startup, RMXR v2 Lazy Registry & Plan Reuse (Apple Silicon Workstation)

Measured on an Apple Silicon ARM64 workstation (`macOS`, Python 3.14, `--release` wheel):

- **Fresh `import regionmaskx`**: **`13.6 ms`** median across 5 subprocesses (`0` `xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, or `dask` modules imported).
- **`RMXR` v2 TOC Init & Cold Single-Dataset Decode**: `RegionRegistry::global()` TOC parse in **`0.14 ms`**; cold single-dataset decode in **`0.186 ms`** (`ar6.all`) and **`0.590 ms`** (`countries_110`).
- **Reusable `ReductionPlan` (`compile_reducer`)**: Sharing one plan across 6 variables on a `180 × 360` `countries_110` grid reduces runtime from `2.70 ms` (`25.0 KiB` Python peak) to **`0.83 ms`** (`3.26×` faster, `5.3 KiB` Python peak).
- **Rust-Native `drop=True` Pre-Filtering**: On a regional `140 × 200` Europe grid with `countries_110` (45/177 active regions), `mask_3D(drop=True)` runs in **`0.28 ms`** (`1.7 KiB` Python `tracemalloc` peak vs `4,842.6 KiB` when slicing `drop=False`).
- **Wheel & Embedded Asset Footprint**: Self-contained wheel is **`2.2 MiB`** (`<= 3.0 MiB` budget) with zero C geospatial library linkage; embedded `RMXR` v2 Tier 1 asset is **`1.22 MiB`** (`1,280,259` bytes `<= 1.5 MiB` budget).
