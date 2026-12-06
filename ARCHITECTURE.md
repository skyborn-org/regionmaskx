# regionmaskx Architecture

## Overview

`regionmaskx` is organized as a 4-crate pure-Rust workspace (`rust/`) paired with a strictly lazy-imported Python API (`src/regionmaskx/`). It eliminates GDAL/GEOS/rasterio/shapely/pooch runtime dependencies, avoids `float64`+`NaN` and `10×10` supersampling memory blowups, and executes rasterization, analytical clipping, and fused regional reductions in parallel via Rayon with the Python GIL released.

## 4-Crate Rust Workspace

1. **`regionmaskx-defc`** (`rust/regionmaskx-defc/`):
   - Offline compiler (`regionmaskx-defc` binary) and deterministic **`RMXR` v1** binary codec (`format.rs`, `ingest.rs`).
   - Quantizes coordinates at `1e-6°` (`i32`), encodes rings using ZigZag + LEB128 delta-varint, attaches per-part antimeridian/polar flags (`PART_FLAG_ANTIMERIDIAN`, `PART_FLAG_POLE_NORTH`, `PART_FLAG_POLE_SOUTH`), computes BLAKE3 payload digests, and compresses bundles with `zstd -19`.

2. **`regionmaskx-registry`** (`rust/regionmaskx-registry/`):
   - Embeds the compiled Tier 1 offline pack (`assets/builtin-regions.rmx.zst`) via `include_bytes!` and decodes it once into a process-wide `OnceLock<RegionRegistry>` arena.
   - Supports runtime `.rmx.zst` bundle loading (`RegionRegistry::from_zstd`) and `REGIONMASKX_DATA_DIR` / `set_options(data_dir=...)` overrides without rebuilding wheels.

3. **`regionmaskx-core`** (`rust/regionmaskx-core/`):
   - **Geometry & Spatial Indexing (`geometry.rs`, `spatial.rs`)**: Normalized `RegionArena` storage (`lons`, `lats`, `RingMeta`, `PolygonPart`, `RegionRecord`), `rstar::RTree` over polygon part bounding boxes, native antimeridian interval wrapping (`-180..180` and `0..360`), and `PoleMode` polar-cap handling.
   - **Scanline Rasterizer (`scanline.rs`)**: Rayon-parallel horizontal scanline (Active Edge Table) rasterization for 1D rectilinear grids enforcing exact half-open `(lon_min, lon_max] × (lat_min, lat_max]` tie-breaking (`EdgeRule::Regionmask`) without `1e-8` float-offset hacks, plus `EdgeRule::Inclusive` and `EdgeRule::AllTouched`, outputting compact `i32` masks, dense `3D bool`, or CSR `SparseMask3D`.
   - **Analytical Fractional Overlap (`fractional.rs`)**: Exact Sutherland–Hodgman polygon-cell clipping supporting `AreaMode::Planar` and `AreaMode::Spherical` (`y = sin(lat)` area preservation) with interior `1.0` fast-paths and exterior `0.0` skips.
   - **Curvilinear & Unstructured Grids (`unstructured.rs`)**: `8×8` tile bounding-box fast-skip/fill for 2D curvilinear grids and spatial-indexed ray-casting/winding-number evaluation for 1D unstructured meshes (HEALPix, MPAS, ICON, reduced Gaussian).
   - **Fused Regional Reduction (`reduce.rs`)**: Compiles sparse `(region_id, cell_idx, weight)` plans once and streams over arbitrary `(leading, lat, lon)` arrays via Rayon with NaN-safe `Mean`, `Sum`, and `Count` operators.

4. **`regionmaskx-py`** (`rust/regionmaskx-py/`):
   - PyO3 `0.30` + `numpy 0.30` extension module (`regionmaskx._regionmaskx_rs`).
   - Wraps `Arc<PreparedRegions>` in `PyPreparedRegions` and `Arc<SparseMask3D>` in `PySparseMask3D`.
   - Releases the GIL via `py.detach` when `work_elems >= PAR_WORK_THRESHOLD` (`16_384`), writing directly into newly allocated `i16`, `i32`, `bool`, `f32`, and `f64` NumPy buffers (`SendMutPtr` / zero-copy `PyArray1::from_vec().reshape(...)`).
   - Implements pure-Rust ingestion (`__geo_interface__`, WKB/EWKB, GeoJSON, Shapefile + `.dbf`, `RMXR` packs), `f32`/`f64` fused reductions without Python-side casts, and vectorized `gcj02_to_wgs84` / `wgs84_to_gcj02` transforms.

## Python Layer (`src/regionmaskx/`)

- **`__init__.py`**: Strictly lazy PEP 562 `__getattr__` / `__dir__` facade importing only stdlib, `numpy`, and `_regionmaskx_rs`. Heavy optional packages (`xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, `dask`) are never imported until explicitly invoked.
- **`core.py`**: `__slots__`-based `Regions` and `_OneRegion` with cached `PyPreparedRegions`, O(1) `map_keys` / `__getitem__` with ambiguous-key disambiguation tables, `+` / `.union()`, preserved metadata columns, `mask` / `mask_3D` / `mask_3D_frac` / `mask_3D_frac_approx`, fused `regional_mean` / `regional_sum` / `regional_count`, `from_geodataframe` / `from_file` / `from_pack`, and `to_dataframe` / `to_geodataframe`.
- **`coords.py`**: Zero-copy coordinate extraction, CF coordinate detection (`axis`, `standard_name`, `units`), clear CRS-vs-degree bounds diagnostics (`regionmask#595`/`#682`), and `dask.array.blockwise` spatial-chunk execution.
- **`defined.py`**: Lazy `defined_regions` catalog (`giorgi`, `srex`, `prudence`, `ar6`, `natural_earth_v5_1_2`, `natural_earth_v5_0_0`, `natural_earth` alias) plus `regionmaskx.data_providers` entry-point plugin discovery (`register_provider`, `list_providers`) and `REGIONMASKX_DATA_DIR` overrides.
- **`options.py`**, **`geo.py`**, **`plot.py`**: Runtime configuration (`set_options`/`get_options`), WGS-84/GCJ-02 bindings, and lazy Matplotlib/Cartopy plotting (`closed=True` polygon borders fixing `regionmask#317`, `transform` kwarg per PR `#530`, plus separated `add_mini_axes` / `add_nine_dash_line` cartographic helpers).
