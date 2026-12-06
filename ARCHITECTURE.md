# regionmaskx Architecture

## Overview

`regionmaskx` is organized as a 4-crate pure-Rust workspace (`rust/`) paired with a strictly lazy-imported Python API (`src/regionmaskx/`). It eliminates GDAL/GEOS/PROJ/rasterio/shapely/pooch runtime dependencies, avoids `float64`+`NaN` and `10×10` supersampling memory blowups, and executes rasterization, analytical clipping, HEALPix nested-tree evaluation, and fused regional reductions in parallel via Rayon with the Python GIL released.

## 4-Crate Rust Workspace

1. **`regionmaskx-defc`** (`rust/regionmaskx-defc/`):
   - Offline compiler (`regionmaskx-defc` binary) and deterministic **`RMXR` v1 & v2** binary codec (`format.rs`, `ingest.rs`).
   - Quantizes coordinates at `1e-6°` (`i32`), encodes rings using ZigZag + LEB128 delta-varint, attaches per-part antimeridian/polar flags (`PART_FLAG_ANTIMERIDIAN`, `PART_FLAG_POLE_NORTH`, `PART_FLAG_POLE_SOUTH`), and computes per-dataset BLAKE3 payload digests.
   - **`RMXR` v2 layout**: writes a compact header + **Table of Contents (TOC)** (`dataset_id`, `upstream_version`, `crs`, `quant_scale`, `region_count`, `blake3_digest`, `frame_offset`, `frame_len`, `alias_target`) followed by independent `zstd -19` dataset frames, enabling microsecond TOC-only parsing (`EncodedRegistryToc::from_bytes`) and zero-cost dataset aliasing alongside full backward compatibility with `RMXR` v1 bundles.

2. **`regionmaskx-registry`** (`rust/regionmaskx-registry/`):
   - Embeds the compiled Tier 1 `RMXR` v2 pack (`assets/builtin-regions.rmx.zst`, `1,280,259` bytes `<= 1.5 MiB`) via `include_bytes!`.
   - `RegionRegistry::global()` parses only the `RMXR` v2 TOC on startup (`~0.14 ms`); each dataset slot holds a `OnceLock<Result<Arc<(EncodedDataset, DatasetMetaIndex)>, String>>` so `get_dataset()` / `load_dataset()` decompresses, BLAKE3-verifies, and indexes only the requested dataset on first access (`< 0.6 ms` cold).
   - Supports runtime `.rmx.zst` pack loading (`OverlayStore`, `RegionRegistry::from_zstd`) and `REGIONMASKX_DATA_DIR` / `set_options(data_dir=...)` overrides without rebuilding wheels.

3. **`regionmaskx-core`** (`rust/regionmaskx-core/`):
   - **Geometry & Spatial Indexing (`geometry.rs`, `spatial.rs`)**: Normalized `RegionArena` storage (`lons`, `lats`, `RingMeta`, `PolygonPart`, `RegionRecord`), `rstar::RTree` over polygon part bounding boxes, native antimeridian interval wrapping (`-180..180` and `0..360`), seam-ring unwrapping (`unwrap_ring_lons_with_pole`), and `PoleMode` polar-cap handling.
   - **Scanline Rasterizer (`scanline.rs`)**: Rayon-parallel horizontal scanline (Active Edge Table) rasterization for 1D rectilinear grids enforcing exact half-open `(lon_min, lon_max] × (lat_min, lat_max]` tie-breaking (`EdgeRule::Regionmask`, canonicalized `edge_x_at_y` endpoint ordering) without `1e-8` float-offset hacks, plus `EdgeRule::Inclusive` and `EdgeRule::AllTouched`. Supports per-worker parallel zeroing, compact `i32` masks, dense `3D bool`, CSR `SparseMask3D`, and Rust-native bounding-box pre-filtered `drop=True` (`mask_rectilinear_3d_bool_active`).
   - **Analytical Fractional Overlap (`fractional.rs`)**: Exact Sutherland–Hodgman polygon-cell clipping supporting `AreaMode::Planar` and `AreaMode::Spherical` (`y = sin(lat)` area preservation) across `f32` and native `f64` (`< 1e-14` conservation), Rust-native `drop=True` (`mask_rectilinear_3d_frac_active`), and analytical 2D curvilinear quadrilateral clipping (`infer_curvilinear_bounds`, explicit `(nlat+1, nlon+1)` bounds, `8×8` tile pruning).
   - **Curvilinear & Unstructured Grids (`unstructured.rs`)**: `8×8` tile bounding-box empty-skip and polygon-interior fast-fill (testing all 4 tile corners inside a candidate part with zero edge intersections) for 2D curvilinear grids, native overlap-preserving `mask_curvilinear_3d_bool` and `mask_unstructured_3d_bool`, and R-tree spatial-indexed ray-casting/winding-number evaluation for 1D unstructured meshes (ICON, MPAS, UGRID, reduced Gaussian).
   - **Native HEALPix Engine (`healpix.rs`)**: Pure-Rust Gorski et al. (2005) HEALPix forward/inverse mapping (`zoom <= 29`, `pix2ang_nest`, `pix2ang_ring`, `nest2ring`, `ring2nest`) with hierarchical nested quadtree pruning (`mask_healpix_i32`, `mask_healpix_3d_bool`, `build_healpix_reduction_plan`) supporting full-sky `nest=True|False` and arbitrary `cell_ids` subsets without allocating full-sky `lon`/`lat` arrays.
   - **Fused Regional Reduction (`reduce.rs`)**: Compiles sparse `(region_id, cell_idx, weight)` `ReductionPlan`s once (for rectilinear, curvilinear, unstructured, and HEALPix grids) and streams over arbitrary `(leading, spatial)` arrays via Rayon with NaN-safe `Mean`, `Sum`, `Count`, `Std { ddof }`, `Var { ddof }`, `Min`, `Max`, and `Quantile { q }` operators.

4. **`regionmaskx-py`** (`rust/regionmaskx-py/`):
   - PyO3 `0.30` + `numpy 0.30` extension module (`regionmaskx._regionmaskx_rs`).
   - Wraps `Arc<PreparedRegions>` (`PyPreparedRegions`), `Arc<SparseMask3D>` (`PySparseMask3D`), and `Arc<ReductionPlan>` (`PyReductionPlan`).
   - Releases the GIL via `py.detach` when `work_elems >= PAR_WORK_THRESHOLD` (`16_384`), writing directly into NumPy buffers and executing zero-copy Rayon-parallel strided gathers (`reduce_plan_strided`) on non-contiguous / transposed `(time, lon, lat)` / `F_CONTIGUOUS` `f32`/`f64` views.
   - Implements pure-Rust ingestion (`__geo_interface__`, WKB/EWKB, GeoJSON, Shapefile + `.dbf`, `RMXR` v1/v2 packs), `compile_pack` (`RMXR` v2 compilation with optional `gcj02_to_wgs84`), HEALPix bindings, and vectorized `gcj02_to_wgs84` / `wgs84_to_gcj02` transforms.

## Python Layer (`src/regionmaskx/`)

- **`__init__.py`**: Strictly lazy PEP 562 `__getattr__` / `__dir__` facade importing only stdlib, `numpy`, and `_regionmaskx_rs`. Heavy optional packages (`xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, `dask`) are never imported until explicitly invoked.
- **`core.py`**: `__slots__`-based `Regions`, `ReductionPlan`, and `_OneRegion` with cached `PyPreparedRegions`, O(1) `map_keys` / `__getitem__` with ambiguous-key disambiguation tables, `+` / `.union()`, preserved metadata columns, `mask` / `mask_3D` / `mask_3D_frac` / `mask_3D_frac_approx` / `mask_healpix`, `compile_reducer` (with `xr.Dataset` per-grid plan sharing), fused `regional_{mean,sum,count,std,var,min,max,quantile}`, `from_geodataframe` / `from_file` / `from_pack`, and `to_dataframe` / `to_geodataframe`.
- **`coords.py`**: Zero-copy coordinate extraction, CF/ICON/MPAS/UGRID coordinate auto-detection (`clon`/`clat`, `lonCell`/`latCell`, `face_lon`/`face_lat`, `node_lon`/`node_lat`, radian-to-degree conversion), HEALPix `crs`/`cell_ids` (`xdggs`) auto-detection, N-D swath coordinate handling, NaN-safe non-rectilinear support, clear CRS-vs-degree bounds diagnostics, and two-stage lazy `dask.array.blockwise` / `map_blocks` spatial-chunk masking and reductions.
- **`defined.py`**: Lazy `defined_regions` catalog (`giorgi`, `srex`, `prudence`, `ar6`, `natural_earth_v5_1_2`, `natural_earth_v5_0_0`, `natural_earth` alias), `compile_pack`, `regionmaskx.data_providers` entry-point plugin discovery (`register_provider`, `list_providers`), and `REGIONMASKX_DATA_DIR` overrides.
- **`options.py`**, **`geo.py`**, **`plot.py`**: Runtime configuration (`set_options`/`get_options`), WGS-84/GCJ-02 bindings, and lazy Matplotlib/Cartopy plotting (`closed=True` polygon borders fixing `regionmask#317`, `transform` kwarg per PR `#530`, `clip_by_region`, plus separated `add_mini_axes` / `add_nine_dash_line` cartographic helpers).
