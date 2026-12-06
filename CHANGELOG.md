# Changelog

All notable changes to `regionmaskx` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-06

### Added
- **Pure-Rust 4-crate core & zero C/GDAL/GEOS dependencies**: structured across `regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, and `regionmaskx-py` (PyO3 `0.30` + `numpy 0.30`), requiring only `numpy` at runtime with zero linkage to `libgdal`, `libgeos`, `libproj`, `libsqlite`, `libcurl`, or `libzstd`.
- **RMXR v2 per-dataset TOC & offline built-in region registry**: compiled IPCC `ar6` (`all`, `land`, `ocean`), `giorgi`, `srex`, `prudence`, and Natural Earth (`v5_1_2` and `v5_0_0`: `countries_110`, `land_110`, `countries_50`, `land_50`, `ocean_basins_50`, `us_states_50`) into a `1.22 MiB` (`1,280,259` B `<= 1.5 MiB`) `RMXR` v2 `zstd -19` embedded asset with independent per-dataset frames, BLAKE3 checksums, sub-millisecond lazy per-dataset `OnceLock` decoding, and `REGIONMASKX_DATA_DIR` / `set_options(data_dir=...)` overrides.
- **Low-memory 2D/3D & sparse CSR masks**: default `int16` 2D masks (`-1` outside regions, automatic `int32` promotion, opt-in `dtype="float64"` NaN parity), `bool` 3D masks, CSR `SparseMask3D` (`sparse=True`), and Rust-native bounding-box pre-filtered `drop=True` (`mask_rectilinear_3d_bool_active`, `mask_rectilinear_3d_frac_active`) avoiding empty-region plane allocations.
- **Exact analytical fractional overlap (`mask_3D_frac`)**: Sutherland–Hodgman polygon-cell clipping in both `planar` and exact `spherical` (`y = sin(lat)`) area modes across `float32` and native `float64` (`< 1e-14` conservation), plus analytical 2D curvilinear quad-cell fractional overlap with explicit `(nlat+1, nlon+1)` or auto-inferred bounds.
- **Fused regional reductions & reusable `ReductionPlan` (`compile_reducer`)**: Rayon-parallel, GIL-released reductions (`regional_mean`, `regional_sum`, `regional_count`, `regional_std`, `regional_var`, `regional_min`, `regional_max`, `regional_quantile`) supporting contiguous and non-contiguous/strided `float32`/`float64` arrays (including `(time, lon, lat)` transposes), reusable `ReductionPlan` objects via `Regions.compile_reducer(...)`, per-grid plan sharing on `xarray.Dataset`, and two-stage lazy Dask streaming (`dask.array.blockwise`).
- **Native HEALPix, curvilinear & unstructured mesh support**: pure-Rust Gorski et al. (2005) HEALPix nested quadtree engine (`Regions.mask_healpix`, `healpix_centers`, `nest=True|False`, optional `cell_ids` subsets, `xdggs`/CF `crs` auto-detection), `8×8` tile polygon-interior fast-fill and native 3D overlap-preserving masking for 2D curvilinear and 1D unstructured grids, N-D swath coordinate reshaping, NaN-safe non-rectilinear coordinates, and CF/ICON/MPAS/UGRID (`clon`/`clat`, `lonCell`/`latCell`, `face_lon`/`face_lat`, `node_lon`/`node_lat`, automatic radian-to-degree conversion) detection.
- **Zero-copy antimeridian, polar & shared-boundary parity**: modular longitude wrapping (`-180..180` and `0..360`), `PoleMode` polar-cap handling, half-open `(lon_min, lon_max] × (lat_min, lat_max]` tie-breaking (`edge_rule="regionmask"`), `overlap` conflict checking (`prudence` vs `ar6`), and pure-Rust `.shp`, `.geojson`, WKB, and `__geo_interface__` ingestion.
- **Extensible packs, China cartography & strict lazy imports**: `compile_pack` (GeoJSON/Shapefile to `RMXR` v2 `.rmx.zst` with optional `gcj02_to_wgs84`), `regionmaskx.data_providers` plugin discovery (`register_provider`, `list_providers`), `+` / `.union()`, ambiguous-name disambiguation tables, pure-Rust `gcj02_to_wgs84` / `wgs84_to_gcj02`, lazy Matplotlib/Cartopy plotting (`closed=True` borders, `transform`, `clip_by_region`, `add_mini_axes`, `add_nine_dash_line`), and PEP 562 lazy module facade (`< 25 ms` import time).
- **CI/CD, security & documentation**: cross-platform `manylinux2014_x86_64`, `macosx_arm64`, `macosx_x86_64`, and `win_amd64` wheel pipeline (`cp39–cp315`, `<= 3.0 MiB`, PyPI Trusted Publishing), `cargo-audit` / `cargo-deny` policy, monthly upstream region pack sync workflow, and Read the Docs Markdown documentation.

[Unreleased]: https://github.com/skyborn-org/regionmaskx/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/skyborn-org/regionmaskx/releases/tag/v0.1.0
