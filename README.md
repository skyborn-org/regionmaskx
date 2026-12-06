<h1 align="center">regionmaskx</h1>

<p align="center">
  <strong>Pure-Rust drop-in <code>regionmask</code> replacement for xarray, NumPy, and unstructured climate grids.</strong><br />
  <sub>Exact analytical fractional overlap, compact <code>int16</code> / CSR sparse masks, zero GDAL/GEOS dependencies, offline built-in regions, and fused regional reductions.</sub>
</p>

<p align="center">
  <a href="https://github.com/skyborn-org/regionmaskx/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569?style=flat-square" alt="Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/macOS_%C2%B7_Linux_%C2%B7_Windows-101014?style=flat-square" alt="macOS · Linux · Windows" />
  <img src="https://img.shields.io/badge/Pure_Rust-Zero_GDAL%2FGEOS-1E6AF5?style=flat-square" alt="Pure Rust, Zero GDAL/GEOS" />
</p>

---

## Highlights

- **Zero C/GDAL/GEOS Runtime Dependencies**: Powered by a 4-crate pure-Rust workspace (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, `regionmaskx-py`) with `numpy` as the only required Python dependency.
- **Offline Built-In Climate & Natural Earth Regions**: Ships `giorgi`, `srex`, `prudence`, IPCC `ar6` (`all`, `land`, `ocean`), and Natural Earth `110m`/`50m` (`v5_1_2` and `v5_0_0`) compiled into a compact `RMXR` v1 `zstd` binary asset (`< 1.5 MiB`) verified with BLAKE3 checksums.
- **Low-Memory Masks by Default**:
  - 2D masks default to `int16` (`-1` sentinel, `4×` smaller than `float64` + `NaN`), with `int32` auto-promotion and opt-in `dtype="float64"` parity.
  - 3D masks return `bool` (`8×` smaller) or CSR `SparseMask3D` (`sparse=True`).
- **Exact Analytical Fractional Overlap (`mask_3D_frac`)**: Sutherland–Hodgman polygon-cell clipping in both `planar` and exact `spherical` (`y = sin(lat)`) area modes, replacing `10×10` supersampling (`100×` grid memory blowup).
- **Zero-Copy Antimeridian & Polar Handling**: Native modular longitude wrapping (`-180..180` and `0..360`, ascending or descending) and `PoleMode` polar-cap support without copying user coordinate arrays or applying `1e-8` float-offset hacks.
- **Fused Regional Reductions (`regional_mean` / `regional_sum` / `regional_count`)**: Streams directly over `(..., lat, lon)` or `(..., cell)` `float32`/`float64` arrays via Rayon with the GIL released, eliminating full-tensor `data.where(mask)` copies.
- **Curvilinear, Unstructured & Dask Support**: Native 1D unstructured (HEALPix / MPAS / ICON / reduced Gaussian), 2D curvilinear (`8×8` tile pruning), CF coordinate auto-detection, clear CRS/bounds diagnostics, and `dask.array.blockwise` spatial-chunk masking.
- **Extensible Boundaries & Geo Transforms**: Pure-Rust `.shp`, `.geojson`, WKB, and `__geo_interface__` ingestion, `regionmaskx.data_providers` entry points (`register_provider`), `+` / `.union()`, ambiguous-name disambiguation tables, pure-Rust `gcj02_to_wgs84` / `wgs84_to_gcj02`, and lazy cartographic plotting helpers (`add_mini_axes`, `add_nine_dash_line`).

---

## Quick Start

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

# Exact analytical spherical fractional overlap (float32 or sparse CSR)
frac_3d = sub.mask_3D_frac(lon, lat, area_mode="spherical")

# Fused regional weighted mean directly on float32/float64 arrays (zero .where() copy)
data = np.random.default_rng(0).random((120, 180, 360), dtype=np.float32)
ts_mean = sub.regional_mean(data, lon, lat, weights="cos_lat")  # shape (120, 2)
```

### xarray & Custom Files

```python
import xarray as xr
import regionmaskx as rmx

# Works directly with DataArrays/Datasets in any dim order (e.g. (time, lon, lat))
ar6 = rmx.defined_regions.ar6.land
regional_ts = ar6.regional_mean(ds["AODVISdn"], weights="cos_lat")

# Pure-Rust file loading (no GDAL/Fiona/GeoPandas needed)
custom = rmx.Regions.from_file("boundaries.geojson")
combined = custom + rmx.defined_regions.giorgi[["EAS", "SAS"]]
```

---

## Development & RAM-Disk Builds

All local Rust builds and tests use [`tools/with_ramdisk.sh`](tools/with_ramdisk.sh) to mount a 3 GiB APFS RAM disk (`/Volumes/RegionmaskxRAM`) with `.metadata_never_index` and `PYTHONDONTWRITEBYTECODE=1`:

```bash
./tools/with_ramdisk.sh cargo test --profile fast-test --workspace
./tools/with_ramdisk.sh cargo clippy --workspace -- -D warnings
./tools/with_ramdisk.sh pytest -p no:cacheprovider
```

---

## License & Attribution

- Code: [Apache-2.0](LICENSE)
- Third-party boundary data attributions and upstream notices: [NOTICE](NOTICE)
