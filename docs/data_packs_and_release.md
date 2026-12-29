# Opt-In `.rmx` Accessor, Tier-2 Data Packs & Release Guide

This guide covers the opt-in `.rmx` `xarray` accessor (`regionmaskx.xarray`), the Tier-1 vs. Tier-2 (`regionmaskx-data`) pack architecture, an `entry_points="regionmaskx.data_providers"` template for regional and China standard boundary packs, and the `v0.1.0` PyPI + `crates.io` release checklist.

---

## 1. Opt-In `.rmx` xarray Accessor (`regionmaskx.xarray`)

### Strict Lazy-Import Design

`import regionmaskx` only loads Python's standard library, `numpy`, and the compiled Rust extension `regionmaskx._regionmaskx_rs`. Heavy optional packages (`xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, `dask`) are never imported at startup.

To preserve that fast, minimal-dependency contract, the `.rmx` accessor on `xarray.DataArray` and `xarray.Dataset` is **strictly opt-in**:

```python
import xarray as xr
import regionmaskx as rmx
import regionmaskx.xarray  # registers `.rmx` on xr.DataArray and xr.Dataset

ar6 = rmx.defined_regions.ar6.land
ds = xr.open_dataset("example_tas.nc")

# Masking, fractional overlap, and reusable plans via .rmx
mask_2d = ds["tas"].rmx.mask(ar6)
frac_3d = ds["tas"].rmx.mask_3D_frac(ar6, area_mode="spherical", dtype="float64")
plan = ds["tas"].rmx.compile_reducer(ar6, weights="cos_lat")

# Fused regional reductions (long names and short aliases)
mean_ts = ds["tas"].rmx.mean(ar6, weights="cos_lat")
p90_ts = ds["tas"].rmx.quantile(ar6, 0.9, weights="cos_lat")
stats_ds = ds.rmx.stats(ar6, ["mean", "std", "skew", "kurtosis", "count"], weights="cos_lat")
areas = ds["tas"].rmx.area_km2(ar6)

# Coastal NaN halo fill before land/ocean masking
filled = ds["sst"].rmx.fill_coastal_halo(iterations=2, connectivity=8)
```

### Idempotent Registration (`register_xarray_accessor`)

Importing `regionmaskx.xarray` automatically calls `register_xarray_accessor()`. You can also invoke it explicitly in plugin hooks or notebooks:

```python
from regionmaskx.xarray import register_xarray_accessor

register_xarray_accessor()             # idempotent no-op if already registered
register_xarray_accessor(force=True)   # re-registers cleanly, suppressing overwrite warnings
```

### Accessor Methods on `da.rmx` and `ds.rmx`

| Category | Accessor Method | Delegates To |
| :--- | :--- | :--- |
| Masking | `.mask(regions, **kwargs)` | `regions.mask(obj, **kwargs)` |
| 3D / Sparse / Bitpacked | `.mask_3D(regions, **kwargs)` | `regions.mask_3D(obj, **kwargs)` |
| Analytical Overlap | `.mask_3D_frac(regions, **kwargs)` | `regions.mask_3D_frac(obj, **kwargs)` |
| Reusable Plan | `.compile_reducer(regions, **kwargs)` | `regions.compile_reducer(obj, **kwargs)` |
| Fused GroupBy | `.groupby(regions, **kwargs)` | `regions.groupby(obj, **kwargs)` |
| Continuous Stats | `.regional_mean`, `.regional_sum`, `.regional_count`, `.regional_std`, `.regional_var`, `.regional_min`, `.regional_max`, `.regional_quantile`, `.regional_skew`, `.regional_kurtosis` | `regions.regional_*(obj, **kwargs)` |
| Extrema & Area | `.regional_argmin`, `.regional_argmax`, `.regional_area_km2` | `regions.regional_*(obj, **kwargs)` |
| Multi-Stat & Categorical | `.regional_stats`, `.regional_value_counts`, `.regional_majority` | `regions.regional_*(obj, **kwargs)` |
| Short Aliases | `.mean`, `.sum`, `.count`, `.std`, `.var`, `.min`, `.max`, `.quantile`, `.skew`, `.kurtosis`, `.argmin`, `.argmax`, `.area_km2`, `.stats`, `.value_counts`, `.majority` | Identical to `.regional_*` |
| Coastal Preprocessing | `.fill_coastal_halo(**kwargs)` | `regionmaskx.plot.fill_coastal_halo(obj, **kwargs)` |

---

## 2. Two-Tier Pack Architecture (`regionmaskx` + `regionmaskx-data`)

To keep every platform wheel of `regionmaskx` compact (`<= 5.0 MiB`) while supporting heavy 10m global and national boundary datasets offline, packs are split into two tiers:

1. **Tier 1 (Core Embedded Pack — `regionmaskx`)**:
   - Compiled into `rust/regionmaskx-registry/assets/builtin-regions.rmx.zst` (`<= 1.5 MiB`, `RMXR` v2 `zstd -19` with per-dataset TOC and BLAKE3 checksums).
   - Ships `giorgi`, `srex`, `prudence`, `climate_indices`, `continents`, `htap`, `ar6.{all,land,ocean}`, and Natural Earth `110m` / `50m` (`v5_1_2` and `v5_0_0`).
   - Zero network access required after `pip install regionmaskx`.

2. **Tier 2 (Pure-Python Data Wheel — `regionmaskx-data`, `py3-none-any`)**:
   - Distributed as a separate architecture-independent wheel (`py3-none-any`) with zero compiled code, bundling high-resolution `RMXR` v2 `.rmx.zst` packs (e.g., Natural Earth `10m` `countries_10`, `land_10`, `us_states_10`, or domain-specific boundary collections).
   - Declares `regionmaskx.data_providers` entry points so `regionmaskx` discovers datasets automatically on first access without modifying the core wheel.
   - Alternatively, users can point `REGIONMASKX_DATA_DIR=/path/to/packs` (or `rmx.set_options(data_dir="/path/to/packs")`) to any directory containing `<dataset_id>.rmx.zst` or `overlay.rmx.zst`.

---

## 3. `regionmaskx.data_providers` Regional / China Boundary Pack Template

Below is a clean, generic template for packaging regional or China standard administrative boundary packs (compiled in pure Rust with `regionmaskx.compile_pack`) as a standalone `py3-none-any` wheel.

### Step 1: Compile the `.rmx.zst` Pack Offline

```python
import regionmaskx as rmx

# Convert GCJ-02 source coordinates to scientific WGS-84 during compilation
# and preserve administrative codes (`adcode`) as `number` for O(1) lookup.
rmx.compile_pack(
    "source_provinces.geojson",
    "src/regionmaskx_china_pack/data/china_provinces.rmx.zst",
    dataset_id="china.provinces",
    upstream_version="2024.1",
    gcj02_to_wgs84=True,
    number_col="adcode",
    name_col="name",
    abbrev_col="abbrev",
)
```

### Step 2: Package Layout & `pyproject.toml`

```text
regionmaskx-china-pack/
├── pyproject.toml
└── src/
    └── regionmaskx_china_pack/
        ├── __init__.py
        └── data/
            └── china_provinces.rmx.zst
```

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "regionmaskx-china-pack"
version = "0.1.0"
description = "Regional China boundary RMXR v2 data pack plugin for regionmaskx"
requires-python = ">=3.10"
dependencies = ["regionmaskx>=0.1.0"]

[project.entry-points."regionmaskx.data_providers"]
china_provinces = "regionmaskx_china_pack:load_china_provinces"

[tool.setuptools.package-data]
regionmaskx_china_pack = ["data/*.rmx.zst"]
```

### Step 3: Provider Loader (`src/regionmaskx_china_pack/__init__.py`)

```python
from importlib.resources import files
import regionmaskx as rmx


def load_china_provinces() -> rmx.Regions:
    pack_path = files(__package__).joinpath("data", "china_provinces.rmx.zst")
    return rmx.Regions.from_pack(
        str(pack_path),
        dataset_id="china.provinces",
        name="China Provinces",
        overlap=False,
    )
```

Once installed (`pip install --no-deps regionmaskx_china_pack-0.1.0-py3-none-any.whl`), `regionmaskx` discovers it lazily via `importlib.metadata.entry_points(group="regionmaskx.data_providers")`:

```python
import regionmaskx as rmx

print(rmx.list_providers())                  # ['china_provinces']
provinces = rmx.defined_regions.china_provinces
beijing = provinces[110000]                  # O(1) lookup by adcode
```

For Natural Earth `10m` Tier-2 overrides, register entry points matching keys such as `natural_earth_v5_1_2.countries_10`, `natural_earth_v5_1_2.land_10`, and `natural_earth_v5_1_2.us_states_10`.

---

## 4. `v0.1.0` PyPI & `crates.io` Publication Checklist

### Pre-Release Verification

1. **Single-Source Version Alignment**:
   - Confirm `[workspace.package].version = "0.1.0"` in root `Cargo.toml` matches the Git tag `v0.1.0` and `CHANGELOG.md` entry `## [0.1.0]`.
   - Confirm all sub-crates (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, `regionmaskx-py`) inherit `version.workspace = true`, `license.workspace = true`, and `repository.workspace = true`, and `pyproject.toml` keeps `dynamic = ["version"]`.
2. **Rust Quality & Offline Packaging Gates**:
   - `cargo fmt --check`
   - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude regionmaskx-py --no-deps`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `RUSTFLAGS="-D warnings" cargo test --release --workspace`
   - `cargo package --offline -p regionmaskx-core` and `cargo package --offline -p regionmaskx-defc` (verify `README.md`, `LICENSE` metadata, keywords, categories, and zero missing assets).
3. **Python Quality, Lazy-Import & Hygiene Gates**:
   - `ruff check src tests tools`
   - Verify bare `import regionmaskx` does **not** import `regionmaskx.xarray`, `xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, or `dask`.
   - Verify `import regionmaskx.xarray` registers `.rmx` idempotently on `xr.DataArray` and `xr.Dataset`.
   - Confirm `PYTHONDONTWRITEBYTECODE=1` and zero `__pycache__`, `.pyc`, or `.pytest_cache` artifacts in the repository.
4. **Tier-1 Asset & Wheel Size Budgets**:
   - Confirm `rust/regionmaskx-registry/assets/builtin-regions.rmx.zst` is `<= 1.5 MiB` (`1,572,864` bytes).
   - Confirm every built wheel stays `<= 5.0 MiB` (`5,242,880` bytes) with zero `.rs`, `.pyc`, or `__pycache__` entries.

### PyPI Release (`v0.1.0`)

1. Tag and push `v0.1.0` to trigger `.github/workflows/build-wheels.yml`, which builds and publishes the release wheels and creates or updates the GitHub Release for `v0.1.0`.
2. Verify all **30 wheels** (`cp310–cp315` × `manylinux2014_x86_64`, `manylinux2014_aarch64`, `macosx_arm64`, `macosx_x86_64`, `win_amd64`) pass wheel allowlist and smoke tests before the `publish` job uploads via PyPI Trusted Publishing (OIDC) and attaches `SHA256SUMS.txt` + release notes to the GitHub Release.
3. Post-publish smoke check and provenance verification in a clean environment:
   ```bash
   gh attestation verify <wheel-file>.whl --repo skyborn-org/regionmaskx
   gh attestation verify SHA256SUMS.txt --repo skyborn-org/regionmaskx
   python3 -B -m pip install "regionmaskx[xarray]==0.1.0"
   python3 -B -c "import regionmaskx as rmx; print(rmx.__version__, rmx.registry_info())"
   ```

### `crates.io` Release Order (`0.1.0`)

Publish the pure-Rust crates in topological dependency order (pinning workspace path dependencies with matching `version = "0.1.0"` before `regionmaskx-registry` is published):

1. `cargo publish -p regionmaskx-core` (wait for crates.io index visibility)
2. `cargo publish -p regionmaskx-defc` (wait for crates.io index visibility)
3. `cargo publish -p regionmaskx-registry` (bundles `assets/builtin-regions.rmx.zst` via `include_bytes!`)
4. Verify `docs.rs` builds succeed for all three crates (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`).
