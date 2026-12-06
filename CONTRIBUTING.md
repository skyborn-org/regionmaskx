# Contributing to regionmaskx

Thank you for contributing to **regionmaskx** — a pure-Rust drop-in replacement for `regionmask` with exact analytical fractional overlap, offline built-in climate/Natural Earth regions, native HEALPix/UGRID/curvilinear support, and fused regional reductions.

## Core Engineering Invariants

1. **Zero C/GDAL/GEOS/PROJ linkage**: The compiled extension (`regionmaskx._regionmaskx_rs`) must never link against `libgdal`, `libgeos`, `libproj`, `libsqlite`, `libcurl`, or `libzstd`. All polygon ingestion, spatial indexing, rasterization, clipping, HEALPix math, and coordinate transforms must run in pure Rust.
2. **Single-source versioning**: `[workspace.package].version` in [`Cargo.toml`](Cargo.toml) is the single source of truth. All sub-crates in `rust/*/Cargo.toml` must use `version.workspace = true`, and [`pyproject.toml`](pyproject.toml) must keep `dynamic = ["version"]`.
3. **Strict lazy-import contract**: `import regionmaskx` may only load stdlib, `numpy`, and `regionmaskx._regionmaskx_rs`. Heavy optional packages (`xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, `dask`) must remain strictly lazy behind PEP 562 `__getattr__` and function-scoped imports.
4. **Asset & wheel size budgets and zero bytecode clutter**:
   - Embedded Tier 1 pack [`rust/regionmaskx-registry/assets/builtin-regions.rmx.zst`](rust/regionmaskx-registry/assets/builtin-regions.rmx.zst) must use `RMXR` v2 and stay `<= 1.5 MiB` (`1,572,864` bytes).
   - Release wheels must stay `<= 3.0 MiB` (`3,145,728` bytes) with zero `.rs`, `.pyc`, or `__pycache__` entries.
   - Always run Python with `PYTHONDONTWRITEBYTECODE=1` or `python3 -B`, and never leave `__pycache__`, `.pyc`, `.pytest_cache`, or `target/` artifacts in the workspace.
5. **Privacy & local path hygiene**: Never commit private hostnames, internal cluster filesystem paths, confidential datasets, or personal filesystem paths.

## Development Setup (macOS Zero-SSD RAM Disk)

On macOS, [`tools/with_ramdisk.sh`](tools/with_ramdisk.sh) mounts a `3 GiB` APFS RAM disk (`RegionmaskxRAM`) with `.metadata_never_index`, exports `CARGO_TARGET_DIR`, `TMPDIR`, and `PYTHONDONTWRITEBYTECODE=1`, and prevents SSD write amplification:

```bash
# Run Rust tests in RAM
./tools/with_ramdisk.sh cargo test --release --workspace

# Build a release wheel in RAM and install without leaving bytecode
./tools/with_ramdisk.sh sh -c 'maturin build --release --out "$TMPDIR/wheels" && python3 -B -m pip install --no-deps --force-reinstall --no-cache-dir "$TMPDIR"/wheels/regionmaskx-*.whl'

# Refresh the compiled RMXR v2 offline region bundle
./tools/with_ramdisk.sh python3 -B tools/update_region_packs.py --format-version 2

# Clean or eject the RAM disk when finished
./tools/with_ramdisk.sh --clean
./tools/with_ramdisk.sh --eject
```

On Linux and Windows, use standard `cargo` and `maturin` commands with `PYTHONDONTWRITEBYTECODE=1`.

## Local Verification Checklist

Before opening a pull request, run all formatting, lint, Rust, Python, and hygiene checks:

```bash
# 1. Rust formatting, rustdoc, Clippy, and release tests
cargo fmt --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude regionmaskx-py --no-deps
cargo clippy --workspace --all-targets -- -D warnings
RUSTFLAGS="-D warnings" cargo test --release --workspace

# 2. Python lint, strict lazy-import gate, and pytest suite (zero bytecode)
ruff check src tests tools
PYTHONDONTWRITEBYTECODE=1 python3 -B -c "import json, sys, regionmaskx; bad = [m for m in ('xarray','pandas','geopandas','shapely','matplotlib','cartopy','dask') if m in sys.modules]; assert not bad, bad; print('OK')"
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v tests/

# 3. Privacy & bytecode hygiene check (must return zero matches)
find src tests tools -name "__pycache__" -o -name "*.pyc" -o -name ".pytest_cache"
```

## AI & Coding Agent Policy

AI coding assistants are welcome under active human supervision. You are responsible for reviewing, understanding, and locally verifying every line in your pull request before submission. Unreviewed automated PRs may be closed without review.

## Security

Please **do not** open public issues for security vulnerabilities. Follow [`SECURITY.md`](SECURITY.md) to submit a private report via GitHub Security Advisories.
