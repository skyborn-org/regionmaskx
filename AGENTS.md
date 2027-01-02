# regionmaskx Agent & Developer Guide (`AGENTS.md`)

**regionmaskx** is a pure-Rust drop-in replacement for `regionmask` backed by a 4-crate Rust workspace (`rust/regionmaskx-defc`, `rust/regionmaskx-registry`, `rust/regionmaskx-core`, `rust/regionmaskx-py`) and a lazy PEP 562 Python package (`src/regionmaskx/`).

## 1. Core Engineering Invariants

1. **Zero C/GDAL/GEOS/PROJ linkage**: `regionmaskx._regionmaskx_rs` must never link against `libgdal`, `libgeos`, `libproj`, `libsqlite`, `libcurl`, or `libzstd`.
2. **Single-source versioning**: `[workspace.package].version` in `Cargo.toml` is the single source of truth; all sub-crates in `rust/*/Cargo.toml` inherit `version.workspace = true` and `pyproject.toml` keeps `dynamic = ["version"]`.
3. **Strict lazy-import contract**: `import regionmaskx` may only load stdlib, `numpy`, and `regionmaskx._regionmaskx_rs`. Heavy optional packages (`xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, `dask`) must stay lazy behind PEP 562 `__getattr__` and function-scoped imports.
4. **Asset, wheel & bytecode hygiene**:
   - `rust/regionmaskx-registry/assets/builtin-regions.rmx.zst` must remain `RMXR` v2 and `<= 1.5 MiB` (`1,572,864` bytes).
   - Release wheels must stay `<= 5.0 MiB` (`5,242,880` bytes) with zero `.rs`, `.pyc`, or `__pycache__` entries.
   - Always run Python with `PYTHONDONTWRITEBYTECODE=1` and `python3 -B`, and never leave `__pycache__`, `.pyc`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, or `target/` artifacts in the workspace.
5. **Privacy & local path hygiene**: Never commit private hostnames, internal cluster paths, confidential datasets, or local filesystem paths.
6. **Lint & guardrail hygiene**: Never add `#[allow(dead_code)]` or bare `#[allow(clippy::...)]` for safety lints (use `#[expect(clippy::..., reason = "...")]` or fix the site).

## 2. Local Setup & Single-Gate Verification

`tools/fast_verify.py` is the single source of truth shared by `.pre-commit-config.yaml`, `.github/workflows/ci.yml` (`hygiene-check` and `rust-quality`), and local verification. Full CI matrices (`FULL_RUST_OS_MATRIX` and `FULL_PYTHON_MATRIX`, used on `push` to `main`, scheduled runs, and `full-ci`-labeled PRs) include `ubuntu-24.04-arm` alongside `ubuntu-24.04` and `windows-latest`, while standard PRs run the fast single-runner matrix on `ubuntu-24.04`. Install the git hooks once per clone:

```bash
pre-commit install
pre-commit run --all-files
```

Before opening a pull request, run the canonical verification gates with bytecode disabled and no on-disk caches:

```bash
# 1. Diff-aware local static verification (auto-selects Python/Rust/tools/check_contrast.py checks from git diff; skip local Rust/pytest on macOS SSD)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --skip-rust --no-pytest

# 1b. Inspect CI routing plan & run planner/guardrail unit tests locally
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --ci-plan
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v tests/test_ci_guardrails.py tests/test_fast_verify.py

# 2. Full CI-parity hygiene gate (direct Ruff check & format --check on src tests tools, Mypy 3.10 & 3.12
#    with --cache-dir=/dev/null on src/regionmaskx tools, actionlint, tools/check_contrast.py, guardrails & CPD <= 2.0%)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py  # standalone guardrail check (includes pinned upstream SHA-256 verification)
ruff format --check --no-cache src tests tools
ruff format --no-cache src tests tools  # auto-format Python files

# 3. Full CI-parity Rust quality gate (pass --ramdisk on macOS to avoid SSD writes)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality --ramdisk

# 4. Rust workspace tests & Python pytest suite (offload to Linux/CI or compute node;
#    on macOS, wrap Rust tests with ./tools/with_ramdisk.sh and avoid local heavy numerical runs)
#    Install the declared `all` extra (xarray, cf-xarray, dask, matplotlib, cartopy, geopandas, shapely, pyproj)
#    alongside pytest to match the primary Linux CI `full-optional` lane:
./tools/with_ramdisk.sh env RUSTFLAGS="-D warnings" cargo test --release --workspace
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pip install --no-cache-dir ".[all]" pytest  # run on Linux/CI/compute node
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v tests/  # run on Linux/CI/compute node

# 5. Strict lazy-import check & zero-cache verification (offload import test if running alongside compiled wheel)
find src tests tools -name "__pycache__" -o -name "*.pyc" -o -name ".pytest_cache" -o -name ".ruff_cache" -o -name ".mypy_cache"

# 5b. Free-threaded Python 3.14t GIL & concurrency verification (mirrors CI free-threaded-test;
#     run on Linux/CI/compute node, or on macOS strictly via RAM disk)
./tools/with_ramdisk.sh sh -c '
  set -euo pipefail
  uv python install --managed-python 3.14t
  PY314T=$(uv python find --managed-python 3.14t)
  uv venv --python "$PY314T" "$TMPDIR/venv-314t"
  uv pip install --python "$TMPDIR/venv-314t/bin/python" "maturin>=1.0,<2.0" numpy pytest
  CARGO_TARGET_DIR="$TMPDIR/target-314t" PYTHONDONTWRITEBYTECODE=1 \
    "$TMPDIR/venv-314t/bin/maturin" build --release --strip --out "$TMPDIR/wheels-314t" -i "$TMPDIR/venv-314t/bin/python"
  WHL=$(find "$TMPDIR/wheels-314t" -name "regionmaskx-*-cp314-cp314t-*.whl" | head -n 1)
  uv pip install --python "$TMPDIR/venv-314t/bin/python" --no-deps --force-reinstall "$WHL"
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/venv-314t/bin/python" -B -c "import sys, warnings; warnings.simplefilter(\"error\", RuntimeWarning); import regionmaskx, regionmaskx._regionmaskx_rs; assert sys._is_gil_enabled() is False"
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/venv-314t/bin/python" -B -m pytest -p no:cacheprovider -v tests/test_free_threading_safety.py tests/test_constructor_concurrency.py
'

# 6. Documentation build (mirrors CI docs-build & .readthedocs.yaml without compiling Rust;
#    run in Linux CI / an isolated venv on remote compute, or on macOS strictly via RAM disk)
./tools/with_ramdisk.sh sh -c '
  python3 -B -m venv "$TMPDIR/docs-venv" &&
  "$TMPDIR/docs-venv/bin/python" -B -m pip install --no-cache-dir -r docs/requirements.txt &&
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/docs-venv/bin/python" -B tools/build_docs.py --output "$TMPDIR/regionmaskx-docs-html"
'

# 7. Source distribution (sdist) build & unpacked rebuild smoke test (mirrors CI build_sdist;
#    run on Linux/CI/compute node, or on macOS strictly via RAM disk)
./tools/with_ramdisk.sh sh -c '
  set -euo pipefail
  PYTHONDONTWRITEBYTECODE=1 maturin sdist --out "$TMPDIR/sdist-out"
  mkdir -p "$TMPDIR/sdist-verify/src" "$TMPDIR/sdist-verify/target"
  tar -xzf "$TMPDIR/sdist-out"/regionmaskx-*.tar.gz -C "$TMPDIR/sdist-verify/src"
  UNPACKED=$(find "$TMPDIR/sdist-verify/src" -mindepth 1 -maxdepth 1 -type d | head -n 1)
  cd "$TMPDIR/sdist-verify"
  python3 -B -m venv "$TMPDIR/sdist-verify/venv"
  "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir "maturin>=1.0,<2.0" numpy
  CARGO_TARGET_DIR="$TMPDIR/sdist-verify/target" PYTHONDONTWRITEBYTECODE=1 \
    "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir --no-build-isolation --no-deps "$UNPACKED"
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/sdist-verify/venv/bin/python" -B -c "import regionmaskx as rmx; print(rmx.__version__, rmx.registry_info())"
'
```

On macOS, always pass `--ramdisk` to `tools/fast_verify.py` or wrap `cargo`/`maturin` commands with `./tools/with_ramdisk.sh` (building wheels into `$TMPDIR/wheels`, never `/tmp/wheels`; see `CONTRIBUTING.md`), then run `./tools/with_ramdisk.sh --clean` / `--eject`; offload full `pytest` and numerical workloads to Linux CI or a remote compute node.

### Upstream Region Pack Checksum Refresh

Every entry in `UPSTREAM_SOURCES` and `TIER2_SOURCES` (`tools/update_region_packs.py`) must pin a verified 64-character lowercase hex `sha256` digest, and `download_direct()` fails closed by default. `.github/workflows/upstream-sync.yml` runs strictly in fail-closed mode and `tools/check_ci_guardrails.py` forbids `--refresh-checksums` in any workflow file.

During a planned upstream dataset version bump, maintainers refresh digests locally:

```bash
# 1. Download archives in local maintainer mode and print computed SHA-256 digests + dataset diff
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/update_region_packs.py --refresh-checksums --dry-run
# (Optional: include --tier2-dir "$TMPDIR/tier2" --tier2-presets all to refresh Tier-2 digests)

# 2. Review the printed SHA-256 digests and per-dataset BLAKE3 diff, update UPSTREAM_SOURCES / TIER2_SOURCES
#    in tools/update_region_packs.py, then verify guardrails locally before opening a PR
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py
```

## 3. AI & Coding Agent Policy

AI coding assistants are welcome under active human supervision. You are responsible for reviewing, understanding, and locally verifying every line in your pull request before submission. Unreviewed automated PRs may be closed without review.
