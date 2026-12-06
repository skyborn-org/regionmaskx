# Security Policy

## Architecture & Attack Surface

`regionmaskx` parses and evaluates geospatial boundary vectors (`.geojson`, `.shp`/`.dbf`, WKB/EWKB, `__geo_interface__`, and compiled `RMXR` v1/v2 `.rmx.zst` packs) using pure-Rust, bounds-checked code (`regionmaskx-core`, `regionmaskx-defc`, `regionmaskx-registry`, `regionmaskx-py`) without linking C geospatial libraries (`libgdal`, `libgeos`, `libproj`, `libsqlite`, `libcurl`, or `libzstd`). Embedded and external `RMXR` region packs are verified with BLAKE3 payload digests prior to dataset construction. Dependencies are continuously checked against RustSec advisories and license/source policies in [`deny.toml`](deny.toml) via [`.github/workflows/security.yml`](.github/workflows/security.yml).

## Supported Versions

Security fixes are provided for the current release series on `main`:

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/skyborn-org/regionmaskx/security/advisories/new) for `skyborn-org/regionmaskx` so maintainers can investigate and prepare a coordinated fix prior to public disclosure.

When submitting a report, please include:

- Affected `regionmaskx` version (`python3 -B -c "import regionmaskx; print(regionmaskx.__version__)"`) and installation method (PyPI wheel or source build)
- Operating system, architecture, and Python version
- Minimal reproduction steps or malformed boundary file / `.rmx.zst` pack triggering the issue
- Expected vs. actual behavior and potential security impact (for example, out-of-bounds read/panic, integer overflow in varint/polygon ring decoding, unbounded memory allocation, or unsafe strided buffer indexing)

## Disclosure Process

1. Maintainers acknowledge receipt and assess severity and affected versions.
2. A fix is developed and verified in private alongside a regression test.
3. A patched release is published under Apache-2.0 and an advisory is disclosed with reporter credit if requested.
