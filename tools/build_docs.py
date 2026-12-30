"""Build the regionmaskx static landing portal and MkDocs Material /reference/ subsite.

Pure-Python build script: extracts Python APIs statically from source modules
and PEP 561 ``.pyi`` stubs (via Griffe / mkdocstrings with ``allow_inspection:
false``) without compiling Rust.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
SRC_DIR = REPO_ROOT / "src"
REPO_URL = "https://github.com/skyborn-org/regionmaskx"

STATIC_ROOT_FILES = ("index.html", "atlas.html", "tokens.css", "styles.css", "app.js", ".nojekyll")

GUIDES: list[tuple[str, str, Path]] = [
    ("overview", "Overview & Quickstart", DOCS_DIR / "index.md"),
    ("migration", "Migrating from regionmask", DOCS_DIR / "migration.md"),
    (
        "unstructured-and-healpix",
        "Curvilinear, Unstructured & HEALPix",
        DOCS_DIR / "unstructured_and_healpix.md",
    ),
    (
        "china-boundaries-and-packs",
        "China Boundaries, Packs & Cartography",
        DOCS_DIR / "china_boundaries_and_packs.md",
    ),
    (
        "data-packs-and-release",
        "xarray Accessor, Data Packs & Release",
        DOCS_DIR / "data_packs_and_release.md",
    ),
    ("benchmarks", "Benchmarks", DOCS_DIR / "benchmarks.md"),
    ("architecture", "Architecture", REPO_ROOT / "ARCHITECTURE.md"),
]

API_MODULES: list[tuple[str, str, str]] = [
    ("overview", "Top-Level Package (regionmaskx)", "regionmaskx"),
    ("regions", "Regions & _OneRegion", "regionmaskx.core.regions"),
    ("mask", "Masking, ReductionPlan & RegionGroupBy", "regionmaskx.core.mask"),
    ("defined", "Built-In Defined Regions & Packs", "regionmaskx.defined"),
    ("coords", "Coordinate & Grid Detection", "regionmaskx.coords"),
    ("geo", "Geodetic & GCJ-02 Transforms", "regionmaskx.geo"),
    ("plot", "Cartographic & Region Plotting", "regionmaskx.plot"),
    ("xarray", "xarray Accessor (.rmx)", "regionmaskx.xarray"),
    ("options", "Global Options", "regionmaskx.options"),
    ("core-plot", "Core Plot Helpers", "regionmaskx.core.plot"),
    ("core-utils", "Core Utilities", "regionmaskx.core.utils"),
    ("native-rust-core", "Native Rust Core Stubs (_regionmaskx_rs)", "regionmaskx._regionmaskx_rs"),
]


def _read_version() -> str:
    cargo = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', cargo, flags=re.MULTILINE)
    return match.group(1) if match else "0.0.0"


def _copy_static_root(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in STATIC_ROOT_FILES:
        src = DOCS_DIR / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
    assets_src = DOCS_DIR / "assets"
    assets_dst = output_dir / "assets"
    if assets_src.exists():
        if assets_dst.exists():
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)


def _rewrite_guide_links(text: str, known_slugs: dict[str, str]) -> str:
    """Normalize intra-guide and repository-root links so strict MkDocs builds pass."""

    def _replace(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#", "mailto:", "assets/")):
            return match.group(0)
        path_part, sep, frag = target.partition("#")
        suffix = f"#{frag}" if sep else ""
        clean = path_part.lstrip("./")
        if clean.startswith("../"):
            clean = clean[3:]
        if clean.startswith("docs/assets/"):
            return f"[{label}](assets/{clean.removeprefix('docs/assets/')}{suffix})"
        if clean.startswith("docs/"):
            clean = clean.removeprefix("docs/")
        if clean in known_slugs:
            return f"[{label}]({known_slugs[clean]}.md{suffix})"
        repo_path = path_part.lstrip("./")
        if repo_path.startswith("../"):
            repo_path = repo_path[3:]
        return f"[{label}]({REPO_URL}/blob/main/{repo_path}{suffix})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _replace, text)


def _generate_api_docs(docs_root: Path) -> list[tuple[str, str]]:
    api_dir = docs_root / "api"
    api_dir.mkdir(parents=True, exist_ok=True)

    index_lines = [
        "# Python API Reference",
        "",
        "API signatures and docstrings below are statically extracted from `src/regionmaskx/` and the PEP 561 stub `src/regionmaskx/_regionmaskx_rs.pyi`.",
        "",
        "## Modules",
        "",
        "| Module | Description |",
        "| :--- | :--- |",
    ]

    nav_entries: list[tuple[str, str]] = [("API Index", "api/index.md")]
    for slug, title, module_path in API_MODULES:
        index_lines.append(f"| [`{module_path}`]({slug}.md) | {title} |")
        page = "\n".join(
            [
                f"# {title}",
                "",
                f"::: {module_path}",
                "    options:",
                "      show_root_heading: true",
                "      show_root_full_path: true",
                "      show_source: false",
                "      members_order: source",
                "      merge_init_into_class: true",
                "      separate_signature: true",
                "      show_signature_annotations: true",
                "",
            ]
        )
        (api_dir / f"{slug}.md").write_text(page, encoding="utf-8")
        nav_entries.append((title, f"api/{slug}.md"))

    (api_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    return nav_entries


def _generate_guides(docs_root: Path) -> list[tuple[str, str]]:
    guides_dir = docs_root / "guides"
    guides_dir.mkdir(parents=True, exist_ok=True)

    assets_dst = guides_dir / "assets"
    assets_dst.mkdir(parents=True, exist_ok=True)
    for svg_path in (DOCS_DIR / "assets").glob("*.svg"):
        shutil.copy2(svg_path, assets_dst / svg_path.name)

    known_slugs: dict[str, str] = {src_path.name: slug for slug, _title, src_path in GUIDES}
    known_slugs["ARCHITECTURE.md"] = "architecture"

    nav_entries: list[tuple[str, str]] = []
    for slug, title, src_path in GUIDES:
        raw = src_path.read_text(encoding="utf-8")
        content = _rewrite_guide_links(raw, known_slugs)
        (guides_dir / f"{slug}.md").write_text(content, encoding="utf-8")
        nav_entries.append((title, f"guides/{slug}.md"))

    return nav_entries


def _write_home_page(docs_root: Path, version: str) -> None:
    home = f"""# regionmaskx Reference Documentation

Welcome to the searchable reference documentation for **regionmaskx** (`v{version}`), the pure-Rust drop-in replacement for `regionmask` with analytical fractional overlap, 16 offline `RMXR` v2 datasets, native HEALPix, and fused zonal statistics.

<div class="grid cards" markdown>

-   **Technical Guides**

    Read all 7 rendered guides covering migration from `regionmask`, unstructured & HEALPix grids, China standard boundaries & packs, `.rmx` xarray accessor, benchmarks, and 4-crate architecture.

    [Browse Guides](guides/overview.md)

-   **Python API Reference**

    Full signatures, type annotations, and docstrings for `Regions`, `_OneRegion`, `ReductionPlan`, `defined_regions`, `compile_pack`, plotting helpers, and the native `_regionmaskx_rs` Rust stub.

    [Browse Python API](api/index.md)

-   **Landing Page & Architecture Atlas**

    Return to the interactive launch overview or explore the zoomable 4-crate & RMXR v2 blueprint canvas.

    <a href="../">Landing Page</a> · <a href="../atlas.html">Architecture Atlas</a>

</div>
"""
    (docs_root / "index.md").write_text(home, encoding="utf-8")


def _stage_a11y_assets(docs_root: Path) -> None:
    for rel_path in (Path("stylesheets/a11y.css"), Path("javascripts/a11y.js")):
        src = DOCS_DIR / rel_path
        dst = docs_root / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _write_mkdocs_config(
    stage_dir: Path,
    guide_nav: list[tuple[str, str]],
    api_nav: list[tuple[str, str]],
) -> Path:
    def _yaml_nav(items: list[tuple[str, str]], indent: int = 4) -> str:
        pad = " " * indent
        return "\n".join(f'{pad}- "{label}": {path}' for label, path in items)

    config = f"""site_name: regionmaskx Documentation
site_description: Pure-Rust spatial masking, analytical fractional overlap, and fused zonal statistics
repo_name: skyborn-org/regionmaskx
repo_url: {REPO_URL}
docs_dir: docs
use_directory_urls: true

theme:
  name: material
  palette:
    - media: "(prefers-color-scheme: light)"
      scheme: default
      primary: teal
      accent: deep orange
      toggle:
        icon: material/brightness-7
        name: Switch to dark mode
    - media: "(prefers-color-scheme: dark)"
      scheme: slate
      primary: teal
      accent: deep orange
      toggle:
        icon: material/brightness-4
        name: Switch to light mode
  features:
    - navigation.tabs
    - navigation.sections
    - navigation.top
    - navigation.indexes
    - search.suggest
    - search.highlight
    - content.code.copy

plugins:
  - search
  - mkdocstrings:
      default_handler: python
      handlers:
        python:
          paths:
            - "{SRC_DIR.as_posix()}"
          options:
            allow_inspection: false
            docstring_style: numpy
            show_source: false
            show_root_heading: true
            merge_init_into_class: true
            separate_signature: true
            show_signature_annotations: true

markdown_extensions:
  - admonition
  - attr_list
  - md_in_html
  - tables
  - toc:
      permalink: true
  - pymdownx.details
  - pymdownx.highlight:
      anchor_linenums: true
  - pymdownx.superfences

extra_css:
  - stylesheets/a11y.css

extra_javascript:
  - javascripts/a11y.js

nav:
  - Home: index.md
  - Guides:
{_yaml_nav(guide_nav)}
  - Python API:
{_yaml_nav(api_nav)}
"""
    cfg_path = stage_dir / "mkdocs.yml"
    cfg_path.write_text(config, encoding="utf-8")
    return cfg_path


def build_docs(output_dir: Path) -> None:
    version = _read_version()
    _copy_static_root(output_dir)

    with tempfile.TemporaryDirectory(prefix="regionmaskx-docs-") as tmp:
        stage_dir = Path(tmp)
        docs_root = stage_dir / "docs"
        docs_root.mkdir(parents=True, exist_ok=True)

        guide_nav = _generate_guides(docs_root)
        api_nav = _generate_api_docs(docs_root)
        _write_home_page(docs_root, version)
        _stage_a11y_assets(docs_root)
        cfg_path = _write_mkdocs_config(stage_dir, guide_nav, api_nav)

        site_dir = output_dir / "reference"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "mkdocs",
                "build",
                "--strict",
                "-f",
                str(cfg_path),
                "-d",
                str(site_dir),
            ],
            check=True,
            env=env,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build regionmaskx landing page and MkDocs reference subsite."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination HTML directory (e.g. $READTHEDOCS_OUTPUT/html).",
    )
    args = parser.parse_args(argv)
    build_docs(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
