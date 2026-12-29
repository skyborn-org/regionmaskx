"""Shared lazy optional-dependency loader and install-hint registry.

Kept strictly stdlib-only so importing this module never pulls in ``numpy`` or
any optional runtime dependency.
"""

from __future__ import annotations

import importlib
from typing import Any

# Canonical optional extras declared in pyproject.toml (excluding ``dev``).
OPTIONAL_EXTRAS: tuple[str, ...] = (
    "xarray",
    "dask",
    "plot",
    "geopandas",
    "crs",
    "all",
)

# Map top-level optional package name -> (pyproject extra name or None, pip install command).
OPTIONAL_DEP_SPECS: dict[str, tuple[str | None, str]] = {
    "xarray": ("xarray", 'pip install "regionmaskx[xarray]"'),
    "dask": ("dask", 'pip install "regionmaskx[dask]"'),
    "matplotlib": ("plot", 'pip install "regionmaskx[plot]"'),
    "cartopy": ("plot", 'pip install "regionmaskx[plot]"'),
    "shapely": ("geopandas", 'pip install "regionmaskx[geopandas]"'),
    "geopandas": ("geopandas", 'pip install "regionmaskx[geopandas]"'),
    "pyproj": ("crs", 'pip install "regionmaskx[crs]"'),
    "pandas": (None, "pip install pandas"),
    "pyarrow": (None, "pip install pyarrow"),
    "polars": (None, "pip install polars"),
}


def format_install_command(module_name: str, *, extra: str | None = None) -> str:
    """Return a copy-pasteable ``pip install`` command for *module_name* or *extra*."""
    if extra is not None:
        return f'pip install "regionmaskx[{extra}]"'
    root = module_name.split(".", 1)[0]
    spec = OPTIONAL_DEP_SPECS.get(root)
    if spec is not None:
        return spec[1]
    return f"pip install {root}"


def import_optional_dependency(
    module_name: str,
    *,
    feature: str | None = None,
    extra: str | None = None,
) -> Any:
    """Import *module_name* lazily or raise an actionable ``ImportError``."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        root = module_name.split(".", 1)[0]
        install_cmd = format_install_command(root, extra=extra)
        if feature:
            msg = (
                f"{root} is required for {feature}. "
                f"Install it with `{install_cmd}`."
            )
        else:
            msg = (
                f"{root} is required for this operation. "
                f"Install it with `{install_cmd}`."
            )
        raise ImportError(msg) from exc


def try_import_optional(module_name: str) -> Any | None:
    """Return the imported module *module_name*, or ``None`` if unavailable."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None
