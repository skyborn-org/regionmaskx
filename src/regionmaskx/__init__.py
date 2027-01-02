"""regionmaskx: High-speed, low-memory pure-Rust regionmask replacement."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pkgutil import extend_path
from typing import Any

# Allow `PYTHONPATH=src` dev runs to discover the compiled `_regionmaskx_rs` extension in site-packages.
__path__ = extend_path(__path__, __name__)

try:
    from ._regionmaskx_rs import __version__, core_capabilities, registry_info
except ImportError:  # pragma: no cover
    try:
        __version__ = _pkg_version("regionmaskx")
    except PackageNotFoundError:
        __version__ = "0.1.1+unbuilt"

    def registry_info() -> dict[str, Any]:
        raise ImportError("regionmaskx._regionmaskx_rs extension is not built")

    def core_capabilities() -> dict[str, Any]:
        raise ImportError("regionmaskx._regionmaskx_rs extension is not built")


_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "Regions": ("regionmaskx.core", "Regions"),
    "CompactMask3D": ("regionmaskx.core", "CompactMask3D"),
    "BitpackedMask3D": ("regionmaskx.core", "BitpackedMask3D"),
    "SparseMask3D": ("regionmaskx.core", "SparseMask3D"),
    "pack_bitpacked_mask": ("regionmaskx.core", "pack_bitpacked_mask"),
    "unpack_bitpacked_mask": ("regionmaskx.core", "unpack_bitpacked_mask"),
    "ReductionPlan": ("regionmaskx.core", "ReductionPlan"),
    "RegionGroupBy": ("regionmaskx.core", "RegionGroupBy"),
    "_OneRegion": ("regionmaskx.core", "_OneRegion"),
    "from_geopandas": ("regionmaskx.core", "from_geopandas"),
    "mask_geopandas": ("regionmaskx.core", "mask_geopandas"),
    "mask_3D_geopandas": ("regionmaskx.core", "mask_3D_geopandas"),
    "flatten_3D_mask": ("regionmaskx.core", "flatten_3D_mask"),
    "compare_regions": ("regionmaskx.core", "compare_regions"),
    "set_region_indexes": ("regionmaskx.core", "set_region_indexes"),
    "healpix_centers": ("regionmaskx.core", "healpix_centers"),
    "defined_regions": ("regionmaskx.defined", "defined_regions"),
    "compile_pack": ("regionmaskx.defined", "compile_pack"),
    "register_provider": ("regionmaskx.defined", "register_provider"),
    "list_providers": ("regionmaskx.defined", "list_providers"),
    "get_options": ("regionmaskx.options", "get_options"),
    "set_options": ("regionmaskx.options", "set_options"),
    "gcj02_to_wgs84": ("regionmaskx.geo", "gcj02_to_wgs84"),
    "wgs84_to_gcj02": ("regionmaskx.geo", "wgs84_to_gcj02"),
    "plot_3D_mask": ("regionmaskx.plot", "plot_3D_mask"),
    "clip_by_region": ("regionmaskx.plot", "clip_by_region"),
    "fill_coastal_halo": ("regionmaskx.plot", "fill_coastal_halo"),
    "add_mini_axes": ("regionmaskx.plot", "add_mini_axes"),
    "add_nine_dash_line": ("regionmaskx.plot", "add_nine_dash_line"),
    "register_xarray_accessor": ("regionmaskx.xarray", "register_xarray_accessor"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_ATTRS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals()))


__all__ = [
    "__version__",
    "Regions",
    "CompactMask3D",
    "BitpackedMask3D",
    "SparseMask3D",
    "pack_bitpacked_mask",
    "unpack_bitpacked_mask",
    "ReductionPlan",
    "RegionGroupBy",
    "_OneRegion",
    "defined_regions",
    "compile_pack",
    "register_provider",
    "list_providers",
    "from_geopandas",
    "mask_geopandas",
    "mask_3D_geopandas",
    "flatten_3D_mask",
    "compare_regions",
    "set_region_indexes",
    "healpix_centers",
    "plot_3D_mask",
    "clip_by_region",
    "fill_coastal_halo",
    "add_mini_axes",
    "add_nine_dash_line",
    "register_xarray_accessor",
    "get_options",
    "set_options",
    "gcj02_to_wgs84",
    "wgs84_to_gcj02",
    "core_capabilities",
    "registry_info",
]
