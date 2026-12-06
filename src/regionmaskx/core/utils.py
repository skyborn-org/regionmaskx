"""Compatibility shim mirroring ``regionmask.core.utils`` helpers."""

from __future__ import annotations

from ..coords import is_dask_collection, is_xarray_object
from . import (
    compare_regions,
    flatten_3D_mask,
    from_geopandas,
    healpix_centers,
    mask_3D_geopandas,
    mask_geopandas,
    set_region_indexes,
)

__all__ = [
    "from_geopandas",
    "mask_geopandas",
    "mask_3D_geopandas",
    "flatten_3D_mask",
    "compare_regions",
    "healpix_centers",
    "set_region_indexes",
    "is_xarray_object",
    "is_dask_collection",
]
