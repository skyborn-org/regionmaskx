"""Compatibility shim mirroring ``regionmask.core.mask`` helpers."""

from __future__ import annotations

from . import (
    Regions,
    flatten_3D_mask,
    mask_3D_geopandas,
    mask_geopandas,
)

__all__ = [
    "Regions",
    "flatten_3D_mask",
    "mask_geopandas",
    "mask_3D_geopandas",
]
