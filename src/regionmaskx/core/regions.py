"""Core region container classes and functional helpers (upstream-compatible module layout)."""

from __future__ import annotations

from . import (
    RegionGroupBy,
    ReductionPlan,
    Regions,
    _OneRegion,
    compare_regions,
    flatten_3D_mask,
    from_geopandas,
    healpix_centers,
    mask_3D_geopandas,
    mask_geopandas,
    set_region_indexes,
)

__all__ = [
    "Regions",
    "_OneRegion",
    "ReductionPlan",
    "RegionGroupBy",
    "from_geopandas",
    "mask_geopandas",
    "mask_3D_geopandas",
    "flatten_3D_mask",
    "compare_regions",
    "healpix_centers",
    "set_region_indexes",
]
