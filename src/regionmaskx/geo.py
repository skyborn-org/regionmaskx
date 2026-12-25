"""Pure-Rust WGS-84 <-> GCJ-02 coordinate transforms."""

from __future__ import annotations

from typing import Any, cast, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _regionmaskx_rs as _rs


@overload
def gcj02_to_wgs84(lon: float, lat: float) -> tuple[float, float]: ...


@overload
def gcj02_to_wgs84(
    lon: ArrayLike, lat: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


def gcj02_to_wgs84(lon: float | ArrayLike, lat: float | ArrayLike) -> tuple[Any, Any]:
    """Convert GCJ-02 coordinates to WGS-84 using the pure-Rust engine."""
    if np.isscalar(lon) and np.isscalar(lat):
        return _rs.gcj02_to_wgs84(float(cast(Any, lon)), float(cast(Any, lat)))
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    return _rs.gcj02_to_wgs84(lon_arr, lat_arr)


@overload
def wgs84_to_gcj02(lon: float, lat: float) -> tuple[float, float]: ...


@overload
def wgs84_to_gcj02(
    lon: ArrayLike, lat: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


def wgs84_to_gcj02(lon: float | ArrayLike, lat: float | ArrayLike) -> tuple[Any, Any]:
    """Convert WGS-84 coordinates to GCJ-02 using the pure-Rust engine."""
    if np.isscalar(lon) and np.isscalar(lat):
        return _rs.wgs84_to_gcj02(float(cast(Any, lon)), float(cast(Any, lat)))
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    return _rs.wgs84_to_gcj02(lon_arr, lat_arr)
