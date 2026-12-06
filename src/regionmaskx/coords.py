"""Fast coordinate extraction, CF detection, CRS/bounds diagnostics, and Dask chunk support."""

from __future__ import annotations

import hashlib
import threading
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_LON_CANDIDATES = ("lon", "longitude", "nav_lon", "Longitude", "LON", "x")
_LAT_CANDIDATES = ("lat", "latitude", "nav_lat", "Latitude", "LAT", "y")


def is_xarray_object(obj: Any) -> bool:
    """Return True if *obj* is an xarray DataArray or Dataset without importing xarray."""
    return type(obj).__module__.startswith("xarray")


def is_dask_collection(obj: Any) -> bool:
    """Return True if *obj* (or its underlying data) is Dask-backed without importing dask."""
    data = getattr(obj, "data", obj)
    return hasattr(data, "chunks") and hasattr(data, "dask")


@dataclass(slots=True)
class GridCoords:
    """Normalized coordinate container extracted from NumPy or xarray inputs."""

    kind: str  # "rectilinear" | "curvilinear" | "unstructured"
    lon: NDArray[np.float64]
    lat: NDArray[np.float64]
    dims: tuple[str, ...]
    coords: dict[str, Any]
    is_xarray: bool
    is_dask: bool
    lon_source: Any = None
    lat_source: Any = None


def _as_f64_contiguous(arr: Any, name: str) -> NDArray[np.float64]:
    out = np.asarray(arr, dtype=np.float64)
    if not out.flags["C_CONTIGUOUS"]:
        out = np.ascontiguousarray(out, dtype=np.float64)
    if out.size == 0:
        raise ValueError(f"{name} coordinate array must not be empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} coordinate array contains NaN or Inf values")
    return out


def _check_radian_units(coord_obj: Any, name: str) -> None:
    attrs = getattr(coord_obj, "attrs", None)
    if not attrs:
        return
    units = str(attrs.get("units", "")).lower()
    if "radian" in units:
        warnings.warn(
            f"Coordinate '{name}' has units={attrs.get('units')!r}; "
            "regionmaskx expects degrees. Convert radians to degrees first.",
            UserWarning,
            stacklevel=3,
        )


def _find_cf_coord(obj: Any, axis: str, std_name: str, unit_hint: str, fallbacks: tuple[str, ...]) -> Any:
    coords = obj.coords
    # 1. Exact CF attributes
    for cname, cval in coords.items():
        attrs = getattr(cval, "attrs", {})
        if attrs.get("standard_name") == std_name or attrs.get("axis") == axis:
            return cval
    # 2. CF units hint
    for cname, cval in coords.items():
        attrs = getattr(cval, "attrs", {})
        if unit_hint in str(attrs.get("units", "")).lower():
            return cval
    # 3. Common coordinate names
    for name in fallbacks:
        if name in coords:
            return coords[name]
    # 4. Case-insensitive fallback
    lower_map = {str(k).lower(): k for k in coords}
    for name in fallbacks:
        key = lower_map.get(name.lower())
        if key is not None:
            return coords[key]
    raise KeyError(
        f"Could not detect {std_name} coordinate in xarray object; "
        f"available coords: {list(coords)}"
    )


def detect_coord_pair(obj: Any, *, use_cf: bool | None = None) -> tuple[Any, Any]:
    """Locate ``(lon, lat)`` coordinate objects on an xarray DataArray/Dataset."""
    if use_cf is False:
        return obj.coords["lon"], obj.coords["lat"]
    lon_obj = _find_cf_coord(obj, "X", "longitude", "degrees_east", _LON_CANDIDATES)
    lat_obj = _find_cf_coord(obj, "Y", "latitude", "degrees_north", _LAT_CANDIDATES)
    return lon_obj, lat_obj


def extract_grid_coords(
    lon_or_obj: Any,
    lat: Any = None,
    *,
    use_cf: bool | None = None,
    unstructured: bool = False,
) -> GridCoords:
    """Extract contiguous ``float64`` coordinate arrays and metadata from NumPy or xarray."""
    from_xr = is_xarray_object(lon_or_obj) or (lat is not None and is_xarray_object(lat))

    if lat is None:
        if not is_xarray_object(lon_or_obj):
            raise TypeError(
                "When passing NumPy arrays, both 'lon' and 'lat' must be provided; "
                "pass an xarray DataArray/Dataset for single-argument coordinate detection."
            )
        lon_obj, lat_obj = detect_coord_pair(lon_or_obj, use_cf=use_cf)
    else:
        lon_obj = lon_or_obj
        lat_obj = lat

    _check_radian_units(lon_obj, getattr(lon_obj, "name", "lon") or "lon")
    _check_radian_units(lat_obj, getattr(lat_obj, "name", "lat") or "lat")

    dask_backed = is_dask_collection(lon_obj) or is_dask_collection(lat_obj)

    lon_vals = _as_f64_contiguous(getattr(lon_obj, "data", lon_obj), "lon")
    lat_vals = _as_f64_contiguous(getattr(lat_obj, "data", lat_obj), "lat")

    if lon_vals.ndim == 1 and lat_vals.ndim == 1:
        is_unstructured = unstructured
        if not is_unstructured and is_xarray_object(lon_obj) and is_xarray_object(lat_obj):
            if lon_obj.dims == lat_obj.dims and (
                lon_obj.name != lon_obj.dims[0] or lat_obj.name != lat_obj.dims[0]
            ):
                is_unstructured = True

        if is_unstructured:
            if lon_vals.shape != lat_vals.shape:
                raise ValueError(
                    f"Unstructured coordinates must have identical 1D lengths, "
                    f"got lon={lon_vals.shape}, lat={lat_vals.shape}"
                )
            if is_xarray_object(lon_obj):
                dims = tuple(str(d) for d in lon_obj.dims)
                coords = {dims[0]: lon_obj.coords[dims[0]]} if dims[0] in lon_obj.coords else {}
                coords[str(lon_obj.name or "lon")] = lon_obj
                coords[str(lat_obj.name or "lat")] = lat_obj
            else:
                dims = ("cell",)
                coords = {}
            return GridCoords(
                kind="unstructured",
                lon=lon_vals,
                lat=lat_vals,
                dims=dims,
                coords=coords,
                is_xarray=from_xr,
                is_dask=dask_backed,
                lon_source=lon_obj,
                lat_source=lat_obj,
            )

        lat_dim = str(lat_obj.dims[0]) if is_xarray_object(lat_obj) else "lat"
        lon_dim = str(lon_obj.dims[0]) if is_xarray_object(lon_obj) else "lon"
        coords = {}
        if is_xarray_object(lat_obj):
            coords[lat_dim] = lat_obj
        else:
            coords[lat_dim] = lat_vals
        if is_xarray_object(lon_obj):
            coords[lon_dim] = lon_obj
        else:
            coords[lon_dim] = lon_vals
        return GridCoords(
            kind="rectilinear",
            lon=lon_vals,
            lat=lat_vals,
            dims=(lat_dim, lon_dim),
            coords=coords,
            is_xarray=from_xr,
            is_dask=dask_backed,
            lon_source=lon_obj,
            lat_source=lat_obj,
        )

    if lon_vals.ndim == 2 and lat_vals.ndim == 2:
        if lon_vals.shape != lat_vals.shape:
            raise ValueError(
                f"Curvilinear lon shape {lon_vals.shape} does not match lat shape {lat_vals.shape}"
            )
        if is_xarray_object(lat_obj):
            dims = tuple(str(d) for d in lat_obj.dims)
            coords = {
                str(lat_obj.name or "lat"): lat_obj,
                str(lon_obj.name or "lon"): lon_obj,
            }
            for d in dims:
                if d in lat_obj.coords:
                    coords[d] = lat_obj.coords[d]
        else:
            dims = ("y", "x")
            coords = {}
        return GridCoords(
            kind="curvilinear",
            lon=lon_vals,
            lat=lat_vals,
            dims=dims,
            coords=coords,
            is_xarray=from_xr,
            is_dask=dask_backed,
            lon_source=lon_obj,
            lat_source=lat_obj,
        )

    raise ValueError(
        f"Unsupported coordinate dimensions: lon.ndim={lon_vals.ndim}, lat.ndim={lat_vals.ndim} "
        "(expected both 1D or both 2D)"
    )


def validate_bounds_and_crs(
    grid_lon: NDArray[np.float64],
    grid_lat: NDArray[np.float64],
    region_bboxes: tuple[float, float, float, float] | list[tuple[float, float, float, float]],
    wrap_lon: bool,
    regions_crs: str | None = "EPSG:4326",
) -> None:
    """Emit actionable diagnostics when projected polygon/grid bounds conflict with geographic wrapping.

    Directly resolves upstream ``regionmask#595`` and PR ``#682``.
    """
    if not wrap_lon or not region_bboxes:
        return

    g_lon_min = float(np.min(grid_lon))
    g_lon_max = float(np.max(grid_lon))
    g_lat_min = float(np.min(grid_lat))
    g_lat_max = float(np.max(grid_lat))

    if isinstance(region_bboxes, tuple):
        r_lon_min, r_lat_min, r_lon_max, r_lat_max = region_bboxes
    else:
        r_lon_min = min(b[0] for b in region_bboxes)
        r_lat_min = min(b[1] for b in region_bboxes)
        r_lon_max = max(b[2] for b in region_bboxes)
        r_lat_max = max(b[3] for b in region_bboxes)

    grid_is_geographic = (
        g_lon_min >= -360.001
        and g_lon_max <= 360.001
        and g_lat_min >= -90.001
        and g_lat_max <= 90.001
    )
    regions_are_projected = (
        r_lon_min < -360.001
        or r_lon_max > 360.001
        or r_lat_min < -90.001
        or r_lat_max > 90.001
    )

    if grid_is_geographic and regions_are_projected:
        raise ValueError(
            f"Cannot apply wrap_lon=True: region polygon bounds "
            f"(lon=[{r_lon_min:.2f}, {r_lon_max:.2f}], lat=[{r_lat_min:.2f}, {r_lat_max:.2f}], "
            f"crs={regions_crs!r}) appear to be in a projected coordinate system outside geographic "
            f"degrees [-180, 360] x [-90, 90], while the grid is in degrees "
            f"(lon=[{g_lon_min:.2f}, {g_lon_max:.2f}], lat=[{g_lat_min:.2f}, {g_lat_max:.2f}]). "
            f"Reproject regions to EPSG:4326 first or pass wrap_lon=False if both share the same CRS."
        )

    if not grid_is_geographic and not regions_are_projected:
        raise ValueError(
            f"Cannot apply wrap_lon=True: grid coordinates "
            f"(lon=[{g_lon_min:.2f}, {g_lon_max:.2f}], lat=[{g_lat_min:.2f}, {g_lat_max:.2f}]) "
            f"exceed geographic degree bounds [-360, 360] x [-90, 90] while region polygons are in "
            f"geographic degrees (crs={regions_crs!r}). Reproject the grid or pass wrap_lon=False."
        )


def dask_mask_rectilinear(
    prepared: Any,
    lon_da: Any,
    lat_da: Any,
    *,
    mode: str,
    map_numbers: bool = True,
    fill_value: int = -1,
    dtype: str = "int16",
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    region_coords: dict[str, Any] | None = None,
    spatial_chunks: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> Any:
    """Lazily compute a 2D or 3D mask across Dask spatial chunks via ``dask.array.blockwise``."""
    import dask.array as da
    import xarray as xr

    if spatial_chunks is not None:
        lat_c, lon_c = spatial_chunks
    else:
        lat_chunks = getattr(getattr(lat_da, "data", None), "chunks", None) or (lat_da.size,)
        lon_chunks = getattr(getattr(lon_da, "data", None), "chunks", None) or (lon_da.size,)
        lat_c = lat_chunks[0]
        lon_c = lon_chunks[0]

    lat_vals = np.ascontiguousarray(lat_da.values, dtype=np.float64)
    lon_vals = np.ascontiguousarray(lon_da.values, dtype=np.float64)

    lat_dask = da.from_array(lat_vals, chunks=(lat_c,))
    lon_dask = da.from_array(lon_vals, chunks=(lon_c,))

    lat_dim = str(lat_da.dims[0])
    lon_dim = str(lon_da.dims[0])

    if mode == "2d":
        np_dtype = {"int16": np.int16, "int32": np.int32, "float64": np.float64}[dtype]

        def _chunk_2d(lat_blk: np.ndarray, lon_blk: np.ndarray) -> np.ndarray:
            if dtype == "int16":
                return prepared.mask_rectilinear_i16(
                    lon_blk,
                    lat_blk,
                    map_numbers=map_numbers,
                    fill_value=fill_value,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )
            if dtype == "int32":
                return prepared.mask_rectilinear_i32(
                    lon_blk,
                    lat_blk,
                    map_numbers=map_numbers,
                    fill_value=fill_value,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )
            return prepared.mask_rectilinear_f64(
                lon_blk,
                lat_blk,
                map_numbers=map_numbers,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
            )

        out_da = da.blockwise(
            _chunk_2d,
            "ij",
            lat_dask,
            "i",
            lon_dask,
            "j",
            dtype=np_dtype,
            meta=np.empty((0, 0), dtype=np_dtype),
        )
        return xr.DataArray(
            out_da,
            dims=(lat_dim, lon_dim),
            coords={lat_dim: lat_da, lon_dim: lon_da},
            name="mask",
        )

    n_reg = len(prepared)
    out_dtype = np.bool_ if mode == "3d_bool" else np.float32

    def _chunk_3d(lat_blk: np.ndarray, lon_blk: np.ndarray) -> np.ndarray:
        if mode == "3d_bool":
            return prepared.mask_rectilinear_3d_bool(
                lon_blk,
                lat_blk,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
            )
        return prepared.mask_rectilinear_3d_frac(
            lon_blk,
            lat_blk,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            use_overlap_resolution=use_overlap_resolution,
            parallel=parallel,
        )

    out_da = da.blockwise(
        _chunk_3d,
        "kij",
        lat_dask,
        "i",
        lon_dask,
        "j",
        new_axes={"k": n_reg},
        dtype=out_dtype,
        meta=np.empty((0, 0, 0), dtype=out_dtype),
    )
    coords: dict[str, Any] = {lat_dim: lat_da, lon_dim: lon_da}
    if region_coords:
        coords.update(region_coords)
    return xr.DataArray(
        out_da,
        dims=("region", lat_dim, lon_dim),
        coords=coords,
        name="mask",
    )


def _finalize_mean_chunk(arr: np.ndarray) -> np.ndarray:
    """Convert stacked ``(..., 2, n_regions)`` ``(weighted_sum, weight_sum)`` into NaN-safe mean."""
    w_val = arr[..., 0, :]
    w_sum = arr[..., 1, :]
    out = np.full(w_val.shape, np.nan, dtype=np.float64)
    np.divide(w_val, w_sum, out=out, where=(w_sum > 0.0))
    return out


def dask_reduce(
    prepared: Any,
    da_ordered: Any,
    grid: GridCoords,
    *,
    kind: str,
    weights: Any = None,
    cos_lat: bool = False,
    fractional: bool = False,
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    region_coords: dict[str, Any] | None = None,
    rs_plan: Any | None = None,
) -> Any:
    """Two-stage lazy streaming regional reduction over Dask-backed xarray DataArrays.

    Supports leading chunks (``time``, ``member``, ``level``, etc.) and spatial chunks
    (``lat``, ``lon`` / ``y``, ``x`` / ``cell``) without calling ``.compute()``.
    """
    import dask.array as da
    import xarray as xr

    dask_arr = da_ordered.data
    n_reg = len(prepared)
    sdim = 1 if grid.kind == "unstructured" else 2
    n_lead = da_ordered.ndim - sdim
    lead_dims = tuple(da_ordered.dims[:n_lead])
    lead_axes = tuple(range(n_lead))
    spatial_chunks = dask_arr.chunks[n_lead:]
    single_spatial_chunk = all(len(c) == 1 for c in spatial_chunks)

    def _compile_plan(
        lon_blk: NDArray[np.float64],
        lat_blk: NDArray[np.float64],
        w_blk: NDArray[Any] | None,
    ) -> Any:
        if grid.kind == "rectilinear":
            return prepared.compile_rectilinear_plan(
                lon_blk,
                lat_blk,
                weights=w_blk,
                fractional=fractional,
                cos_lat=cos_lat,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
            )
        if grid.kind == "curvilinear":
            return prepared.compile_curvilinear_plan(
                lon_blk,
                lat_blk,
                weights=w_blk,
                cos_lat=cos_lat,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
            )
        return prepared.compile_unstructured_plan(
            lon_blk,
            lat_blk,
            weights=w_blk,
            cos_lat=cos_lat,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            use_overlap_resolution=use_overlap_resolution,
            parallel=parallel,
        )

    if single_spatial_chunk:
        if rs_plan is None:
            w_np: NDArray[Any] | None = None
            if weights is not None:
                w_raw = getattr(weights, "data", weights)
                if hasattr(w_raw, "compute"):
                    w_raw = w_raw.compute()
                w_np = np.asarray(w_raw)
            rs_plan = _compile_plan(grid.lon, grid.lat, w_np)

        reg_ax = n_lead

        def _single_chunk_worker(blk: np.ndarray) -> np.ndarray:
            arr = np.asarray(blk)
            if arr.dtype not in (np.float32, np.float64):
                arr = arr.astype(np.float64, copy=False)
            return rs_plan.reduce(arr, kind=kind, parallel=parallel)

        out_da = da.blockwise(
            _single_chunk_worker,
            (*lead_axes, reg_ax),
            dask_arr,
            tuple(range(da_ordered.ndim)),
            new_axes={reg_ax: n_reg},
            concatenate=True,
            dtype=np.float64,
            meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
        )
    elif grid.kind == "rectilinear" and fractional:
        # Exact full-grid cell-edge fractional overlap sliced lazily per (lat, lon) chunk
        # so non-uniform grids and size-1 chunks remain bit-identical to eager reduction.
        if rs_plan is None:
            w_np_frac: NDArray[Any] | None = None
            if weights is not None:
                w_raw = getattr(weights, "data", weights)
                if hasattr(w_raw, "compute"):
                    w_raw = w_raw.compute()
                w_np_frac = np.asarray(w_raw)
            rs_plan = _compile_plan(grid.lon, grid.lat, w_np_frac)

        lat_ax, lon_ax = n_lead, n_lead + 1
        lat_idx_dask = da.from_array(np.arange(grid.lat.size, dtype=np.int64), chunks=(spatial_chunks[0],))
        lon_idx_dask = da.from_array(np.arange(grid.lon.size, dtype=np.int64), chunks=(spatial_chunks[1],))
        slice_cache: dict[tuple[int, int, int, int], Any] = {}
        slice_lock = threading.Lock()

        def _frac_chunk_worker(
            data_blk: np.ndarray,
            lat_idx_blk: np.ndarray,
            lon_idx_blk: np.ndarray,
        ) -> np.ndarray:
            r0 = int(lat_idx_blk[0])
            r1 = r0 + int(lat_idx_blk.size)
            c0 = int(lon_idx_blk[0])
            c1 = c0 + int(lon_idx_blk.size)
            skey = (r0, r1, c0, c1)
            with slice_lock:
                plan = slice_cache.get(skey)
            if plan is None:
                plan = rs_plan.slice_rectilinear(r0, r1, c0, c1)
                with slice_lock:
                    if len(slice_cache) < 256:
                        slice_cache[skey] = plan
            arr = np.asarray(data_blk)
            if arr.dtype not in (np.float32, np.float64):
                arr = arr.astype(np.float64, copy=False)
            lead_blk_shape = arr.shape[:n_lead]
            if kind == "mean":
                res = plan.partial_mean(arr, parallel=parallel)
                return res.reshape(*lead_blk_shape, 1, 1, 2, n_reg)
            res = plan.reduce(arr, kind=kind, parallel=parallel)
            return res.reshape(*lead_blk_shape, 1, 1, n_reg)

        spatial_sum_axes_frac = (lat_ax, lon_ax)
        if kind == "mean":
            stat_ax = n_lead + 2
            reg_ax = stat_ax + 1
            out_ind_frac = (*lead_axes, lat_ax, lon_ax, stat_ax, reg_ax)
            new_axes_frac = {stat_ax: 2, reg_ax: n_reg}
        else:
            reg_ax = n_lead + 2
            out_ind_frac = (*lead_axes, lat_ax, lon_ax, reg_ax)
            new_axes_frac = {reg_ax: n_reg}

        partial = da.blockwise(
            _frac_chunk_worker,
            out_ind_frac,
            dask_arr,
            tuple(range(da_ordered.ndim)),
            lat_idx_dask,
            (lat_ax,),
            lon_idx_dask,
            (lon_ax,),
            adjust_chunks={lat_ax: 1, lon_ax: 1},
            new_axes=new_axes_frac,
            dtype=np.float64,
            meta=np.empty((0,) * len(out_ind_frac), dtype=np.float64),
        )
        combined = partial.sum(axis=spatial_sum_axes_frac)
        if kind == "mean":
            out_da = da.map_blocks(
                _finalize_mean_chunk,
                combined,
                drop_axis=n_lead,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
        else:
            out_da = combined
    else:
        # Multi-spatial-chunk streaming: emit per-chunk partial stats, sum lazily, then finalize.
        chunk_cache: dict[tuple[Any, ...], Any] = {}
        cache_lock = threading.Lock()

        def _get_chunk_plan(
            lon_blk: np.ndarray,
            lat_blk: np.ndarray,
            w_blk: np.ndarray | None,
        ) -> Any:
            w_digest = (
                hashlib.blake2b(
                    np.ascontiguousarray(w_blk, dtype=np.float64).tobytes(),
                    digest_size=16,
                ).digest()
                if w_blk is not None
                else None
            )
            key = (lon_blk.tobytes(), lat_blk.tobytes(), w_digest)
            with cache_lock:
                plan = chunk_cache.get(key)
            if plan is not None:
                return plan
            lon_c = np.ascontiguousarray(lon_blk, dtype=np.float64)
            lat_c = np.ascontiguousarray(lat_blk, dtype=np.float64)
            plan = _compile_plan(lon_c, lat_c, w_blk)
            with cache_lock:
                if len(chunk_cache) < 256:
                    chunk_cache[key] = plan
            return plan

        def _make_worker(has_weights: bool) -> Any:
            def _multi_chunk_worker(
                data_blk: np.ndarray,
                lat_blk: np.ndarray,
                lon_blk: np.ndarray,
                *extra: np.ndarray,
            ) -> np.ndarray:
                w_blk = extra[0] if has_weights else None
                plan = _get_chunk_plan(lon_blk, lat_blk, w_blk)
                arr = np.asarray(data_blk)
                if arr.dtype not in (np.float32, np.float64):
                    arr = arr.astype(np.float64, copy=False)
                lead_blk_shape = arr.shape[:n_lead]
                if kind == "mean":
                    res = plan.partial_mean(arr, parallel=parallel)
                    return res.reshape(*lead_blk_shape, *(1,) * sdim, 2, n_reg)
                res = plan.reduce(arr, kind=kind, parallel=parallel)
                return res.reshape(*lead_blk_shape, *(1,) * sdim, n_reg)

            return _multi_chunk_worker

        if grid.kind == "rectilinear":
            lat_ax, lon_ax = n_lead, n_lead + 1
            lat_dask = da.from_array(grid.lat, chunks=(spatial_chunks[0],))
            lon_dask = da.from_array(grid.lon, chunks=(spatial_chunks[1],))
            args: list[Any] = [
                dask_arr,
                tuple(range(da_ordered.ndim)),
                lat_dask,
                (lat_ax,),
                lon_dask,
                (lon_ax,),
            ]
            adjust = {lat_ax: 1, lon_ax: 1}
            spatial_sum_axes: tuple[int, ...] = (lat_ax, lon_ax)
        elif grid.kind == "curvilinear":
            y_ax, x_ax = n_lead, n_lead + 1
            lat_dask = da.from_array(grid.lat, chunks=spatial_chunks)
            lon_dask = da.from_array(grid.lon, chunks=spatial_chunks)
            args = [
                dask_arr,
                tuple(range(da_ordered.ndim)),
                lat_dask,
                (y_ax, x_ax),
                lon_dask,
                (y_ax, x_ax),
            ]
            adjust = {y_ax: 1, x_ax: 1}
            spatial_sum_axes = (y_ax, x_ax)
        else:
            cell_ax = n_lead
            lat_dask = da.from_array(grid.lat, chunks=(spatial_chunks[0],))
            lon_dask = da.from_array(grid.lon, chunks=(spatial_chunks[0],))
            args = [
                dask_arr,
                tuple(range(da_ordered.ndim)),
                lat_dask,
                (cell_ax,),
                lon_dask,
                (cell_ax,),
            ]
            adjust = {cell_ax: 1}
            spatial_sum_axes = (cell_ax,)

        has_weights = weights is not None
        if has_weights:
            w_raw = getattr(weights, "data", weights)
            if is_dask_collection(w_raw):
                if w_raw.ndim == 1:
                    w_dask = w_raw.rechunk((spatial_chunks[0],))
                    w_ind: tuple[int, ...] = (n_lead,)
                else:
                    w_dask = w_raw.rechunk(spatial_chunks)
                    w_ind = (n_lead, n_lead + 1)
            else:
                w_arr = np.asarray(w_raw)
                if w_arr.ndim == 1:
                    w_dask = da.from_array(w_arr, chunks=(spatial_chunks[0],))
                    w_ind = (n_lead,)
                else:
                    w_dask = da.from_array(w_arr, chunks=spatial_chunks)
                    w_ind = (n_lead, n_lead + 1)
            args.extend([w_dask, w_ind])

        if kind == "mean":
            stat_ax = n_lead + sdim
            reg_ax = stat_ax + 1
            out_ind = (*lead_axes, *spatial_sum_axes, stat_ax, reg_ax)
            new_axes = {stat_ax: 2, reg_ax: n_reg}
        else:
            reg_ax = n_lead + sdim
            out_ind = (*lead_axes, *spatial_sum_axes, reg_ax)
            new_axes = {reg_ax: n_reg}

        partial = da.blockwise(
            _make_worker(has_weights),
            out_ind,
            *args,
            adjust_chunks=adjust,
            new_axes=new_axes,
            dtype=np.float64,
            meta=np.empty((0,) * len(out_ind), dtype=np.float64),
        )
        combined = partial.sum(axis=spatial_sum_axes)
        if kind == "mean":
            out_da = da.map_blocks(
                _finalize_mean_chunk,
                combined,
                drop_axis=n_lead,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
        else:
            out_da = combined

    lead_coords = {
        cname: cval
        for cname, cval in da_ordered.coords.items()
        if all(d in lead_dims for d in cval.dims)
    }
    if region_coords:
        lead_coords.update(region_coords)
    return xr.DataArray(
        out_da,
        dims=(*lead_dims, "region"),
        coords=lead_coords,
        name=getattr(da_ordered, "name", None),
        attrs=dict(getattr(da_ordered, "attrs", {})),
    )
