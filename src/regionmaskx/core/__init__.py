"""Core `Regions` and `_OneRegion` classes and functional masking/reduction helpers."""

from __future__ import annotations

import json
import math
import mmap as _mmap
import os
import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from .. import _regionmaskx_rs as _rs
from ..coords import (
    _LAT_CANDIDATES,
    GridCoords,
    _as_f64_contiguous,
    _coerce_weights_np,
    _find_cf_coord,
    _maybe_convert_radians,
    _unwrap_array_data,
    _validate_min_valid_frac,
    dask_mask_curvilinear,
    dask_mask_healpix,
    dask_mask_rectilinear,
    dask_mask_unstructured,
    dask_reduce,
    dask_reduce_multi,
    detect_cf_1d_bounds,
    detect_coord_pair,
    detect_healpix_grid,
    extract_grid_coords,
    is_dask_collection,
    is_xarray_object,
    normalize_1d_bounds,
    validate_bounds_and_crs,
)
from .._optional import import_optional_dependency, try_import_optional
from ..options import get_options


def _try_import_xarray() -> Any | None:
    return try_import_optional("xarray")


def _require_xarray() -> Any:
    return import_optional_dependency("xarray", feature="xarray inputs")


def _abbrevs_from_names(names: Sequence[str], numbers: Sequence[int]) -> list[str]:
    """Generate clean, case-insensitively unique abbreviations from region names."""
    abbrevs: list[str] = []
    seen_lower: set[str] = set()

    for name, num in zip(names, numbers):
        cleaned = str(name).strip()
        tokens = [t for t in re.split(r"[\s_\-/,.]+", cleaned) if t]
        if not tokens:
            base = f"r{num}"
        elif len(tokens) == 1:
            base = tokens[0][:3]
        elif len(tokens) == 2:
            base = tokens[0][:1] + tokens[1][:2]
        else:
            base = "".join(t[0] for t in tokens)

        cand = base
        suffix = 2
        while cand.lower() in seen_lower:
            cand = f"{base}{suffix}"
            suffix += 1
        seen_lower.add(cand.lower())
        abbrevs.append(cand)

    return abbrevs


def _resolve_default_numbers(geodataframe: Any, n_rows: int) -> list[int]:
    """Resolve default region numbers from ``geodataframe.index`` with integer validation."""
    if not hasattr(geodataframe, "index"):
        return list(range(n_rows))

    num_list: list[int] = []
    for label in geodataframe.index:
        if isinstance(label, (int, np.integer)) and not isinstance(label, (bool, np.bool_)):
            num_list.append(int(label))
        else:
            raise ValueError(
                f"Default numbers from index require integer index labels; got {label!r} "
                f"({type(label).__name__}). Pass explicit 'numbers' or set an integer index."
            )
    return num_list


def _build_key_indices(
    numbers: list[int],
    names: list[str],
    abbrevs: list[str],
    iso_a3s: list[str | None],
) -> tuple[dict[int | str, int], dict[str, list[int]]]:
    key_index: dict[int | str, int] = {}
    candidates: dict[str, list[int]] = {}

    for idx, num in enumerate(numbers):
        key_index[int(num)] = idx

    def _register_str(raw: str | None, idx: int) -> None:
        if not raw:
            return
        candidates.setdefault(raw, []).append(idx)
        low = raw.lower()
        if low != raw:
            candidates.setdefault(low, []).append(idx)

    for idx in range(len(numbers)):
        _register_str(abbrevs[idx], idx)
        _register_str(names[idx], idx)
        _register_str(iso_a3s[idx], idx)

    ambiguous: dict[str, list[int]] = {}
    for k, idxs in candidates.items():
        uniq = list(dict.fromkeys(idxs))
        if len(uniq) == 1:
            key_index[k] = uniq[0]
        else:
            ambiguous[k] = uniq

    return key_index, ambiguous


def _format_disambiguation_error(
    key: str,
    indices: list[int],
    numbers: list[int],
    abbrevs: list[str],
    names: list[str],
    iso_a3s: list[str | None],
) -> str:
    lines = [
        f"Ambiguous region key {key!r} matches {len(indices)} regions; "
        "select by unique number, abbrev, or iso_a3:",
        "  idx | number | abbrev | iso_a3 | name",
        "  ----+--------+--------+--------+-----",
    ]
    for idx in indices[:20]:
        iso = iso_a3s[idx] or "-"
        lines.append(f"  {idx:>3} | {numbers[idx]:>6} | {abbrevs[idx]:<6} | {iso:<6} | {names[idx]}")
    if len(indices) > 20:
        lines.append(f"  ... ({len(indices) - 20} more matches)")
    return "\n".join(lines)


def _format_unknown_number_error(
    number: int,
    region_name: str,
    numbers: Sequence[int],
    *,
    max_samples: int = 8,
) -> str:
    if not numbers:
        return (
            f"Region number {number!r} not found in {region_name!r} (catalog is empty). "
            "Inspect .numbers, .abbrevs, or .names to see available keys."
        )
    sample = ", ".join(str(n) for n in numbers[:max_samples])
    if len(numbers) > max_samples:
        sample = f"{sample}, ... ({len(numbers)} total)"
    return (
        f"Region number {number!r} not found in {region_name!r}. "
        f"Available numbers: {sample}. "
        "Inspect .numbers, .abbrevs, or .names to see available keys."
    )


def _format_unknown_key_error(
    key: str,
    region_name: str,
    abbrevs: Sequence[str],
    names: Sequence[str],
    iso_a3s: Sequence[str | None],
    *,
    max_suggestions: int = 5,
    max_samples: int = 8,
) -> str:
    canonical_by_lower: dict[str, str] = {}
    for seq in (abbrevs, names, iso_a3s):
        for item in seq:
            if not item:
                continue
            low = item.lower()
            if low not in canonical_by_lower:
                canonical_by_lower[low] = item

    if not canonical_by_lower:
        return (
            f"Region key {key!r} not found in {region_name!r} (catalog is empty). "
            "Inspect .abbrevs, .names, or .numbers to see available keys."
        )

    suggestions: list[str] = []
    if key:
        import difflib

        raw_matches = difflib.get_close_matches(
            key.lower(),
            list(canonical_by_lower),
            n=max_suggestions,
            cutoff=0.6,
        )
        suggestions = [canonical_by_lower[m] for m in raw_matches]

    parts = [f"Region key {key!r} not found in {region_name!r}."]
    if suggestions:
        parts.append(f"Did you mean: {', '.join(repr(s) for s in suggestions)}?")
    else:
        source_vals = [a for a in abbrevs if a] or [n for n in names if n]
        if source_vals:
            sample = ", ".join(repr(v) for v in source_vals[:max_samples])
            if len(source_vals) > max_samples:
                sample = f"{sample}, ... ({len(source_vals)} total)"
            parts.append(f"Sample keys: {sample}.")
    parts.append("Inspect .abbrevs, .names, or .numbers to see available keys.")
    return " ".join(parts)


def set_region_indexes(obj: Any) -> Any:
    """Attach xarray coordinate indexes on ``abbrevs`` and ``names`` when present and unique."""
    if not is_xarray_object(obj) or not hasattr(obj, "set_xindex"):
        return obj
    coords = getattr(obj, "coords", {})
    out = obj
    for cname in ("abbrevs", "names"):
        if cname in coords and cname not in getattr(out, "xindexes", {}):
            vals = np.asarray(coords[cname].values)
            if vals.size == np.unique(vals).size:
                try:
                    out = out.set_xindex(cname)
                except Exception:
                    pass
    return out


_VALID_MASK_METHODS = ("rasterize", "shapely", "pygeos", "rust")


def _validate_mask_method(method: str | None) -> None:
    if method is None:
        return
    if not isinstance(method, str) or method not in _VALID_MASK_METHODS:
        raise ValueError(
            f"Unsupported mask method {method!r}; expected None or one of {_VALID_MASK_METHODS}."
        )


def _wrap_lon_domain(wrap_lon: bool | int | None) -> int | None:
    if isinstance(wrap_lon, (int, np.integer)) and not isinstance(wrap_lon, (bool, np.bool_)):
        val = int(wrap_lon)
        if val in (180, 360):
            return val
    return None


def _wrap_lon_array(lon: NDArray[np.float64], target: int) -> NDArray[np.float64]:
    with np.errstate(invalid="ignore"):
        if target == 180:
            out = ((lon + 180.0) % 360.0) - 180.0
            out = np.where(out == 180.0, -180.0, out)
        else:
            out = np.mod(lon, 360.0)
            out = np.where(out == 360.0, 0.0, out)
    return np.ascontiguousarray(out, dtype=np.float64)


def _is_strictly_monotonic_1d(arr: NDArray[np.float64]) -> bool:
    fin = arr[np.isfinite(arr)] if not bool(np.all(np.isfinite(arr))) else arr
    if fin.size < 2:
        return True
    diffs = np.diff(fin)
    return bool(np.all(diffs > 0.0) or np.all(diffs < 0.0))


def _rectilinear_eval_lon(grid: GridCoords) -> NDArray[np.float64]:
    """Return monotonic evaluation longitudes when seam wrapping broke 1D monotonicity."""
    return grid.lon_eval if (grid.kind == "rectilinear" and grid.lon_eval is not None) else grid.lon


def _sort_rectilinear_lon(
    lon: NDArray[np.float64],
    lon_b: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.intp] | None]:
    """Sort non-monotonic 1D rectilinear longitudes ascending and return inverse-order indices."""
    if lon.size < 2 or _is_strictly_monotonic_1d(lon):
        return lon, lon_b, None
    order = np.argsort(lon, kind="mergesort")
    lo_sorted = np.ascontiguousarray(lon[order], dtype=np.float64)
    lb_sorted = lon_b
    if lon_b is not None:
        if lon_b.ndim == 2 and lon_b.shape == (order.size, 2):
            lb_sorted = np.ascontiguousarray(lon_b[order], dtype=np.float64)
        elif lon_b.ndim == 1 and lon_b.size == order.size * 2:
            lb_sorted = np.ascontiguousarray(lon_b.reshape(order.size, 2)[order], dtype=np.float64)
        elif lon_b.ndim == 1 and lon_b.size == order.size + 1:
            pairs = np.column_stack((lon_b[:-1], lon_b[1:]))
            lb_sorted = np.ascontiguousarray(pairs[order], dtype=np.float64)
    return lo_sorted, lb_sorted, order


def _apply_wrap_lon_to_grid(
    grid: GridCoords,
    wrap_target: int | None,
    lon_b: NDArray[np.float64] | None,
) -> tuple[GridCoords, NDArray[np.float64] | None]:
    if wrap_target is None or grid.lon.size == 0:
        return grid, lon_b
    orig_lon = grid.lon
    wrapped_lon = _wrap_lon_array(orig_lon, wrap_target)
    lon_eval: NDArray[np.float64] | None = None
    if grid.kind == "rectilinear":
        n = orig_lon.size
        wrapped_monotonic = _is_strictly_monotonic_1d(wrapped_lon)
        if not wrapped_monotonic and _is_strictly_monotonic_1d(orig_lon):
            # Preserve pre-wrap monotonic coordinates for Rust edge inference/Dask/reducers
            # while keeping wrapped domain coordinates on grid.lon.
            lon_eval = orig_lon
        elif lon_b is not None:
            with np.errstate(invalid="ignore"):
                delta = wrapped_lon - orig_lon
            pairs: NDArray[np.float64] | None
            if lon_b.ndim == 1 and lon_b.size == n + 1:
                pairs = np.column_stack((lon_b[:-1], lon_b[1:]))
            elif lon_b.ndim == 1 and lon_b.size == n * 2:
                pairs = lon_b.reshape(n, 2)
            elif lon_b.ndim == 2 and lon_b.shape == (n, 2):
                pairs = lon_b
            else:
                pairs = None
            if pairs is not None:
                lon_b = np.ascontiguousarray(pairs + delta[:, None], dtype=np.float64)
    elif grid.kind == "curvilinear" and lon_b is not None:
        lon_b = _wrap_lon_array(lon_b, wrap_target)

    new_grid = GridCoords(
        kind=grid.kind,
        lon=wrapped_lon,
        lat=grid.lat,
        dims=grid.dims,
        coords=grid.coords,
        is_xarray=grid.is_xarray,
        is_dask=grid.is_dask,
        lon_source=grid.lon_source,
        lat_source=grid.lat_source,
        spatial_shape=grid.spatial_shape,
        healpix_nside=grid.healpix_nside,
        healpix_nest=grid.healpix_nest,
        healpix_cell_ids=grid.healpix_cell_ids,
        lon_eval=lon_eval,
    )
    return new_grid, lon_b


def _validate_min_frac(min_frac: float | None) -> float | None:
    if min_frac is None:
        return None
    if isinstance(min_frac, bool) or not isinstance(min_frac, (int, float, np.floating)):
        raise TypeError(f"min_frac must be a float in [0.0, 1.0] or None; got {type(min_frac).__name__}")
    mf = float(min_frac)
    if not np.isfinite(mf) or mf < 0.0 or mf > 1.0:
        raise ValueError(f"min_frac must be finite and within [0.0, 1.0]; got {min_frac!r}")
    return mf


def _normalize_mask_dtype(
    dtype: Any,
    numbers: list[int],
    fill_value: int,
) -> tuple[str, int]:
    if dtype is None:
        dtype = get_options()["mask_dtype"]
    if dtype == "str" or dtype is str or dtype is np.str_:
        return "str", -1
    if dtype is np.int16 or dtype == "int16" or dtype == "i2":
        req = "int16"
    elif dtype is np.int32 or dtype == "int32" or dtype == "i4" or dtype is int:
        req = "int32"
    elif dtype is np.float64 or dtype == "float64" or dtype == "f8" or dtype is float:
        return "float64", fill_value
    elif dtype == "auto":
        req = "int16"
    else:
        raise ValueError(
            f"Unsupported mask dtype {dtype!r}; expected 'int16', 'int32', 'float64', 'str', or 'auto'"
        )

    fv = int(fill_value)
    if req == "int16":
        if len(numbers) > 32767 or any(n < -32768 or n > 32767 for n in numbers):
            req = "int32"
        elif fv < -32768 or fv > 32767:
            req = "int32"
        elif fv in numbers:
            # Find a clean unused int16 sentinel, else promote to int32
            if -32768 not in numbers:
                fv = -32768
            else:
                req = "int32"
    if req == "int32" and fv in numbers:
        if -999999 not in numbers:
            fv = -999999
    return req, fv


def _resolve_2d_coords_for_xarray(
    obj: Any,
    grid: GridCoords,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    return dict(grid.coords), grid.dims


def _build_2d_mask_attrs(
    *,
    numbers: list[int],
    abbrevs: list[str],
    names: list[str],
    flag: str | None,
    is_str: bool,
    is_integer: bool,
    fill_value: int | None = None,
) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    if flag == "abbrevs":
        attrs["standard_name"] = "region"
        if not is_str:
            attrs["flag_values"] = np.asarray(numbers)
            attrs["flag_meanings"] = " ".join(a.replace(" ", "_") for a in abbrevs)
    elif flag == "names":
        attrs["standard_name"] = "region"
        if not is_str:
            attrs["flag_values"] = np.asarray(numbers)
            attrs["flag_meanings"] = " ".join(n.replace(" ", "_") for n in names)
    elif flag is not None:
        raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")

    if fill_value is not None and is_integer:
        attrs["_FillValue"] = int(fill_value)
    return attrs


def _wrap_2d_mask_xarray(
    xr: Any,
    arr: NDArray[Any],
    grid: GridCoords,
    *,
    numbers: list[int],
    abbrevs: list[str],
    names: list[str],
    flag: str | None,
    name: str = "mask",
    fill_value: int | None = None,
) -> Any:
    is_str = arr.dtype.kind in ("U", "S", "T")
    attrs = _build_2d_mask_attrs(
        numbers=numbers,
        abbrevs=abbrevs,
        names=names,
        flag=flag,
        is_str=is_str,
        is_integer=bool(np.issubdtype(arr.dtype, np.integer)),
        fill_value=fill_value,
    )

    coords, dims = _resolve_2d_coords_for_xarray(None, grid)
    return xr.DataArray(arr, dims=dims, coords=coords, name=name, attrs=attrs)


def _wrap_3d_mask_xarray(
    xr: Any,
    arr: NDArray[Any],
    grid: GridCoords,
    *,
    numbers: list[int],
    abbrevs: list[str],
    names: list[str],
    name: str = "mask",
    index_coords: bool = False,
) -> Any:
    coords = dict(grid.coords)
    coords["region"] = ("region", np.asarray(numbers, dtype=np.int64))
    coords["abbrevs"] = ("region", np.asarray(abbrevs))
    coords["names"] = ("region", np.asarray(names))
    dims = ("region", *grid.dims)
    da = xr.DataArray(arr, dims=dims, coords=coords, name=name)
    return set_region_indexes(da) if index_coords else da


def _order_xarray_for_grid(da: Any, grid: GridCoords) -> tuple[Any, tuple[str, ...]]:
    if grid.kind in ("rectilinear", "curvilinear"):
        y_dim, x_dim = grid.dims
        if y_dim not in da.dims or x_dim not in da.dims:
            raise ValueError(f"DataArray dims {da.dims} do not contain expected spatial dims {grid.dims}")
        lead_dims = tuple(d for d in da.dims if d not in (y_dim, x_dim))
        if tuple(da.dims[-2:]) != (y_dim, x_dim):
            return da.transpose(*lead_dims, y_dim, x_dim), lead_dims
        return da, lead_dims

    if grid.kind == "nd":
        spatial_dims = grid.dims
        if not all(d in da.dims for d in spatial_dims):
            raise ValueError(
                f"DataArray dims {da.dims} do not contain expected N-D spatial dims {spatial_dims}"
            )
        lead_dims = tuple(d for d in da.dims if d not in spatial_dims)
        if tuple(da.dims[-len(spatial_dims) :]) != spatial_dims:
            return da.transpose(*lead_dims, *spatial_dims), lead_dims
        return da, lead_dims

    cell_dim = grid.dims[0]
    if cell_dim not in da.dims:
        raise ValueError(
            f"DataArray dims {da.dims} do not contain expected unstructured/HEALPix dim {cell_dim!r}"
        )
    lead_dims = tuple(d for d in da.dims if d != cell_dim)
    if da.dims[-1] != cell_dim:
        return da.transpose(*lead_dims, cell_dim), lead_dims
    return da, lead_dims


def _normalize_weights_for_grid(
    weights: Any,
    grid: GridCoords,
    fractional: bool,
    area_mode: str,
) -> tuple[Any, bool, bool, str]:
    if isinstance(weights, str):
        w_key = weights.lower()
        if w_key == "cos_lat":
            return None, True, fractional, area_mode
        if w_key == "area":
            if grid.kind in ("rectilinear", "curvilinear"):
                return None, True, True, "spherical"
            return None, True, fractional, area_mode
        raise ValueError(f"Unknown weights preset {weights!r}; expected 'cos_lat', 'area', array, or None")
    if weights is not None:
        if is_xarray_object(weights) and grid.kind in ("rectilinear", "curvilinear") and weights.ndim == 2:
            if tuple(weights.dims) == (grid.dims[1], grid.dims[0]):
                weights = weights.transpose(*grid.dims)
            elif tuple(weights.dims) != grid.dims:
                raise ValueError(f"weights dims {weights.dims} incompatible with grid dims {grid.dims}")
        elif is_xarray_object(weights) and grid.kind == "nd" and tuple(weights.dims) != grid.dims:
            if set(weights.dims) == set(grid.dims):
                weights = weights.transpose(*grid.dims)
            else:
                raise ValueError(f"weights dims {weights.dims} incompatible with N-D grid dims {grid.dims}")
        return weights, False, fractional, area_mode
    return None, False, fractional, area_mode


def _is_multi_spatial_chunk(da_ordered: Any, grid: GridCoords) -> bool:
    if grid.kind in ("unstructured", "healpix"):
        sdim = 1
    elif grid.kind == "nd" and grid.spatial_shape is not None:
        sdim = len(grid.spatial_shape)
    else:
        sdim = 2
    chunks = getattr(getattr(da_ordered, "data", None), "chunks", None)
    if chunks is None:
        return False
    return any(len(c) > 1 for c in chunks[-sdim:])


def _coerce_reduction_array(
    raw: Any,
    grid: GridCoords | None = None,
    n_cells: int | None = None,
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Convert numeric or MaskedArray input into float32/float64 and optionally flatten N-D grids."""
    if isinstance(raw, np.ma.MaskedArray):
        if np.ma.is_masked(raw) and np.any(np.ma.getmaskarray(raw)):
            is_f32 = raw.dtype == np.float32
            dtype_t: Any = np.float32 if is_f32 else np.float64
            filled: NDArray[Any] = np.ascontiguousarray(
                np.ma.filled(raw.astype(dtype_t, copy=False), np.nan), dtype=dtype_t
            )
        else:
            arr = np.asarray(np.ma.getdata(raw))
            is_f32 = arr.dtype == np.float32
            filled = np.asarray(arr, dtype=np.float32 if is_f32 else np.float64)
    else:
        arr = np.asarray(raw)
        is_f32 = arr.dtype == np.float32
        filled = np.asarray(arr, dtype=np.float32 if is_f32 else np.float64)
    if grid is not None and grid.kind == "nd" and grid.spatial_shape is not None:
        cells = grid.lon.size if n_cells is None else n_cells
        n_lead = filled.ndim - len(grid.spatial_shape)
        filled = filled.reshape((*filled.shape[:n_lead], cells))
    return np.asarray(filled, dtype=np.float32) if is_f32 else np.asarray(filled, dtype=np.float64)


def _coerce_categorical_array(raw: Any, nodata: int | None) -> tuple[NDArray[Any], int | None]:
    """Convert integer/bool/float/MaskedArray input for Rust categorical accumulation."""
    eff_nodata = None if nodata is None else int(nodata)
    if isinstance(raw, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(raw)
        data_arr = np.asarray(np.ma.getdata(raw))
        if np.ma.is_masked(raw) and np.any(mask):
            if eff_nodata is not None:
                if data_arr.dtype.kind == "f":
                    arr = np.where(mask, float(eff_nodata), data_arr)
                else:
                    arr = np.where(mask, eff_nodata, data_arr.astype(np.int64, copy=False))
                return np.ascontiguousarray(arr), eff_nodata
            if data_arr.dtype.kind == "f":
                return np.ascontiguousarray(np.where(mask, np.nan, data_arr), dtype=np.float64), None
            unmasked = data_arr[~mask]
            cand = -1
            while np.any(unmasked == cand):
                cand -= 1
            arr = np.ascontiguousarray(
                np.where(mask, cand, data_arr.astype(np.int64, copy=False)), dtype=np.int64
            )
            return arr, int(cand)
        return np.ascontiguousarray(data_arr), eff_nodata
    return np.ascontiguousarray(np.asarray(raw)), eff_nodata


def _nested_dicts_to_obj_array(nested: Any, lead_shape: tuple[int, ...], n_regions: int) -> NDArray[Any]:
    out = np.empty((*lead_shape, n_regions), dtype=object)
    if n_regions == 0 or any(s == 0 for s in lead_shape):
        return out
    if not lead_shape:
        for r in range(n_regions):
            out[r] = nested[r]
        return out

    def _flatten_iter(node: Any, depth: int) -> Iterator[Any]:
        if depth == 0:
            yield from node
        else:
            for sub in node:
                yield from _flatten_iter(sub, depth - 1)

    for idx, item in enumerate(_flatten_iter(nested, len(lead_shape))):
        out.flat[idx] = item
    return out


def _centers_from_1d_bounds(arr: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    if arr.ndim == 2 and arr.shape[1] == 2:
        return np.ascontiguousarray(0.5 * (arr[:, 0] + arr[:, 1]), dtype=np.float64)
    if arr.ndim == 1 and arr.size >= 2:
        return np.ascontiguousarray(0.5 * (arr[:-1] + arr[1:]), dtype=np.float64)
    raise ValueError(
        f"{name} shape {arr.shape} must be 1D (n+1,), 2D (n, 2), or 2D curvilinear (n_lat+1, n_lon+1)"
    )


def _edges_1d_n1_from_bounds(arr: NDArray[np.float64], expected_n: int, name: str) -> NDArray[np.float64]:
    if arr.ndim == 1 and arr.size == expected_n + 1:
        return arr
    if arr.ndim == 2 and arr.shape == (expected_n, 2):
        out = np.empty(expected_n + 1, dtype=np.float64)
        out[:-1] = arr[:, 0]
        out[-1] = arr[-1, 1]
        return out
    if arr.ndim == 1 and arr.size == expected_n * 2:
        pairs = arr.reshape(expected_n, 2)
        out = np.empty(expected_n + 1, dtype=np.float64)
        out[:-1] = pairs[:, 0]
        out[-1] = pairs[-1, 1]
        return out
    raise ValueError(
        f"Cannot convert {name} with shape {arr.shape} into ({expected_n + 1},) edges for reprojection"
    )


def _filter_1d_bounds(
    bounds: NDArray[np.float64] | None, fin_mask: NDArray[np.bool_]
) -> NDArray[np.float64] | None:
    if bounds is None or bool(np.all(fin_mask)):
        return bounds
    n = fin_mask.size
    if bounds.ndim == 2 and bounds.shape == (n, 2):
        return np.ascontiguousarray(bounds[fin_mask], dtype=np.float64)
    if bounds.ndim == 1 and bounds.size == n * 2:
        return np.ascontiguousarray(bounds.reshape(n, 2)[fin_mask], dtype=np.float64)
    if bounds.ndim == 1 and bounds.size == n + 1:
        pairs = np.column_stack((bounds[:-1], bounds[1:]))
        return np.ascontiguousarray(pairs[fin_mask], dtype=np.float64)
    return bounds


def _resolve_grid_bounds(
    grid: GridCoords,
    lon_or_obj: Any,
    lon_b: Any,
    lat_b: Any,
    use_cf: bool | None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Normalize explicit `(lon_b, lat_b)` or auto-detect CF 1D bounds from xarray coordinates."""
    if grid.kind == "rectilinear":
        lb_raw = lon_b
        pb_raw = lat_b
        if (lb_raw is None or pb_raw is None) and use_cf is not False:
            cf_lb, cf_pb = detect_cf_1d_bounds(lon_or_obj, grid.lon_source, grid.lat_source)
            if lb_raw is None:
                lb_raw = cf_lb
            if pb_raw is None:
                pb_raw = cf_pb
        lb_arr = None if lb_raw is None else normalize_1d_bounds(lb_raw, grid.lon.size, "lon_b")
        pb_arr = None if pb_raw is None else normalize_1d_bounds(pb_raw, grid.lat.size, "lat_b")
        return lb_arr, pb_arr
    lb_arr = (
        None
        if lon_b is None
        else np.ascontiguousarray(
            _as_f64_contiguous(_unwrap_array_data(lon_b), "lon_b", allow_nonfinite=True),
            dtype=np.float64,
        )
    )
    pb_arr = (
        None
        if lat_b is None
        else np.ascontiguousarray(
            _as_f64_contiguous(_unwrap_array_data(lat_b), "lat_b", allow_nonfinite=True),
            dtype=np.float64,
        )
    )
    return lb_arr, pb_arr


def _infer_rectilinear_edges_1d(arr: NDArray[np.float64], *, clamp_lat: bool = False) -> NDArray[np.float64]:
    """Infer ``n + 1`` cell edges from 1D cell centers."""
    n = int(arr.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.empty(n + 1, dtype=np.float64)
    if n == 1:
        out[0] = arr[0] - 0.5
        out[1] = arr[0] + 0.5
    else:
        out[1:-1] = 0.5 * (arr[:-1] + arr[1:])
        out[0] = arr[0] - 0.5 * (arr[1] - arr[0])
        out[-1] = arr[-1] + 0.5 * (arr[-1] - arr[-2])
    if clamp_lat:
        out = np.clip(out, -90.0, 90.0)
    return out


def _unwrap_lon_deltas(arr: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    """Compute shortest-arc longitude differences along *axis*."""
    diff = np.diff(arr, axis=axis)
    return ((diff + 180.0) % 360.0) - 180.0


def _infer_curvilinear_corners(
    lon2d: NDArray[np.float64], lat2d: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Infer ``(n_lat + 1, n_lon + 1)`` corner coordinates from 2D curvilinear cell centers."""
    n_lat, n_lon = lon2d.shape
    if n_lat == 0 or n_lon == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.float64)

    with np.errstate(invalid="ignore"):
        is_geo_lat = (
            bool(np.nanmin(lat2d) >= -90.001 and np.nanmax(lat2d) <= 90.001)
            if np.any(np.isfinite(lat2d))
            else True
        )

    def _interp_axis1(x: NDArray[np.float64], is_lon: bool) -> NDArray[np.float64]:
        out = np.empty((x.shape[0], x.shape[1] + 1), dtype=np.float64)
        if x.shape[1] == 1:
            out[:, 0] = x[:, 0] - 0.5
            out[:, 1] = x[:, 0] + 0.5
            return out
        dx = _unwrap_lon_deltas(x, axis=1) if is_lon else np.diff(x, axis=1)
        out[:, 1:-1] = x[:, :-1] + 0.5 * dx
        out[:, 0] = x[:, 0] - 0.5 * dx[:, 0]
        out[:, -1] = x[:, -1] + 0.5 * dx[:, -1]
        return out

    def _interp_axis0(x: NDArray[np.float64], is_lon: bool) -> NDArray[np.float64]:
        out = np.empty((x.shape[0] + 1, x.shape[1]), dtype=np.float64)
        if x.shape[0] == 1:
            out[0, :] = x[0, :] - 0.5
            out[1, :] = x[0, :] + 0.5
            return out
        dx = _unwrap_lon_deltas(x, axis=0) if is_lon else np.diff(x, axis=0)
        out[1:-1, :] = x[:-1, :] + 0.5 * dx
        out[0, :] = x[0, :] - 0.5 * dx[0, :]
        out[-1, :] = x[-1, :] + 0.5 * dx[-1, :]
        return out

    lb_cols = _interp_axis1(lon2d, is_lon=True)
    lb_2d = _interp_axis0(lb_cols, is_lon=True)
    pb_cols = _interp_axis1(lat2d, is_lon=False)
    pb_2d = _interp_axis0(pb_cols, is_lon=False)
    if is_geo_lat:
        pb_2d = np.clip(pb_2d, -90.0, 90.0)
    return np.ascontiguousarray(lb_2d, dtype=np.float64), np.ascontiguousarray(pb_2d, dtype=np.float64)


def _compute_grid_cell_areas_km2(
    grid: GridCoords,
    lon_b: NDArray[np.float64] | None = None,
    lat_b: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute exact spherical grid cell areas in ``km^2`` using pure-Rust kernels."""
    if grid.kind == "rectilinear":
        n_lon = int(grid.lon.size)
        n_lat = int(grid.lat.size)
        if (n_lon == 0 or n_lat == 0) and (lon_b is None or lat_b is None):
            raise ValueError(
                "Cannot compute cell areas in km^2 without grid coordinates (lon, lat) or bounds"
            )
        if lon_b is not None:
            if n_lon == 0:
                if lon_b.ndim == 1:
                    n_lon = int(lon_b.size - 1)
                elif lon_b.ndim == 2 and lon_b.shape[1] == 2:
                    n_lon = int(lon_b.shape[0])
            lon_edges = _edges_1d_n1_from_bounds(lon_b, n_lon, "lon_b")
        else:
            lon_edges = _infer_rectilinear_edges_1d(_rectilinear_eval_lon(grid), clamp_lat=False)
        if lat_b is not None:
            if n_lat == 0:
                if lat_b.ndim == 1:
                    n_lat = int(lat_b.size - 1)
                elif lat_b.ndim == 2 and lat_b.shape[1] == 2:
                    n_lat = int(lat_b.shape[0])
            lat_edges = _edges_1d_n1_from_bounds(lat_b, n_lat, "lat_b")
        else:
            lat_edges = _infer_rectilinear_edges_1d(grid.lat, clamp_lat=True)
        return _rs.rectilinear_cell_areas_km2(
            np.ascontiguousarray(lon_edges, dtype=np.float64),
            np.ascontiguousarray(lat_edges, dtype=np.float64),
        )

    if grid.kind == "curvilinear":
        if grid.lon.ndim != 2 or grid.lat.ndim != 2 or grid.lon.shape != grid.lat.shape:
            raise ValueError(
                f"Curvilinear grid coordinates must be matching 2D arrays, got {grid.lon.shape} and {grid.lat.shape}"
            )
        n_lat, n_lon = grid.lon.shape
        if lon_b is not None and lat_b is not None:
            if lon_b.shape == (n_lat + 1, n_lon + 1) and lat_b.shape == (n_lat + 1, n_lon + 1):
                lb_2d = np.ascontiguousarray(lon_b, dtype=np.float64)
                pb_2d = np.ascontiguousarray(lat_b, dtype=np.float64)
            else:
                raise ValueError(
                    f"Curvilinear bounds must have shape {(n_lat + 1, n_lon + 1)}, "
                    f"got lon_b={lon_b.shape}, lat_b={lat_b.shape}"
                )
        else:
            lb_2d, pb_2d = _infer_curvilinear_corners(grid.lon, grid.lat)
        return _rs.curvilinear_quad_areas_km2(lb_2d, pb_2d)

    if grid.kind == "healpix":
        if grid.healpix_nside is None:
            raise ValueError("HEALPix grid is missing healpix_nside")
        cell_area = float(_rs.healpix_cell_area_km2(int(grid.healpix_nside)))
        n_cells = (
            int(grid.spatial_shape[0])
            if grid.spatial_shape is not None
            else (
                int(grid.healpix_cell_ids.size)
                if grid.healpix_cell_ids is not None
                else 12 * int(grid.healpix_nside) ** 2
            )
        )
        return np.full((n_cells,), cell_area, dtype=np.float64)

    raise NotImplementedError(
        f"regional_area_km2 / area_km2 is supported on rectilinear, curvilinear, and healpix grids; got {grid.kind!r}"
    )


def _is_table_like_for_points(obj: Any) -> bool:
    if isinstance(obj, Mapping):
        return True
    if hasattr(obj, "schema") and hasattr(obj, "column_names"):
        return True
    if hasattr(obj, "columns") and (hasattr(obj, "assign") or hasattr(obj, "with_columns")):
        return True
    return False


def _col_to_f64_1d(col_val: Any, col_name: str) -> NDArray[np.float64]:
    if is_xarray_object(col_val):
        col_val = _unwrap_array_data(col_val)
    if isinstance(col_val, np.ma.MaskedArray):
        if np.ma.is_masked(col_val) and np.any(np.ma.getmaskarray(col_val)):
            return np.ascontiguousarray(
                np.ma.filled(col_val.astype(np.float64, copy=False), np.nan).ravel(),
                dtype=np.float64,
            )
        col_val = np.ma.getdata(col_val)
    if hasattr(col_val, "to_numpy"):
        try:
            arr = col_val.to_numpy(zero_copy_only=False)
        except TypeError:
            arr = col_val.to_numpy()
    else:
        arr = np.asarray(col_val)
    if arr.dtype == object:
        # Handle Arrow-like / nullable Python sequences containing None
        arr = np.asarray([np.nan if v is None else float(v) for v in arr], dtype=np.float64)
    else:
        arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Column {col_name!r} must be 1D, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _resolve_table_lon_lat_cols(
    col_names: Sequence[str],
    lon_col: str | None,
    lat_col: str | None,
) -> tuple[str, str]:
    col_set = set(col_names)
    lower_map: dict[str, str] = {}
    for c in col_names:
        lower_map.setdefault(str(c).lower(), c)

    def _find_one(explicit: str | None, candidates: tuple[str, ...], role: str) -> str:
        if explicit is not None:
            if explicit in col_set:
                return explicit
            raise KeyError(
                f"{role} column {explicit!r} not found in table; available columns: {list(col_names)}"
            )
        for cand in candidates:
            if cand in col_set:
                return cand
        for cand in candidates:
            matched = lower_map.get(cand.lower())
            if matched is not None:
                return matched
        raise KeyError(
            f"Could not auto-detect {role} column from {candidates}; available columns: {list(col_names)}"
        )

    if lon_col is None and lat_col is None:
        for lo_c, la_c in (("lon", "lat"), ("longitude", "latitude"), ("x", "y")):
            if lo_c in col_set and la_c in col_set:
                return lo_c, la_c
        for lo_c, la_c in (("lon", "lat"), ("longitude", "latitude"), ("x", "y")):
            lo_m = lower_map.get(lo_c)
            la_m = lower_map.get(la_c)
            if lo_m is not None and la_m is not None:
                return lo_m, la_m
        raise KeyError(
            "Could not auto-detect (lon, lat) columns (expected ('lon','lat'), "
            "('longitude','latitude'), or ('x','y')); "
            f"available columns: {list(col_names)}"
        )

    eff_lon = _find_one(lon_col, ("lon", "longitude", "x"), "longitude")
    eff_lat = _find_one(lat_col, ("lat", "latitude", "y"), "latitude")
    return eff_lon, eff_lat


def _extract_point_coords(
    lon: Any,
    lat: Any,
    *,
    lon_col: str | None = None,
    lat_col: str | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], tuple[int, ...]]:
    if lat is None:
        if not _is_table_like_for_points(lon):
            raise TypeError("When lat is omitted, lon must be a DataFrame, pyarrow.Table, or dict/Mapping")
        if isinstance(lon, Mapping):
            col_names = [str(k) for k in lon.keys()]
            lo_c, la_c = _resolve_table_lon_lat_cols(col_names, lon_col, lat_col)
            lon_1d = _col_to_f64_1d(lon[lo_c], lo_c)
            lat_1d = _col_to_f64_1d(lon[la_c], la_c)
        elif hasattr(lon, "schema") and hasattr(lon, "column_names"):
            col_names = [str(c) for c in lon.column_names]
            lo_c, la_c = _resolve_table_lon_lat_cols(col_names, lon_col, lat_col)
            lon_1d = _col_to_f64_1d(lon[lo_c], lo_c)
            lat_1d = _col_to_f64_1d(lon[la_c], la_c)
        else:
            col_names = [str(c) for c in lon.columns]
            lo_c, la_c = _resolve_table_lon_lat_cols(col_names, lon_col, lat_col)
            lon_1d = _col_to_f64_1d(lon[lo_c], lo_c)
            lat_1d = _col_to_f64_1d(lon[la_c], la_c)
        if lon_1d.shape != lat_1d.shape:
            raise ValueError(
                f"Table longitude column shape {lon_1d.shape} does not match latitude column shape {lat_1d.shape}"
            )
        return lon_1d, lat_1d, lon_1d.shape

    def _to_f64_nd(raw: Any, name: str) -> NDArray[np.float64]:
        if is_xarray_object(raw):
            if hasattr(raw, "data_vars"):
                raise TypeError(f"{name} cannot be an xarray.Dataset")
            raw = _unwrap_array_data(raw)
        if isinstance(raw, np.ma.MaskedArray):
            if np.ma.is_masked(raw) and np.any(np.ma.getmaskarray(raw)):
                return np.asarray(
                    np.ma.filled(raw.astype(np.float64, copy=False), np.nan),
                    dtype=np.float64,
                )
            raw = np.ma.getdata(raw)
        if hasattr(raw, "to_numpy"):
            try:
                arr = raw.to_numpy(zero_copy_only=False)
            except TypeError:
                arr = raw.to_numpy()
        else:
            arr = np.asarray(raw)
        if arr.dtype == object:
            flat = np.asarray([np.nan if v is None else float(v) for v in arr.flat], dtype=np.float64)
            return flat.reshape(arr.shape)
        return np.asarray(arr, dtype=np.float64)

    lon_arr = _to_f64_nd(lon, "lon")
    lat_arr = _to_f64_nd(lat, "lat")
    if lon_arr.shape != lat_arr.shape:
        raise ValueError(f"lon shape {lon_arr.shape} does not match lat shape {lat_arr.shape}")
    orig_shape = lon_arr.shape
    return (
        np.ascontiguousarray(lon_arr.ravel(), dtype=np.float64),
        np.ascontiguousarray(lat_arr.ravel(), dtype=np.float64),
        orig_shape,
    )


def _unwrap_parquet_crs(raw_crs: Any) -> str | None:
    if raw_crs is None:
        return None
    if isinstance(raw_crs, str):
        s = raw_crs.strip()
        return s or None
    if isinstance(raw_crs, Mapping):
        cid = raw_crs.get("id")
        if isinstance(cid, Mapping) and "authority" in cid and "code" in cid:
            return f"{cid['authority']}:{cid['code']}"
        return json.dumps(raw_crs)
    return str(raw_crs)


def _extract_geoarrow_schema_crs_and_geom_col(
    obj: Any, geom_col: str | None
) -> tuple[str | None, str | None]:
    schema = getattr(obj, "schema", None)
    metadata = getattr(schema, "metadata", None) if schema is not None else None
    if not metadata or b"geo" not in metadata:
        return geom_col, None
    try:
        geo_meta = json.loads(metadata[b"geo"].decode("utf-8"))
    except Exception:
        return geom_col, None
    eff_geom = geom_col or geo_meta.get("primary_column")
    cols_meta = geo_meta.get("columns", {})
    col_entry = cols_meta.get(eff_geom) if eff_geom and isinstance(cols_meta, Mapping) else None
    if isinstance(col_entry, Mapping):
        return eff_geom, _unwrap_parquet_crs(col_entry.get("crs"))
    return eff_geom, None


def _normalize_multi_stats(
    stats: str | Sequence[str | tuple[str, float | int]],
) -> tuple[list[str], list[str]]:
    """Normalize user stat specifications into ``(rust_kinds, output_names)``."""
    if isinstance(stats, str):
        items: Sequence[Any] = (stats,)
    elif isinstance(stats, Iterable):
        items = list(stats)
    else:
        raise TypeError("stats must be a string or sequence of stat names/(kind, param) tuples")
    if not items:
        raise ValueError("stats must contain at least one statistic")

    _known_kinds = frozenset(
        {
            "mean",
            "sum",
            "count",
            "std",
            "var",
            "min",
            "max",
            "median",
            "skew",
            "kurtosis",
            "argmin",
            "argmax",
            "weight_sum",
        }
    )

    rust_kinds: list[str] = []
    out_names: list[str] = []
    seen_names: set[str] = set()
    for item in items:
        if isinstance(item, str):
            raw = item.strip()
            if not raw:
                raise ValueError("stat name must not be empty")
            low = raw.lower()
            rk = low if low in _known_kinds else raw
            name = raw
        elif isinstance(item, tuple) and len(item) == 2:
            k = str(item[0]).strip().lower()
            param = item[1]
            if k in ("q", "quantile"):
                qf = float(param)
                if not np.isfinite(qf) or not (0.0 <= qf <= 1.0):
                    raise ValueError(f"quantile must be finite and in [0.0, 1.0], got {param!r}")
                rk = f"quantile:{qf}"
                pct = qf * 100.0
                if abs(pct - round(pct)) < 1e-9:
                    name = f"q{int(round(pct))}"
                else:
                    name = f"q{qf:g}"
            elif k in ("std", "var"):
                dd = int(param)
                if dd < 0:
                    raise ValueError(f"ddof must be non-negative, got {param!r}")
                rk = f"{k}:{dd}"
                name = k if k not in seen_names else f"{k}_{dd}"
            else:
                raise ValueError(f"Unsupported tuple stat specification: {item!r}")
        else:
            raise TypeError(f"Each stat entry must be a str or (kind, param) tuple; got {item!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate statistic output name {name!r}")
        seen_names.add(name)
        rust_kinds.append(rk)
        out_names.append(name)
    return rust_kinds, out_names


def _drop_region_indices(
    out: NDArray[np.float64],
    kind: str,
    n_regions: int,
) -> list[int]:
    if kind == "count":
        keep_mask = np.any(out > 0, axis=tuple(range(out.ndim - 1)))
    elif kind in ("weight_sum", "area_km2"):
        keep_mask = np.any(np.isfinite(out) & (out > 0), axis=tuple(range(out.ndim - 1)))
    else:
        keep_mask = np.any(np.isfinite(out), axis=tuple(range(out.ndim - 1)))
    return (
        [i for i, k in enumerate(keep_mask) if k] if len(keep_mask) == n_regions else list(range(n_regions))
    )


def _build_region_coords(
    meta: Any,
    keep_indices: list[int] | None = None,
    *,
    include_metadata: bool | Sequence[str] = False,
) -> dict[str, Any]:
    """Build region-axis coordinate arrays, optionally attaching metadata columns."""
    idxs = list(range(len(meta._numbers))) if keep_indices is None else keep_indices
    coords: dict[str, Any] = {
        "region": ("region", np.asarray([meta._numbers[i] for i in idxs], dtype=np.int64)),
        "abbrevs": ("region", np.asarray([meta._abbrevs[i] for i in idxs])),
        "names": ("region", np.asarray([meta._names[i] for i in idxs])),
    }
    if not include_metadata:
        return coords

    meta_dict = getattr(meta, "_metadata", {})
    iso_list = getattr(meta, "_iso_a3s", [])
    if include_metadata is True:
        cols = list(meta_dict.keys())
        if any(x is not None for x in iso_list) and "iso_a3" not in meta_dict:
            cols.append("iso_a3")
    elif isinstance(include_metadata, str):
        cols = [include_metadata]
    else:
        cols = [str(c) for c in include_metadata]

    for col in cols:
        if col in ("region", "abbrevs", "names"):
            continue
        if col in meta_dict:
            vals = meta_dict[col]
        elif col == "iso_a3" and len(iso_list) == len(meta._numbers):
            vals = ["" if v is None else v for v in iso_list]
        else:
            raise KeyError(f"Metadata column {col!r} not found; available: {sorted(meta_dict)}")
        coords[col] = ("region", np.asarray([vals[i] for i in idxs]))
    return coords


def _finalize_drop_and_wrap(
    meta: Regions | ReductionPlan,
    out: NDArray[np.float64],
    *,
    kind: str,
    drop: bool,
    is_xr: bool,
    da_ordered: Any = None,
    lead_dims: tuple[str, ...] = (),
    orig_data: Any = None,
    index_coords: bool = False,
    include_metadata: bool | Sequence[str] = False,
) -> Any:
    keep_indices = (
        _drop_region_indices(out, kind, len(meta._numbers)) if drop else list(range(len(meta._numbers)))
    )
    if drop:
        out = out[..., keep_indices]

    if is_xr:
        xr = _require_xarray()
        lead_coords = {
            cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
        }
        lead_coords.update(_build_region_coords(meta, keep_indices, include_metadata=include_metadata))
        da = xr.DataArray(
            out,
            dims=(*lead_dims, "region"),
            coords=lead_coords,
            name=getattr(orig_data, "name", None),
            attrs=dict(getattr(orig_data, "attrs", {})),
        )
        return set_region_indexes(da) if index_coords else da
    return out


class ReductionPlan:
    """Reusable pre-compiled spatial reduction plan for fast repeated regional aggregations."""

    __slots__ = (
        "_regions",
        "_numbers",
        "_names",
        "_abbrevs",
        "_iso_a3s",
        "_metadata",
        "_rs_plan",
        "_grid",
        "_weights_np",
        "_cos_lat",
        "_fractional",
        "_area_mode",
        "_edge_rule",
        "_wrap_lon",
        "_use_overlap_resolution",
        "_lon_b",
        "_lat_b",
    )

    def __init__(
        self,
        regions: Regions | None,
        rs_plan: _rs.ReductionPlan,
        grid: GridCoords,
        *,
        numbers: Sequence[int] | None = None,
        names: Sequence[str] | None = None,
        abbrevs: Sequence[str] | None = None,
        iso_a3s: Sequence[str | None] | None = None,
        metadata: dict[str, list[Any]] | None = None,
        weights_np: NDArray[Any] | None = None,
        cos_lat: bool = False,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
    ) -> None:
        self._regions = regions
        if regions is not None:
            self._numbers = list(regions._numbers)
            self._names = list(regions._names)
            self._abbrevs = list(regions._abbrevs)
            self._iso_a3s = list(regions._iso_a3s)
            self._metadata = {k: list(v) for k, v in regions._metadata.items()}
        else:
            n_reg = rs_plan.n_regions
            self._numbers = list(range(n_reg)) if numbers is None else [int(x) for x in numbers]
            self._names = [f"Region{n}" for n in self._numbers] if names is None else [str(x) for x in names]
            self._abbrevs = [f"r{n}" for n in self._numbers] if abbrevs is None else [str(x) for x in abbrevs]
            self._iso_a3s = (
                [None] * n_reg if iso_a3s is None else [None if x is None else str(x) for x in iso_a3s]
            )
            self._metadata = {k: list(v) for k, v in (metadata or {}).items()}
        self._rs_plan = rs_plan
        self._grid = grid
        self._weights_np = weights_np
        self._cos_lat = cos_lat
        self._fractional = fractional
        self._area_mode = area_mode
        self._edge_rule = edge_rule
        self._wrap_lon = wrap_lon
        self._use_overlap_resolution = use_overlap_resolution
        self._lon_b = lon_b
        self._lat_b = lat_b

    @classmethod
    def from_mask_array(
        cls,
        mask: Any,
        *,
        lat: Any = None,
        weights: Any = None,
        region_numbers: Sequence[int] | None = None,
        names: Sequence[str] | None = None,
        abbrevs: Sequence[str] | None = None,
        fill_value: int = -1,
    ) -> ReductionPlan:
        """Compile a :class:`ReductionPlan` directly from a 1D/2D integer mask or 3D boolean/fractional mask."""
        is_xr = is_xarray_object(mask)
        mask_obj = mask
        if is_dask_collection(mask_obj):
            if hasattr(mask_obj, "compute"):
                mask_obj = mask_obj.compute()
            else:
                raise TypeError("Pass a computed NumPy array or xarray.DataArray for mask")

        arr = np.asarray(mask_obj.data if is_xr else mask_obj)
        if arr.ndim == 0 or arr.size == 0:
            raise ValueError("mask array must be non-empty")

        inferred_nums = region_numbers
        inferred_names = names
        inferred_abbrevs = abbrevs

        if is_xr and "region" in mask_obj.dims:
            if mask_obj.dims[0] != "region":
                other_dims = [d for d in mask_obj.dims if d != "region"]
                mask_obj = mask_obj.transpose("region", *other_dims)
                arr = np.asarray(mask_obj.data)
            spatial_dims = tuple(str(d) for d in mask_obj.dims[1:])
            spatial_shape = tuple(int(s) for s in arr.shape[1:])
            if inferred_nums is None and "region" in mask_obj.coords:
                inferred_nums = [int(v) for v in np.asarray(mask_obj.coords["region"].values)]
            if inferred_names is None and "names" in mask_obj.coords:
                inferred_names = [str(v) for v in np.asarray(mask_obj.coords["names"].values)]
            if inferred_abbrevs is None and "abbrevs" in mask_obj.coords:
                inferred_abbrevs = [str(v) for v in np.asarray(mask_obj.coords["abbrevs"].values)]
            is_3d_mask = True
        elif arr.dtype == np.bool_:
            if arr.ndim >= 3:
                is_3d_mask = True
                spatial_shape = tuple(int(s) for s in arr.shape[1:])
                spatial_dims = (
                    tuple(str(d) for d in mask_obj.dims[1:])
                    if is_xr
                    else (
                        ("y", "x")
                        if len(spatial_shape) == 2
                        else tuple(f"dim_{i}" for i in range(len(spatial_shape)))
                    )
                )
            elif arr.ndim == 2 and inferred_nums is not None and len(inferred_nums) == arr.shape[0]:
                is_3d_mask = True
                spatial_shape = (int(arr.shape[1]),)
                spatial_dims = (str(mask_obj.dims[1]),) if is_xr else ("cell",)
            else:
                arr = arr[np.newaxis, ...]
                is_3d_mask = True
                spatial_shape = tuple(int(s) for s in arr.shape[1:])
                spatial_dims = (
                    tuple(str(d) for d in mask_obj.dims)
                    if is_xr
                    else (("y", "x") if len(spatial_shape) == 2 else ("cell",))
                )
        elif arr.ndim >= 3 and np.issubdtype(arr.dtype, np.floating):
            is_3d_mask = True
            spatial_shape = tuple(int(s) for s in arr.shape[1:])
            spatial_dims = (
                tuple(str(d) for d in mask_obj.dims[1:])
                if is_xr
                else (
                    ("y", "x")
                    if len(spatial_shape) == 2
                    else tuple(f"dim_{i}" for i in range(len(spatial_shape)))
                )
            )
        else:
            is_3d_mask = False
            spatial_shape = tuple(int(s) for s in arr.shape)
            spatial_dims = (
                tuple(str(d) for d in mask_obj.dims)
                if is_xr
                else (
                    ("y", "x")
                    if len(spatial_shape) == 2
                    else (
                        ("cell",)
                        if len(spatial_shape) == 1
                        else tuple(f"dim_{i}" for i in range(len(spatial_shape)))
                    )
                )
            )

        if is_xr:
            spatial_coords = {
                cname: cval
                for cname, cval in mask_obj.coords.items()
                if all(d in spatial_dims for d in cval.dims)
            }
        else:
            spatial_coords = {}

        cos_lat = False
        w_np: NDArray[np.float64] | None = None
        if isinstance(weights, str):
            w_key = weights.lower()
            if w_key in ("cos_lat", "area"):
                cos_lat = True
            else:
                raise ValueError(
                    f"Unknown weights preset {weights!r}; expected 'cos_lat', 'area', array, or None"
                )
        elif weights is not None:
            w_obj = weights
            if is_xarray_object(w_obj) and len(spatial_shape) == 2 and w_obj.ndim == 2:
                if tuple(w_obj.dims) == (spatial_dims[1], spatial_dims[0]):
                    w_obj = w_obj.transpose(*spatial_dims)
                elif is_xr and tuple(w_obj.dims) != spatial_dims:
                    raise ValueError(
                        f"weights dims {w_obj.dims} incompatible with mask spatial dims {spatial_dims}"
                    )
            w_raw = _unwrap_array_data(w_obj)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_np = np.ascontiguousarray(_coerce_weights_np(w_raw), dtype=np.float64)
            if w_np.ndim > 1:
                w_np = np.ascontiguousarray(w_np.ravel())

        lat_obj = lat
        if lat_obj is None and cos_lat and is_xr:
            try:
                lat_obj = _find_cf_coord(mask_obj, "Y", "latitude", "degrees_north", _LAT_CANDIDATES)
            except KeyError:
                lat_obj = None

        lat_np: NDArray[np.float64] | None = None
        if lat_obj is not None:
            lat_raw = _as_f64_contiguous(_unwrap_array_data(lat_obj), "lat")
            lat_deg = _maybe_convert_radians(lat_raw, lat_obj, getattr(lat_obj, "name", "lat") or "lat")
            lat_np = np.ascontiguousarray(lat_deg.ravel(), dtype=np.float64)

        if is_3d_mask:
            n_reg = int(arr.shape[0])
            num_list = list(range(n_reg)) if inferred_nums is None else [int(x) for x in inferred_nums]
            if len(num_list) != n_reg:
                raise ValueError(f"region_numbers length ({len(num_list)}) != mask first dimension ({n_reg})")
            if arr.dtype == np.bool_:
                mask_bool = np.ascontiguousarray(arr, dtype=np.bool_)
                rs_plan = _rs.ReductionPlan.from_dense_mask_3d_bool(
                    mask_bool,
                    list(spatial_shape),
                    lat=lat_np,
                    weights=w_np,
                    cos_lat=cos_lat,
                )
            else:
                mask_f64 = np.ascontiguousarray(arr, dtype=np.float64)
                rs_plan = _rs.ReductionPlan.from_dense_mask_3d_f64(
                    mask_f64,
                    list(spatial_shape),
                    lat=lat_np,
                    weights=w_np,
                    cos_lat=cos_lat,
                )
        else:
            fv = int(fill_value)
            if np.issubdtype(arr.dtype, np.floating):
                fin = arr[np.isfinite(arr)]
                if fin.size > 0 and not np.all(np.floor(fin) == fin):
                    raise ValueError(
                        "2D float mask must contain integer region numbers and NaN for unmasked cells"
                    )
                if fin.size > 0 and np.any(fin == fv):
                    cand = -999_999
                    while np.any(fin == cand):
                        cand -= 1
                    fv = cand
                mask_i32 = np.ascontiguousarray(np.where(np.isfinite(arr), arr, fv), dtype=np.int32)
            else:
                mask_i32 = np.ascontiguousarray(arr, dtype=np.int32)

            if inferred_nums is None:
                uniq = np.unique(mask_i32)
                num_list = [int(v) for v in uniq if int(v) != fv]
            else:
                num_list = [int(x) for x in inferred_nums]

            rs_plan = _rs.ReductionPlan.from_dense_mask_i32(
                mask_i32,
                list(spatial_shape),
                num_list,
                fill_value=fv,
                lat=lat_np,
                weights=w_np,
                cos_lat=cos_lat,
            )

        n_reg = len(num_list)
        name_list = (
            [f"Region{n}" for n in num_list] if inferred_names is None else [str(x) for x in inferred_names]
        )
        abbrev_list = (
            [f"r{n}" for n in num_list] if inferred_abbrevs is None else [str(x) for x in inferred_abbrevs]
        )
        if len(name_list) != n_reg or len(abbrev_list) != n_reg:
            raise ValueError("names and abbrevs must have the same length as region_numbers")

        gkind = (
            "rectilinear"
            if len(spatial_shape) == 2
            else ("unstructured" if len(spatial_shape) == 1 else "nd")
        )
        grid = GridCoords(
            kind=gkind,
            lon=np.empty(0, dtype=np.float64),
            lat=lat_np if lat_np is not None else np.empty(0, dtype=np.float64),
            dims=spatial_dims,
            coords=spatial_coords,
            is_xarray=is_xr,
            is_dask=False,
            spatial_shape=spatial_shape,
        )
        return cls(
            None,
            rs_plan,
            grid,
            numbers=num_list,
            names=name_list,
            abbrevs=abbrev_list,
            weights_np=w_np,
            cos_lat=cos_lat,
            fractional=False,
        )

    @property
    def regions(self) -> Regions | None:
        return self._regions

    @property
    def numbers(self) -> list[int]:
        return list(self._numbers)

    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    def abbrevs(self) -> list[str]:
        return list(self._abbrevs)

    @property
    def iso_a3s(self) -> list[str | None]:
        return list(self._iso_a3s)

    @property
    def n_regions(self) -> int:
        return self._rs_plan.n_regions

    @property
    def n_cells(self) -> int:
        return self._rs_plan.n_cells

    @property
    def nnz(self) -> int:
        return self._rs_plan.nnz

    @property
    def grid_kind(self) -> str:
        return self._rs_plan.grid_kind

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple(self._rs_plan.grid_shape)

    @property
    def indptr(self) -> NDArray[np.uintp]:
        return self._rs_plan.indptr

    @property
    def cell_indices(self) -> NDArray[np.uint32]:
        return self._rs_plan.cell_indices

    @property
    def weights(self) -> NDArray[np.float64]:
        return self._rs_plan.weights

    @property
    def region_total_weights(self) -> NDArray[np.float64]:
        """Total structural weight assigned to each region across all grid cells."""
        return self._rs_plan.region_total_weights

    def _reduce_ordered_da(
        self,
        da_ordered: Any,
        lead_dims: tuple[str, ...],
        *,
        orig_da: Any,
        kind: str,
        drop: bool,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        parallel: bool | None = None,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        eff_parallel = bool(get_options()["parallel"]) if parallel is None else bool(parallel)
        if is_dask_collection(da_ordered):
            if drop:
                raise ValueError(
                    "drop=True is not supported for lazy Dask reductions because active non-NaN "
                    "regions depend on deferred data values; pass drop=False or call .compute() first."
                )
            if (
                self._regions is None
                and _is_multi_spatial_chunk(da_ordered, self._grid)
                and self._grid.kind not in ("rectilinear", "curvilinear")
            ):
                raise ValueError(
                    "Multi-spatial-chunk Dask reductions on 1D/ND raw-mask ReductionPlans require "
                    "a single spatial chunk or explicit .compute()."
                )
            if kind in ("skew", "kurtosis", "weight_sum") and _is_multi_spatial_chunk(da_ordered, self._grid):
                da_ordered = da_ordered.chunk({d: -1 for d in self._grid.dims})
            res = dask_reduce(
                self._regions._prepared if self._regions is not None else None,
                da_ordered,
                self._grid,
                kind=kind,
                weights=self._weights_np,
                cos_lat=self._cos_lat,
                fractional=self._fractional,
                area_mode=self._area_mode,
                edge_rule=self._edge_rule,
                wrap_lon=self._wrap_lon,
                use_overlap_resolution=self._use_overlap_resolution,
                parallel=eff_parallel,
                ddof=ddof,
                q=q,
                min_valid_frac=mvf,
                region_coords=_build_region_coords(self, include_metadata=include_metadata),
                rs_plan=self._rs_plan,
                lon_b=self._lon_b,
                lat_b=self._lat_b,
            )
            return set_region_indexes(res) if index_coords else res

        arr_np = _coerce_reduction_array(da_ordered.data, self._grid, self._rs_plan.n_cells)
        out = self._rs_plan.reduce(
            arr_np, kind=kind, ddof=ddof, q=q, min_valid_frac=mvf, parallel=eff_parallel
        )
        return _finalize_drop_and_wrap(
            self,
            out,
            kind=kind,
            drop=drop,
            is_xr=True,
            da_ordered=da_ordered,
            lead_dims=lead_dims,
            orig_data=orig_da,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def _reduce_multi_ordered_da(
        self,
        da_ordered: Any,
        lead_dims: tuple[str, ...],
        *,
        orig_da: Any,
        rust_kinds: list[str],
        stat_names: list[str],
        ddof: int = 0,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        parallel = bool(get_options()["parallel"])
        reg_coords = _build_region_coords(self, include_metadata=include_metadata)
        if is_dask_collection(da_ordered):
            if drop:
                raise ValueError(
                    "drop=True is not supported for lazy Dask reductions because active non-NaN "
                    "regions depend on deferred data values; pass drop=False or call .compute() first."
                )
            if (
                self._regions is None
                and _is_multi_spatial_chunk(da_ordered, self._grid)
                and self._grid.kind not in ("rectilinear", "curvilinear")
            ):
                raise ValueError(
                    "Multi-spatial-chunk Dask reductions on 1D/ND raw-mask ReductionPlans require "
                    "a single spatial chunk or explicit .compute()."
                )
            if any(
                rk in ("skew", "kurtosis", "argmin", "argmax", "weight_sum") for rk in rust_kinds
            ) and _is_multi_spatial_chunk(da_ordered, self._grid):
                da_ordered = da_ordered.chunk({d: -1 for d in self._grid.dims})
            ds_res = dask_reduce_multi(
                self._regions._prepared if self._regions is not None else None,
                da_ordered,
                self._grid,
                kinds=rust_kinds,
                stat_names=stat_names,
                weights=self._weights_np,
                cos_lat=self._cos_lat,
                fractional=self._fractional,
                area_mode=self._area_mode,
                edge_rule=self._edge_rule,
                wrap_lon=self._wrap_lon,
                use_overlap_resolution=self._use_overlap_resolution,
                parallel=parallel,
                ddof=ddof,
                min_valid_frac=mvf,
                region_coords=reg_coords,
                rs_plan=self._rs_plan,
                lon_b=self._lon_b,
                lat_b=self._lat_b,
            )
            return set_region_indexes(ds_res) if index_coords else ds_res

        arr_np = _coerce_reduction_array(da_ordered.data, self._grid, self._rs_plan.n_cells)
        raw = self._rs_plan.reduce_multi(arr_np, rust_kinds, ddof=ddof, min_valid_frac=mvf, parallel=parallel)
        return self._wrap_multi_result(
            raw,
            rust_kinds=rust_kinds,
            stat_names=stat_names,
            drop=drop,
            is_xr=True,
            da_ordered=da_ordered,
            lead_dims=lead_dims,
            orig_data=orig_da,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def _wrap_multi_result(
        self,
        raw: NDArray[np.float64],
        *,
        rust_kinds: list[str],
        stat_names: list[str],
        drop: bool,
        is_xr: bool,
        da_ordered: Any = None,
        lead_dims: tuple[str, ...] = (),
        orig_data: Any = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        keep_indices = list(range(len(self._numbers)))
        if drop:
            non_count = [i for i, k in enumerate(rust_kinds) if k != "count"]
            if non_count:
                reduce_axes = (0, *range(1, raw.ndim - 1))
                keep_mask = np.any(np.isfinite(raw[non_count]), axis=reduce_axes)
            else:
                reduce_axes = (0, *range(1, raw.ndim - 1))
                keep_mask = np.any(raw > 0, axis=reduce_axes)
            keep_indices = [i for i, k in enumerate(keep_mask) if k]
            raw = raw[..., keep_indices]

        if not is_xr:
            return {name: np.ascontiguousarray(raw[i]) for i, name in enumerate(stat_names)}

        xr = _require_xarray()
        lead_coords = {
            cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
        }
        lead_coords.update(_build_region_coords(self, keep_indices, include_metadata=include_metadata))
        dims = (*lead_dims, "region")
        attrs = dict(getattr(orig_data, "attrs", {}))
        data_vars = {name: (dims, np.ascontiguousarray(raw[i]), attrs) for i, name in enumerate(stat_names)}
        ds = xr.Dataset(data_vars=data_vars, coords=lead_coords)
        return set_region_indexes(ds) if index_coords else ds

    def _order_xarray_for_plan(self, da: Any) -> tuple[Any, tuple[str, ...]]:
        if self._grid.is_xarray or all(d in da.dims for d in self._grid.dims):
            return _order_xarray_for_grid(da, self._grid)
        sdim = len(self.grid_shape)
        if da.ndim >= sdim and tuple(da.shape[-sdim:]) == self.grid_shape:
            return da, tuple(str(d) for d in da.dims[:-sdim])
        return _order_xarray_for_grid(da, self._grid)

    def _reduce(
        self,
        data: Any,
        *,
        kind: str,
        drop: bool = False,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        parallel: bool | None = None,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        eff_parallel = bool(get_options()["parallel"]) if parallel is None else bool(parallel)
        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _require_xarray()
                out_vars: dict[Any, Any] = {}
                reduced_any = False
                sdim = len(self.grid_shape)
                for vname, da in data.data_vars.items():
                    matches_dims = all(d in da.dims for d in self._grid.dims)
                    matches_tail = (
                        not self._grid.is_xarray
                        and da.ndim >= sdim
                        and tuple(da.shape[-sdim:]) == self.grid_shape
                    )
                    if matches_dims or matches_tail:
                        da_ordered, lead_dims = self._order_xarray_for_plan(da)
                        out_vars[vname] = self._reduce_ordered_da(
                            da_ordered,
                            lead_dims,
                            orig_da=da,
                            kind=kind,
                            drop=drop,
                            ddof=ddof,
                            q=q,
                            min_valid_frac=mvf,
                            index_coords=False,
                            include_metadata=include_metadata,
                            parallel=eff_parallel,
                        )
                        reduced_any = True
                    else:
                        out_vars[vname] = da
                if not reduced_any and len(data.data_vars) > 0:
                    raise ValueError(f"No variables in Dataset contain plan spatial dims {self._grid.dims}")
                ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                return set_region_indexes(ds_out) if index_coords else ds_out

            da_ordered, lead_dims = self._order_xarray_for_plan(data)
            return self._reduce_ordered_da(
                da_ordered,
                lead_dims,
                orig_da=data,
                kind=kind,
                drop=drop,
                ddof=ddof,
                q=q,
                min_valid_frac=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
                parallel=eff_parallel,
            )

        if is_dask_collection(data):
            raise TypeError(
                "Pass an xarray.DataArray wrapping the Dask array (with matching dims) to reduce lazily"
            )
        arr_np = _coerce_reduction_array(data, self._grid, self._rs_plan.n_cells)
        out = self._rs_plan.reduce(
            arr_np, kind=kind, ddof=ddof, q=q, min_valid_frac=mvf, parallel=eff_parallel
        )
        return _finalize_drop_and_wrap(self, out, kind=kind, drop=drop, is_xr=False)

    def reduce_multi(
        self,
        data: Any,
        stats: Sequence[str | tuple[str, float | int]] = ("mean", "std", "count"),
        *,
        ddof: int = 0,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute multiple regional statistics in a single spatial pass."""
        mvf = _validate_min_valid_frac(min_valid_frac)
        rust_kinds, stat_names = _normalize_multi_stats(stats)

        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _require_xarray()
                out_vars: dict[Any, Any] = {}
                reduced_any = False
                sdim = len(self.grid_shape)
                for vname, da in data.data_vars.items():
                    matches_dims = all(d in da.dims for d in self._grid.dims)
                    matches_tail = (
                        not self._grid.is_xarray
                        and da.ndim >= sdim
                        and tuple(da.shape[-sdim:]) == self.grid_shape
                    )
                    if matches_dims or matches_tail:
                        da_ordered, lead_dims = self._order_xarray_for_plan(da)
                        ds_var = self._reduce_multi_ordered_da(
                            da_ordered,
                            lead_dims,
                            orig_da=da,
                            rust_kinds=rust_kinds,
                            stat_names=stat_names,
                            ddof=ddof,
                            drop=drop,
                            min_valid_frac=mvf,
                            index_coords=False,
                            include_metadata=include_metadata,
                        )
                        for sname in stat_names:
                            out_vars[f"{vname}_{sname}"] = ds_var[sname]
                        reduced_any = True
                    else:
                        out_vars[vname] = da
                if not reduced_any and len(data.data_vars) > 0:
                    raise ValueError(f"No variables in Dataset contain plan spatial dims {self._grid.dims}")
                ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                return set_region_indexes(ds_out) if index_coords else ds_out

            da_ordered, lead_dims = self._order_xarray_for_plan(data)
            return self._reduce_multi_ordered_da(
                da_ordered,
                lead_dims,
                orig_da=data,
                rust_kinds=rust_kinds,
                stat_names=stat_names,
                ddof=ddof,
                drop=drop,
                min_valid_frac=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if is_dask_collection(data):
            raise TypeError(
                "Pass an xarray.DataArray wrapping the Dask array (with matching dims) to reduce lazily"
            )
        arr_np = _coerce_reduction_array(data, self._grid, self._rs_plan.n_cells)
        parallel = bool(get_options()["parallel"])
        raw = self._rs_plan.reduce_multi(arr_np, rust_kinds, ddof=ddof, min_valid_frac=mvf, parallel=parallel)
        return self._wrap_multi_result(
            raw,
            rust_kinds=rust_kinds,
            stat_names=stat_names,
            drop=drop,
            is_xr=False,
        )

    stats = reduce_multi

    def mean(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted regional mean using this pre-compiled plan."""
        return self._reduce(
            data,
            kind="mean",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def sum(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted regional sum using this pre-compiled plan."""
        return self._reduce(
            data,
            kind="sum",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def count(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Count valid (non-NaN) grid cells per region using this pre-compiled plan."""
        return self._reduce(
            data,
            kind="count",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def std(
        self,
        data: Any,
        ddof: int = 0,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted/unweighted regional standard deviation."""
        return self._reduce(
            data,
            kind="std",
            ddof=ddof,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def var(
        self,
        data: Any,
        ddof: int = 0,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted/unweighted regional variance."""
        return self._reduce(
            data,
            kind="var",
            ddof=ddof,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def min(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe regional minimum."""
        return self._reduce(
            data,
            kind="min",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def max(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe regional maximum."""
        return self._reduce(
            data,
            kind="max",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def quantile(
        self,
        data: Any,
        q: float = 0.5,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted/unweighted regional quantile in ``[0.0, 1.0]``."""
        return self._reduce(
            data,
            kind="quantile",
            q=float(q),
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def skew(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted/unweighted regional sample skewness."""
        return self._reduce(
            data,
            kind="skew",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def kurtosis(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute NaN-safe weighted/unweighted regional excess kurtosis."""
        return self._reduce(
            data,
            kind="kurtosis",
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def _map_flat_indices_to_coords(self, flat_idx: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
        valid = flat_idx >= 0
        safe_idx = np.where(valid, flat_idx, 0)
        index_f64 = np.where(valid, flat_idx.astype(np.float64), np.nan)
        grid = self._grid
        gshape = self.grid_shape

        if grid.kind == "rectilinear" and len(gshape) == 2:
            n_lat, n_lon = gshape
            row = safe_idx // n_lon
            col = safe_idx % n_lon
            lat_idx = np.where(valid, row.astype(np.float64), np.nan)
            lon_idx = np.where(valid, col.astype(np.float64), np.nan)
            if grid.lat.size == n_lat and grid.lon.size == n_lon:
                lat_vals = np.where(valid, grid.lat[row], np.nan)
                lon_vals = np.where(valid, grid.lon[col], np.nan)
            else:
                lat_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
                lon_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
            return {
                "lon": np.ascontiguousarray(lon_vals, dtype=np.float64),
                "lat": np.ascontiguousarray(lat_vals, dtype=np.float64),
                "index": np.ascontiguousarray(index_f64, dtype=np.float64),
                "lat_index": np.ascontiguousarray(lat_idx, dtype=np.float64),
                "lon_index": np.ascontiguousarray(lon_idx, dtype=np.float64),
            }

        if grid.kind == "curvilinear" and len(gshape) == 2:
            n_lat, n_lon = gshape
            row = safe_idx // n_lon
            col = safe_idx % n_lon
            lat_idx = np.where(valid, row.astype(np.float64), np.nan)
            lon_idx = np.where(valid, col.astype(np.float64), np.nan)
            if grid.lat.shape == (n_lat, n_lon) and grid.lon.shape == (n_lat, n_lon):
                lat_vals = np.where(valid, grid.lat[row, col], np.nan)
                lon_vals = np.where(valid, grid.lon[row, col], np.nan)
            else:
                lat_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
                lon_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
            return {
                "lon": np.ascontiguousarray(lon_vals, dtype=np.float64),
                "lat": np.ascontiguousarray(lat_vals, dtype=np.float64),
                "index": np.ascontiguousarray(index_f64, dtype=np.float64),
                "lat_index": np.ascontiguousarray(lat_idx, dtype=np.float64),
                "lon_index": np.ascontiguousarray(lon_idx, dtype=np.float64),
            }

        if grid.kind == "healpix" and grid.healpix_nside is not None:
            if bool(np.any(valid)):
                hp_lon, hp_lat = healpix_centers(
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                )
                lon_vals = np.where(valid, hp_lon[safe_idx], np.nan)
                lat_vals = np.where(valid, hp_lat[safe_idx], np.nan)
            else:
                lon_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
                lat_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
            return {
                "lon": np.ascontiguousarray(lon_vals, dtype=np.float64),
                "lat": np.ascontiguousarray(lat_vals, dtype=np.float64),
                "index": np.ascontiguousarray(index_f64, dtype=np.float64),
            }

        if grid.lon.size == self._rs_plan.n_cells and grid.lat.size == self._rs_plan.n_cells:
            lon_flat = grid.lon.ravel()
            lat_flat = grid.lat.ravel()
            lon_vals = np.where(valid, lon_flat[safe_idx], np.nan)
            lat_vals = np.where(valid, lat_flat[safe_idx], np.nan)
        else:
            lon_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
            lat_vals = np.full(flat_idx.shape, np.nan, dtype=np.float64)
        out: dict[str, NDArray[np.float64]] = {
            "lon": np.ascontiguousarray(lon_vals, dtype=np.float64),
            "lat": np.ascontiguousarray(lat_vals, dtype=np.float64),
            "index": np.ascontiguousarray(index_f64, dtype=np.float64),
        }
        if len(gshape) == 2 and gshape[1] > 0:
            row = safe_idx // gshape[1]
            col = safe_idx % gshape[1]
            out["lat_index"] = np.ascontiguousarray(
                np.where(valid, row.astype(np.float64), np.nan), dtype=np.float64
            )
            out["lon_index"] = np.ascontiguousarray(
                np.where(valid, col.astype(np.float64), np.nan), dtype=np.float64
            )
        return out

    def _arg_extrema_da(
        self,
        da: Any,
        *,
        is_max: bool,
        drop: bool,
        mvf: float | None,
        index_coords: bool,
        include_metadata: bool | Sequence[str],
    ) -> Any:
        xr = _require_xarray()
        if is_dask_collection(da):
            da = da.compute()
        da_ordered, lead_dims = self._order_xarray_for_plan(da)
        arr_np = _coerce_reduction_array(da_ordered.data, self._grid, self._rs_plan.n_cells)
        parallel = bool(get_options()["parallel"])
        vals, flat_idx = self._rs_plan.reduce_arg_extrema(
            arr_np, is_max=is_max, min_valid_frac=mvf, parallel=parallel
        )
        coord_map = self._map_flat_indices_to_coords(flat_idx)
        keep_indices = (
            _drop_region_indices(vals, "max" if is_max else "min", len(self._numbers))
            if drop
            else list(range(len(self._numbers)))
        )
        if drop:
            vals = vals[..., keep_indices]
            coord_map = {k: v[..., keep_indices] for k, v in coord_map.items()}
        lead_coords = {
            cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
        }
        lead_coords.update(_build_region_coords(self, keep_indices, include_metadata=include_metadata))
        dims = (*lead_dims, "region")
        data_vars: dict[str, Any] = {
            "value": (dims, np.ascontiguousarray(vals), dict(getattr(da, "attrs", {}))),
        }
        for k, v in coord_map.items():
            data_vars[k] = (dims, np.ascontiguousarray(v))
        ds = xr.Dataset(data_vars=data_vars, coords=lead_coords)
        return set_region_indexes(ds) if index_coords else ds

    def _arg_extrema(
        self,
        data: Any,
        *,
        is_max: bool,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _require_xarray()
                out_vars: dict[Any, Any] = {}
                reduced_any = False
                sdim = len(self.grid_shape)
                for vname, da in data.data_vars.items():
                    matches_dims = all(d in da.dims for d in self._grid.dims)
                    matches_tail = (
                        not self._grid.is_xarray
                        and da.ndim >= sdim
                        and tuple(da.shape[-sdim:]) == self.grid_shape
                    )
                    if matches_dims or matches_tail:
                        ds_var = self._arg_extrema_da(
                            da,
                            is_max=is_max,
                            drop=drop,
                            mvf=mvf,
                            index_coords=False,
                            include_metadata=include_metadata,
                        )
                        for sub_name, sub_da in ds_var.data_vars.items():
                            out_vars[f"{vname}_{sub_name}"] = sub_da
                        reduced_any = True
                    else:
                        out_vars[vname] = da
                if not reduced_any and len(data.data_vars) > 0:
                    raise ValueError(f"No variables in Dataset contain plan spatial dims {self._grid.dims}")
                ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                return set_region_indexes(ds_out) if index_coords else ds_out
            return self._arg_extrema_da(
                data,
                is_max=is_max,
                drop=drop,
                mvf=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if is_dask_collection(data):
            raise TypeError(
                "Pass an xarray.DataArray wrapping the Dask array (with matching dims) to reduce lazily"
            )
        arr_np = _coerce_reduction_array(data, self._grid, self._rs_plan.n_cells)
        parallel = bool(get_options()["parallel"])
        vals, flat_idx = self._rs_plan.reduce_arg_extrema(
            arr_np, is_max=is_max, min_valid_frac=mvf, parallel=parallel
        )
        coord_map = self._map_flat_indices_to_coords(flat_idx)
        if drop:
            keep_indices = _drop_region_indices(vals, "max" if is_max else "min", len(self._numbers))
            vals = vals[..., keep_indices]
            coord_map = {k: v[..., keep_indices] for k, v in coord_map.items()}
        out_dict: dict[str, NDArray[np.float64]] = {"value": np.ascontiguousarray(vals)}
        out_dict.update(coord_map)
        return out_dict

    def argmin(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute per-region minimum value and exact spatial coordinates/indices."""
        return self._arg_extrema(
            data,
            is_max=False,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def argmax(
        self,
        data: Any,
        drop: bool = False,
        *,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute per-region maximum value and exact spatial coordinates/indices."""
        return self._arg_extrema(
            data,
            is_max=True,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def _build_pure_area_plan(self, cell_areas: NDArray[np.float64]) -> ReductionPlan:
        """Build an area-weighted ``ReductionPlan`` matching this plan's geometry without cos_lat/user weights."""
        if self._regions is not None:
            return self._regions._compile_reducer_from_grid(
                self._grid,
                lon_b=self._lon_b,
                lat_b=self._lat_b,
                weights=cell_areas,
                fractional=self._fractional,
                area_mode=self._area_mode,
                edge_rule=self._edge_rule,
                wrap_lon=self._wrap_lon,
                pre_validated=True,
            )
        raise NotImplementedError(
            "area_km2 on a loaded/mask-array ReductionPlan with pre-baked cos_lat/custom weights requires regions=..."
        )

    def _area_km2_from_csr(
        self,
        cell_areas: NDArray[np.float64],
        arr_np: NDArray[Any] | None = None,
        mvf: float | None = None,
    ) -> NDArray[np.float64]:
        """Compute static or finite-coverage area in ``km^2`` directly from CSR indices (weight=1.0 per cell)."""
        indptr = self._rs_plan.indptr
        cidx = self._rs_plan.cell_indices
        areas_flat = np.ascontiguousarray(cell_areas.ravel(), dtype=np.float64)
        n_reg = len(self._numbers)
        if arr_np is None:
            out = np.zeros(n_reg, dtype=np.float64)
            for r in range(n_reg):
                s, e = int(indptr[r]), int(indptr[r + 1])
                if s < e:
                    out[r] = float(np.sum(areas_flat[cidx[s:e]]))
            return out

        n_cells = self._rs_plan.n_cells
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
        else:
            n_lead = arr_np.ndim - len(self.grid_shape)
        if n_lead < 0 or int(np.prod(arr_np.shape[n_lead:])) != n_cells:
            raise ValueError(
                f"Input spatial shape {arr_np.shape[n_lead:]} incompatible with plan n_cells={n_cells}"
            )
        lead_shape = arr_np.shape[:n_lead]
        leading_len = int(np.prod(lead_shape)) if lead_shape else 1
        arr_2d = np.reshape(arr_np, (leading_len, n_cells))
        out_2d = np.zeros((leading_len, n_reg), dtype=np.float64)
        check_mvf = mvf is not None and mvf > 0.0
        for r in range(n_reg):
            s, e = int(indptr[r]), int(indptr[r + 1])
            if s == e:
                if check_mvf:
                    out_2d[:, r] = np.nan
                continue
            cols = cidx[s:e]
            w_r = areas_flat[cols]
            tot_w = float(np.sum(w_r))
            fin_r = np.isfinite(arr_2d[:, cols]).astype(np.float64, copy=False)
            val_w = fin_r @ w_r
            if check_mvf:
                assert mvf is not None
                bad = (tot_w <= 0.0) | (~np.isfinite(val_w)) | ((val_w + 1e-12 * tot_w) < (mvf * tot_w))
                val_w = np.where(bad, np.nan, val_w)
            out_2d[:, r] = val_w
        return np.ascontiguousarray(out_2d.reshape((*lead_shape, n_reg)), dtype=np.float64)

    def area_km2(
        self,
        data: Any = None,
        *,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute exact spherical region areas in ``km^2`` (static grid or valid finite ``data`` coverage)."""
        mvf = _validate_min_valid_frac(min_valid_frac)
        if self._regions is not None and self._regions._is_projected_crs():
            raise ValueError(
                "area_km2 requires geographic (lon, lat) coordinates in degrees, "
                f"got projected CRS {self._regions._crs!r}"
            )
        cell_areas = _compute_grid_cell_areas_km2(self._grid, self._lon_b, self._lat_b)
        parallel = bool(get_options()["parallel"])
        use_pure_rust_sum = not self._cos_lat and self._weights_np is None
        use_csr_direct = not use_pure_rust_sum and self._regions is None and not self._fractional

        if data is None:
            if use_pure_rust_sum:
                out = self._rs_plan.reduce(cell_areas, kind="sum", min_valid_frac=mvf, parallel=parallel)
            elif use_csr_direct:
                out = self._area_km2_from_csr(cell_areas)
            else:
                area_plan = self._build_pure_area_plan(cell_areas)
                out = np.ascontiguousarray(area_plan.region_total_weights, dtype=np.float64)
            keep_indices = (
                _drop_region_indices(out, "area_km2", len(self._numbers))
                if drop
                else list(range(len(self._numbers)))
            )
            if drop:
                out = out[..., keep_indices]
            if self._grid.is_xarray:
                xr = _try_import_xarray()
                if xr is not None:
                    coords = _build_region_coords(self, keep_indices, include_metadata=include_metadata)
                    da_out = xr.DataArray(
                        out,
                        dims=("region",),
                        coords=coords,
                        name="area_km2",
                        attrs={"units": "km2"},
                    )
                    return set_region_indexes(da_out) if index_coords else da_out
            return out

        if use_pure_rust_sum or use_csr_direct:
            if is_xarray_object(data):
                if hasattr(data, "data_vars"):
                    xr = _require_xarray()
                    out_vars: dict[Any, Any] = {}
                    reduced_any = False
                    sdim = len(self.grid_shape)
                    for vname, da in data.data_vars.items():
                        matches_dims = all(d in da.dims for d in self._grid.dims)
                        matches_tail = (
                            not self._grid.is_xarray
                            and da.ndim >= sdim
                            and tuple(da.shape[-sdim:]) == self.grid_shape
                        )
                        if matches_dims or matches_tail:
                            out_vars[vname] = self.area_km2(
                                da,
                                drop=drop,
                                min_valid_frac=mvf,
                                index_coords=False,
                                include_metadata=include_metadata,
                            )
                            reduced_any = True
                        else:
                            out_vars[vname] = da
                    if not reduced_any and len(data.data_vars) > 0:
                        raise ValueError(
                            f"No variables in Dataset contain plan spatial dims {self._grid.dims}"
                        )
                    ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                    return set_region_indexes(ds_out) if index_coords else ds_out

                if is_dask_collection(data):
                    data = data.compute()
                da_ordered, lead_dims = self._order_xarray_for_plan(data)
                arr_np = _coerce_reduction_array(da_ordered.data)
                if use_pure_rust_sum:
                    masked_areas = np.where(np.isfinite(arr_np), cell_areas, np.nan)
                    out = self._rs_plan.reduce(
                        masked_areas, kind="sum", min_valid_frac=mvf, parallel=parallel
                    )
                else:
                    out = self._area_km2_from_csr(cell_areas, arr_np=arr_np, mvf=mvf)
                return _finalize_drop_and_wrap(
                    self,
                    out,
                    kind="area_km2",
                    drop=drop,
                    is_xr=True,
                    da_ordered=da_ordered,
                    lead_dims=lead_dims,
                    orig_data=data,
                    index_coords=index_coords,
                    include_metadata=include_metadata,
                )

            if is_dask_collection(data):
                raise TypeError(
                    "Pass an xarray.DataArray wrapping the Dask array (with matching dims) to reduce lazily"
                )
            arr_np = _coerce_reduction_array(data)
            if use_pure_rust_sum:
                masked_areas = np.where(np.isfinite(arr_np), cell_areas, np.nan)
                out = self._rs_plan.reduce(masked_areas, kind="sum", min_valid_frac=mvf, parallel=parallel)
            else:
                out = self._area_km2_from_csr(cell_areas, arr_np=arr_np, mvf=mvf)
            return _finalize_drop_and_wrap(self, out, kind="area_km2", drop=drop, is_xr=False)

        area_plan = self._build_pure_area_plan(cell_areas)
        return area_plan._reduce(
            data,
            kind="weight_sum",
            drop=drop,
            min_valid_frac=mvf,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def save(self, path: str | Path) -> Path:
        """Persist this compiled :class:`ReductionPlan` and metadata to an ``RMXP`` v1 file."""
        p = Path(path)
        grid = self._grid
        grid_payload: dict[str, Any] = {
            "grid_kind": self.grid_kind,
            "grid_shape": [int(x) for x in self.grid_shape],
            "dims": list(grid.dims),
            "is_xarray": bool(grid.is_xarray),
            "healpix_nside": grid.healpix_nside,
            "healpix_nest": bool(grid.healpix_nest),
        }
        if grid.healpix_cell_ids is not None and grid.healpix_cell_ids.size <= 200_000:
            grid_payload["healpix_cell_ids"] = grid.healpix_cell_ids.tolist()

        if grid.lon.size > 0 and grid.lat.size > 0:
            total_coord_elems = int(grid.lon.size + grid.lat.size)
            if total_coord_elems <= 200_000:
                grid_payload["lon"] = grid.lon.tolist()
                grid_payload["lat"] = grid.lat.tolist()
            else:
                grid_payload["lon_summary"] = {
                    "shape": list(grid.lon.shape),
                    "min": float(np.nanmin(grid.lon)),
                    "max": float(np.nanmax(grid.lon)),
                }
                grid_payload["lat_summary"] = {
                    "shape": list(grid.lat.shape),
                    "min": float(np.nanmin(grid.lat)),
                    "max": float(np.nanmax(grid.lat)),
                }

        if self._lon_b is not None and self._lon_b.size <= 200_000:
            grid_payload["lon_b"] = self._lon_b.tolist()
        if self._lat_b is not None and self._lat_b.size <= 200_000:
            grid_payload["lat_b"] = self._lat_b.tolist()

        meta_obj: dict[str, Any] = {
            "format": "rmxp_v1",
            "numbers": list(self._numbers),
            "names": list(self._names),
            "abbrevs": list(self._abbrevs),
            "iso_a3s": list(self._iso_a3s),
            "metadata": dict(self._metadata),
            "cos_lat": bool(self._cos_lat),
            "fractional": bool(self._fractional),
            "area_mode": str(self._area_mode),
            "edge_rule": str(self._edge_rule),
            "wrap_lon": bool(self._wrap_lon),
            "use_overlap_resolution": bool(self._use_overlap_resolution),
            **grid_payload,
        }
        meta_json = json.dumps(meta_obj, separators=(",", ":"), ensure_ascii=False)
        raw_bytes = self._rs_plan.to_rmxp_bytes(meta_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = p.with_name(f".{p.name}.tmp.{os.getpid()}")
        try:
            with tmp_path.open("wb") as fh:
                fh.write(raw_bytes)
            os.replace(tmp_path, p)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return p

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        mmap: bool = True,
        regions: Regions | None = None,
    ) -> ReductionPlan:
        """Load a persisted ``RMXP`` v1 :class:`ReductionPlan` from disk (zero-copy ``mmap`` when enabled)."""
        p = Path(path)

        def _decode_buf(buf: Any) -> tuple[_rs.ReductionPlan, dict[str, Any]]:
            rs_plan, meta_json_str = _rs.ReductionPlan.from_rmxp_bytes(
                buf, grid_kind="unknown", grid_shape=()
            )
            meta = json.loads(meta_json_str) if meta_json_str else {}
            gkind = str(meta.get("grid_kind", "unknown"))
            gshape = [int(x) for x in meta.get("grid_shape", ())]
            if rs_plan.grid_kind == "unknown" and gkind != "unknown" and gshape:
                rs_plan, _ = _rs.ReductionPlan.from_rmxp_bytes(buf, grid_kind=gkind, grid_shape=gshape)
            return rs_plan, meta

        fsize = p.stat().st_size
        if mmap and fsize > 0:
            with p.open("rb") as fh:
                with _mmap.mmap(fh.fileno(), 0, access=_mmap.ACCESS_READ) as mm:
                    rs_plan, meta = _decode_buf(mm)
        else:
            raw = p.read_bytes()
            rs_plan, meta = _decode_buf(raw)

        gkind = str(meta.get("grid_kind", rs_plan.grid_kind))
        gshape = tuple(int(x) for x in meta.get("grid_shape", rs_plan.grid_shape))
        dims = tuple(str(d) for d in meta.get("dims", ()))
        if not dims:
            if len(gshape) == 2:
                dims = ("lat", "lon")
            elif len(gshape) == 1:
                dims = ("cell",)
            else:
                dims = tuple(f"dim_{i}" for i in range(len(gshape)))

        lon_arr = (
            np.ascontiguousarray(np.asarray(meta["lon"], dtype=np.float64))
            if "lon" in meta
            else np.empty(0, dtype=np.float64)
        )
        lat_arr = (
            np.ascontiguousarray(np.asarray(meta["lat"], dtype=np.float64))
            if "lat" in meta
            else np.empty(0, dtype=np.float64)
        )
        lon_b_arr = (
            np.ascontiguousarray(np.asarray(meta["lon_b"], dtype=np.float64)) if "lon_b" in meta else None
        )
        lat_b_arr = (
            np.ascontiguousarray(np.asarray(meta["lat_b"], dtype=np.float64)) if "lat_b" in meta else None
        )
        hp_ids = (
            np.ascontiguousarray(np.asarray(meta["healpix_cell_ids"], dtype=np.uint64))
            if "healpix_cell_ids" in meta
            else None
        )
        grid = GridCoords(
            kind=gkind,
            lon=lon_arr,
            lat=lat_arr,
            dims=dims,
            coords={},
            is_xarray=bool(meta.get("is_xarray", False)),
            is_dask=False,
            spatial_shape=gshape or None,
            healpix_nside=meta.get("healpix_nside"),
            healpix_nest=bool(meta.get("healpix_nest", True)),
            healpix_cell_ids=hp_ids,
        )
        return cls(
            regions,
            rs_plan,
            grid,
            numbers=meta.get("numbers"),
            names=meta.get("names"),
            abbrevs=meta.get("abbrevs"),
            iso_a3s=meta.get("iso_a3s"),
            metadata=meta.get("metadata"),
            cos_lat=bool(meta.get("cos_lat", False)),
            fractional=bool(meta.get("fractional", False)),
            area_mode=str(meta.get("area_mode", "spherical")),
            edge_rule=str(meta.get("edge_rule", "regionmask")),
            wrap_lon=bool(meta.get("wrap_lon", True)),
            use_overlap_resolution=bool(meta.get("use_overlap_resolution", True)),
            lon_b=lon_b_arr,
            lat_b=lat_b_arr,
        )

    @staticmethod
    def _resolve_compact_reducer_inputs(
        *,
        spatial_shape: tuple[int, ...],
        eff_n_reg: int,
        src_grid: GridCoords | None,
        is_xr: bool,
        inferred_nums: Sequence[int] | None,
        inferred_names: Sequence[str] | None,
        inferred_abbrevs: Sequence[str] | None,
        lat: Any,
        weights: Any,
        cos_lat: bool,
        regions: Regions | None,
        source_obj: Any = None,
    ) -> tuple[
        GridCoords,
        str,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
        bool,
        list[int],
        list[str],
        list[str],
    ]:
        eff_cos_lat = bool(cos_lat)
        w_np: NDArray[np.float64] | None = None
        if isinstance(weights, str):
            w_key = weights.lower()
            if w_key in ("cos_lat", "area"):
                eff_cos_lat = True
            else:
                raise ValueError(
                    f"Unknown weights preset {weights!r}; expected 'cos_lat', 'area', array, or None"
                )
        elif weights is not None:
            w_src = weights
            if (
                is_xarray_object(w_src)
                and src_grid is not None
                and all(d in w_src.dims for d in src_grid.dims)
            ):
                w_src, _ = _order_xarray_for_grid(w_src, src_grid)
            w_raw = _unwrap_array_data(w_src)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_np = np.ascontiguousarray(_coerce_weights_np(w_raw), dtype=np.float64)
            if w_np.ndim > 1:
                w_np = np.ascontiguousarray(w_np.ravel(), dtype=np.float64)

        lat_obj = lat
        if lat_obj is None and eff_cos_lat:
            if src_grid is not None:
                if src_grid.kind == "healpix" and src_grid.healpix_nside is not None:
                    _, lat_obj = healpix_centers(
                        src_grid.healpix_nside,
                        nest=src_grid.healpix_nest,
                        cell_ids=src_grid.healpix_cell_ids,
                    )
                elif src_grid.lat.size > 0:
                    lat_obj = src_grid.lat
            if lat_obj is None and source_obj is not None and is_xarray_object(source_obj):
                try:
                    lat_obj = _find_cf_coord(source_obj, "Y", "latitude", "degrees_north", _LAT_CANDIDATES)
                except KeyError:
                    lat_obj = None

        lat_np: NDArray[np.float64] | None = None
        if lat_obj is not None:
            lat_raw = _as_f64_contiguous(_unwrap_array_data(lat_obj), "lat")
            lat_deg = _maybe_convert_radians(lat_raw, lat_obj, getattr(lat_obj, "name", "lat") or "lat")
            lat_np = np.ascontiguousarray(lat_deg.ravel(), dtype=np.float64)

        if src_grid is not None:
            gkind = src_grid.kind
            grid = GridCoords(
                kind=src_grid.kind,
                lon=src_grid.lon,
                lat=lat_np if (src_grid.lat.size == 0 and lat_np is not None) else src_grid.lat,
                dims=src_grid.dims,
                coords=src_grid.coords,
                is_xarray=src_grid.is_xarray,
                is_dask=False,
                lon_source=src_grid.lon_source,
                lat_source=src_grid.lat_source,
                spatial_shape=spatial_shape,
                healpix_nside=src_grid.healpix_nside,
                healpix_nest=src_grid.healpix_nest,
                healpix_cell_ids=src_grid.healpix_cell_ids,
            )
        else:
            gkind = (
                "rectilinear"
                if len(spatial_shape) == 2
                else ("unstructured" if len(spatial_shape) == 1 else "nd")
            )
            sdims = (
                ("lat", "lon")
                if len(spatial_shape) == 2
                else (
                    ("cell",)
                    if len(spatial_shape) == 1
                    else tuple(f"dim_{i}" for i in range(len(spatial_shape)))
                )
            )
            grid = GridCoords(
                kind=gkind,
                lon=np.empty(0, dtype=np.float64),
                lat=lat_np if lat_np is not None else np.empty(0, dtype=np.float64),
                dims=sdims,
                coords={},
                is_xarray=is_xr,
                is_dask=False,
                spatial_shape=spatial_shape,
            )

        if regions is not None:
            eff_nums = list(regions._numbers) if inferred_nums is None else [int(x) for x in inferred_nums]
            eff_names = list(regions._names) if inferred_names is None else [str(x) for x in inferred_names]
            eff_abbrevs = (
                list(regions._abbrevs) if inferred_abbrevs is None else [str(x) for x in inferred_abbrevs]
            )
        else:
            eff_nums = list(range(eff_n_reg)) if inferred_nums is None else [int(x) for x in inferred_nums]
            eff_names = (
                [f"Region{n}" for n in eff_nums]
                if inferred_names is None
                else [str(x) for x in inferred_names]
            )
            eff_abbrevs = (
                [f"r{n}" for n in eff_nums]
                if inferred_abbrevs is None
                else [str(x) for x in inferred_abbrevs]
            )

        return grid, gkind, lat_np, w_np, eff_cos_lat, eff_nums, eff_names, eff_abbrevs

    @classmethod
    def from_bitpacked_mask(
        cls,
        bitmask: BitpackedMask3D | NDArray[np.uint8],
        *,
        n_regions: int | None = None,
        region_numbers: Sequence[int] | None = None,
        names: Sequence[str] | None = None,
        abbrevs: Sequence[str] | None = None,
        lat: Any = None,
        weights: Any = None,
        cos_lat: bool = False,
        regions: Regions | None = None,
    ) -> ReductionPlan:
        """Compile a :class:`ReductionPlan` directly from LSB-first bitpacked ``uint8`` bitplanes."""
        src_grid: GridCoords | None = None
        is_xr = False
        inferred_nums = region_numbers
        inferred_names = names
        inferred_abbrevs = abbrevs

        if isinstance(bitmask, BitpackedMask3D):
            packed_arr = bitmask._data
            eff_n_reg = bitmask._n_regions if n_regions is None else int(n_regions)
            if inferred_nums is None:
                inferred_nums = bitmask._numbers
            if inferred_names is None:
                inferred_names = bitmask._names
            if inferred_abbrevs is None:
                inferred_abbrevs = bitmask._abbrevs
            src_grid = bitmask._grid
            is_xr = bool(bitmask._is_xarray)
        elif is_xarray_object(bitmask):
            bitmask_xr: Any = bitmask
            is_xr = True
            attrs = dict(getattr(bitmask_xr, "attrs", {}))
            if n_regions is not None:
                eff_n_reg = int(n_regions)
            elif "n_regions" in attrs:
                eff_n_reg = int(attrs["n_regions"])
            else:
                raise ValueError("n_regions is required when bitmask DataArray lacks attrs['n_regions']")
            if inferred_nums is None and "region_numbers" in attrs:
                inferred_nums = [int(v) for v in attrs["region_numbers"]]
            if inferred_names is None and "region_names" in attrs:
                inferred_names = [str(v) for v in attrs["region_names"]]
            if inferred_abbrevs is None and "region_abbrevs" in attrs:
                inferred_abbrevs = [str(v) for v in attrs["region_abbrevs"]]
            packed_arr = np.ascontiguousarray(bitmask_xr.values, dtype=np.uint8)
            if bitmask_xr.ndim >= 2:
                sdims = tuple(str(d) for d in bitmask_xr.dims[1:])
                scoords = {
                    k: v
                    for k, v in getattr(bitmask_xr, "coords", {}).items()
                    if all(d in sdims for d in getattr(v, "dims", ()))
                }
                src_grid = GridCoords(
                    kind="rectilinear" if len(sdims) == 2 else ("unstructured" if len(sdims) == 1 else "nd"),
                    lon=np.empty(0, dtype=np.float64),
                    lat=np.empty(0, dtype=np.float64),
                    dims=sdims,
                    coords=scoords,
                    is_xarray=True,
                    is_dask=False,
                    spatial_shape=tuple(int(s) for s in packed_arr.shape[1:]),
                )
        else:
            if n_regions is None:
                raise ValueError("n_regions is required when bitmask is a raw uint8 array")
            eff_n_reg = int(n_regions)
            packed_arr = np.ascontiguousarray(np.asarray(bitmask, dtype=np.uint8))

        if packed_arr.ndim < 2:
            raise ValueError(
                f"bitpacked mask must have at least 2 dimensions (n_planes, *spatial), got {packed_arr.shape}"
            )
        spatial_shape = tuple(int(s) for s in packed_arr.shape[1:])

        (
            grid,
            gkind,
            lat_np,
            w_np,
            eff_cos_lat,
            eff_nums,
            eff_names,
            eff_abbrevs,
        ) = cls._resolve_compact_reducer_inputs(
            spatial_shape=spatial_shape,
            eff_n_reg=eff_n_reg,
            src_grid=src_grid,
            is_xr=is_xr,
            inferred_nums=inferred_nums,
            inferred_names=inferred_names,
            inferred_abbrevs=inferred_abbrevs,
            lat=lat,
            weights=weights,
            cos_lat=cos_lat,
            regions=regions,
            source_obj=bitmask,
        )

        rs_plan = _rs.ReductionPlan.from_bitpacked_mask(
            packed_arr,
            eff_n_reg,
            grid_kind=gkind,
            lat=lat_np,
            weights=w_np,
            cos_lat=eff_cos_lat,
        )

        return cls(
            regions,
            rs_plan,
            grid,
            numbers=eff_nums,
            names=eff_names,
            abbrevs=eff_abbrevs,
            weights_np=w_np,
            cos_lat=eff_cos_lat,
            fractional=False,
        )

    @classmethod
    def from_sparse_mask(
        cls,
        sparse_mask: SparseMask3D | _rs.SparseMask3D,
        *,
        region_numbers: Sequence[int] | None = None,
        names: Sequence[str] | None = None,
        abbrevs: Sequence[str] | None = None,
        lat: Any = None,
        weights: Any = None,
        cos_lat: bool = False,
        regions: Regions | None = None,
    ) -> ReductionPlan:
        """Compile a :class:`ReductionPlan` directly from a CSR :class:`SparseMask3D`."""
        src_grid: GridCoords | None = None
        is_xr = False
        active_rows: list[int] | None = None
        inferred_nums = region_numbers
        inferred_names = names
        inferred_abbrevs = abbrevs

        if isinstance(sparse_mask, SparseMask3D):
            raw_inner = sparse_mask._inner
            active_rows = sparse_mask._active_rows
            eff_n_reg = sparse_mask.n_regions
            if inferred_nums is None:
                inferred_nums = sparse_mask._numbers
            if inferred_names is None:
                inferred_names = sparse_mask._names
            if inferred_abbrevs is None:
                inferred_abbrevs = sparse_mask._abbrevs
            src_grid = sparse_mask._grid
            is_xr = bool(sparse_mask._is_xarray)
            is_fractional = sparse_mask.is_fractional
            spatial_shape: tuple[int, ...] = sparse_mask.spatial_shape
        elif isinstance(sparse_mask, _rs.SparseMask3D):
            raw_inner = sparse_mask
            eff_n_reg = int(sparse_mask.n_regions)
            is_fractional = bool(sparse_mask.is_fractional)
            spatial_shape = (int(sparse_mask.n_lat), int(sparse_mask.n_lon))
        else:
            raise TypeError(f"sparse_mask must be a SparseMask3D instance, got {type(sparse_mask).__name__}")

        (
            grid,
            gkind,
            lat_np,
            w_np,
            eff_cos_lat,
            eff_nums,
            eff_names,
            eff_abbrevs,
        ) = cls._resolve_compact_reducer_inputs(
            spatial_shape=spatial_shape,
            eff_n_reg=eff_n_reg,
            src_grid=src_grid,
            is_xr=is_xr,
            inferred_nums=inferred_nums,
            inferred_names=inferred_names,
            inferred_abbrevs=inferred_abbrevs,
            lat=lat,
            weights=weights,
            cos_lat=cos_lat,
            regions=regions,
            source_obj=sparse_mask,
        )

        rs_plan = _rs.ReductionPlan.from_sparse_mask(
            raw_inner,
            grid_kind=gkind,
            lat=lat_np,
            weights=w_np,
            cos_lat=eff_cos_lat,
            active_rows=active_rows,
        )

        return cls(
            regions,
            rs_plan,
            grid,
            numbers=eff_nums,
            names=eff_names,
            abbrevs=eff_abbrevs,
            weights_np=w_np,
            cos_lat=eff_cos_lat,
            fractional=is_fractional,
        )

    def _wrap_value_counts_da(
        self,
        da: Any,
        *,
        nodata: int | None,
        normalize: bool,
        drop: bool,
        mvf: float | None,
        index_coords: bool,
        include_metadata: bool | Sequence[str],
    ) -> Any:
        xr = _require_xarray()
        if is_dask_collection(da):
            da = da.compute()
        da_ordered, lead_dims = self._order_xarray_for_plan(da)
        arr_np, eff_nodata = _coerce_categorical_array(da_ordered.data, nodata)
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], self._rs_plan.n_cells))
            lead_shape = arr_np.shape[:n_lead]
        else:
            sdim = len(self.grid_shape)
            lead_shape = arr_np.shape[: arr_np.ndim - sdim]
        parallel = bool(get_options()["parallel"])
        nested = self._rs_plan.value_counts(
            arr_np, nodata=eff_nodata, normalize=normalize, min_valid_frac=mvf, parallel=parallel
        )
        n_reg = len(self._numbers)
        obj_arr = _nested_dicts_to_obj_array(nested, lead_shape, n_reg)
        keep_indices = list(range(n_reg))
        if drop:
            keep_indices = [r for r in range(n_reg) if any(bool(d) for d in obj_arr[..., r].flat)]
            obj_arr = obj_arr[..., keep_indices]
        lead_coords = {
            cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
        }
        lead_coords.update(_build_region_coords(self, keep_indices, include_metadata=include_metadata))
        res = xr.DataArray(
            obj_arr,
            dims=(*lead_dims, "region"),
            coords=lead_coords,
            name=getattr(da, "name", None),
            attrs=dict(getattr(da, "attrs", {})),
        )
        return set_region_indexes(res) if index_coords else res

    def value_counts(
        self,
        data: Any,
        *,
        nodata: int | None = None,
        normalize: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute weighted categorical code histogram per region (`dict[int, float]`)."""
        mvf = _validate_min_valid_frac(min_valid_frac)
        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _require_xarray()
                out_vars: dict[Any, Any] = {}
                reduced_any = False
                sdim = len(self.grid_shape)
                for vname, da in data.data_vars.items():
                    matches_dims = all(d in da.dims for d in self._grid.dims)
                    matches_tail = (
                        not self._grid.is_xarray
                        and da.ndim >= sdim
                        and tuple(da.shape[-sdim:]) == self.grid_shape
                    )
                    if matches_dims or matches_tail:
                        out_vars[vname] = self._wrap_value_counts_da(
                            da,
                            nodata=nodata,
                            normalize=normalize,
                            drop=drop,
                            mvf=mvf,
                            index_coords=False,
                            include_metadata=include_metadata,
                        )
                        reduced_any = True
                    else:
                        out_vars[vname] = da
                if not reduced_any and len(data.data_vars) > 0:
                    raise ValueError(f"No variables in Dataset contain plan spatial dims {self._grid.dims}")
                ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                return set_region_indexes(ds_out) if index_coords else ds_out
            return self._wrap_value_counts_da(
                data,
                nodata=nodata,
                normalize=normalize,
                drop=drop,
                mvf=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if is_dask_collection(data) and hasattr(data, "compute"):
            data = data.compute()
        arr_np, eff_nodata = _coerce_categorical_array(data, nodata)
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], self._rs_plan.n_cells))
            lead_shape = arr_np.shape[:n_lead]
        else:
            sdim = len(self.grid_shape)
            lead_shape = arr_np.shape[: arr_np.ndim - sdim]
        parallel = bool(get_options()["parallel"])
        nested = self._rs_plan.value_counts(
            arr_np, nodata=eff_nodata, normalize=normalize, min_valid_frac=mvf, parallel=parallel
        )
        n_reg = len(self._numbers)
        obj_arr = _nested_dicts_to_obj_array(nested, lead_shape, n_reg)
        if drop:
            keep_indices = [r for r in range(n_reg) if any(bool(d) for d in obj_arr[..., r].flat)]
            obj_arr = obj_arr[..., keep_indices]
        return obj_arr

    def _wrap_majority_da(
        self,
        da: Any,
        *,
        nodata: int | None,
        drop: bool,
        mvf: float | None,
        index_coords: bool,
        include_metadata: bool | Sequence[str],
    ) -> Any:
        if is_dask_collection(da):
            da = da.compute()
        da_ordered, lead_dims = self._order_xarray_for_plan(da)
        arr_np, eff_nodata = _coerce_categorical_array(da_ordered.data, nodata)
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], self._rs_plan.n_cells))
        parallel = bool(get_options()["parallel"])
        out = self._rs_plan.majority(arr_np, nodata=eff_nodata, min_valid_frac=mvf, parallel=parallel)
        return _finalize_drop_and_wrap(
            self,
            out,
            kind="majority",
            drop=drop,
            is_xr=True,
            da_ordered=da_ordered,
            lead_dims=lead_dims,
            orig_data=da,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def majority(
        self,
        data: Any,
        *,
        nodata: int | None = None,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
    ) -> Any:
        """Compute weighted categorical majority class per region (``NaN`` where empty)."""
        mvf = _validate_min_valid_frac(min_valid_frac)
        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _require_xarray()
                out_vars: dict[Any, Any] = {}
                reduced_any = False
                sdim = len(self.grid_shape)
                for vname, da in data.data_vars.items():
                    matches_dims = all(d in da.dims for d in self._grid.dims)
                    matches_tail = (
                        not self._grid.is_xarray
                        and da.ndim >= sdim
                        and tuple(da.shape[-sdim:]) == self.grid_shape
                    )
                    if matches_dims or matches_tail:
                        out_vars[vname] = self._wrap_majority_da(
                            da,
                            nodata=nodata,
                            drop=drop,
                            mvf=mvf,
                            index_coords=False,
                            include_metadata=include_metadata,
                        )
                        reduced_any = True
                    else:
                        out_vars[vname] = da
                if not reduced_any and len(data.data_vars) > 0:
                    raise ValueError(f"No variables in Dataset contain plan spatial dims {self._grid.dims}")
                ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                return set_region_indexes(ds_out) if index_coords else ds_out
            return self._wrap_majority_da(
                data,
                nodata=nodata,
                drop=drop,
                mvf=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if is_dask_collection(data) and hasattr(data, "compute"):
            data = data.compute()
        arr_np, eff_nodata = _coerce_categorical_array(data, nodata)
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], self._rs_plan.n_cells))
        parallel = bool(get_options()["parallel"])
        out = self._rs_plan.majority(arr_np, nodata=eff_nodata, min_valid_frac=mvf, parallel=parallel)
        return _finalize_drop_and_wrap(self, out, kind="majority", drop=drop, is_xr=False)

    def __repr__(self) -> str:
        return (
            f"<regionmaskx.ReductionPlan kind={self.grid_kind!r} "
            f"grid_shape={self.grid_shape} regions={self.n_regions} nnz={self.nnz}>"
        )


class _OneRegion:
    """Lightweight view of a single region within a :class:`Regions` collection."""

    __slots__ = ("_parent", "_idx", "_regions_cache")

    def __init__(self, parent: Regions, idx: int) -> None:
        self._parent = parent
        self._idx = idx
        self._regions_cache: Regions | None = None

    @property
    def number(self) -> int:
        return self._parent._numbers[self._idx]

    @property
    def name(self) -> str:
        return self._parent._names[self._idx]

    @property
    def abbrev(self) -> str:
        return self._parent._abbrevs[self._idx]

    @property
    def iso_a3(self) -> str | None:
        return self._parent._iso_a3s[self._idx]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self._parent._prepared.bboxes[self._idx]

    @property
    def centroid(self) -> tuple[float, float]:
        return self._parent._prepared.centroids[self._idx]

    @property
    def ring_coords(self) -> list[list[tuple[list[float], list[float]]]]:
        return self._parent._prepared.ring_coords(self._idx)

    @property
    def polygon(self) -> Any:
        return self._parent.polygons[self._idx]

    @property
    def coords(self) -> NDArray[np.float64]:
        parts = self.ring_coords
        if not parts or not parts[0]:
            return np.empty((0, 2), dtype=np.float64)
        lons, lats = parts[0][0]
        return np.column_stack((lons, lats))

    def to_regions(self) -> Regions:
        if self._regions_cache is None:
            self._regions_cache = self._parent._subset_by_indices([self._idx])
        return self._regions_cache

    def mask(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        method: str | None = None,
        wrap_lon: bool | int | None = None,
        flag: str | None = "abbrevs",
        use_cf: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Create a 2D mask for this single region."""
        return self.to_regions().mask(
            lon_or_obj,
            lat,
            method=method,
            wrap_lon=wrap_lon,
            flag=flag,
            use_cf=use_cf,
            **kwargs,
        )

    def mask_3D(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        drop: bool = True,
        method: str | None = None,
        wrap_lon: bool | int | None = None,
        use_cf: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Create a 3D ``(region, ...)`` boolean mask for this single region."""
        return self.to_regions().mask_3D(
            lon_or_obj,
            lat,
            drop=drop,
            method=method,
            wrap_lon=wrap_lon,
            use_cf=use_cf,
            **kwargs,
        )

    def mask_3D_frac(
        self,
        lon_or_obj: Any = None,
        lat: Any = None,
        *,
        wrap_lon: bool | int | None = None,
        use_cf: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Compute analytical cell-polygon fractional overlap for this single region."""
        return self.to_regions().mask_3D_frac(lon_or_obj, lat, wrap_lon=wrap_lon, use_cf=use_cf, **kwargs)

    def mask_3D_frac_approx(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        drop: bool = True,
        wrap_lon: bool | int | None = None,
        use_cf: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Drop-in alias using exact analytical ``mask_3D_frac`` for this single region."""
        return self.to_regions().mask_3D_frac_approx(
            lon_or_obj, lat, drop=drop, wrap_lon=wrap_lon, use_cf=use_cf, **kwargs
        )

    def compile_reducer(self, lon_or_obj: Any, lat: Any = None, **kwargs: Any) -> ReductionPlan:
        """Compile a reusable :class:`ReductionPlan` for this single region."""
        return self.to_regions().compile_reducer(lon_or_obj, lat, **kwargs)

    def regional_mean(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe weighted regional mean for this single region."""
        return self.to_regions().regional_mean(data, lon, lat, **kwargs)

    def regional_sum(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe weighted regional sum for this single region."""
        return self.to_regions().regional_sum(data, lon, lat, **kwargs)

    def regional_count(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Count valid (non-NaN) grid cells for this single region."""
        return self.to_regions().regional_count(data, lon, lat, **kwargs)

    def regional_std(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional standard deviation for this single region."""
        return self.to_regions().regional_std(data, lon, lat, **kwargs)

    def regional_var(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional variance for this single region."""
        return self.to_regions().regional_var(data, lon, lat, **kwargs)

    def regional_min(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional minimum for this single region."""
        return self.to_regions().regional_min(data, lon, lat, **kwargs)

    def regional_max(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional maximum for this single region."""
        return self.to_regions().regional_max(data, lon, lat, **kwargs)

    def regional_quantile(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional quantile for this single region."""
        return self.to_regions().regional_quantile(data, lon, lat, **kwargs)

    def regional_skew(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional sample skewness for this single region."""
        return self.to_regions().regional_skew(data, lon, lat, **kwargs)

    def regional_kurtosis(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional excess kurtosis for this single region."""
        return self.to_regions().regional_kurtosis(data, lon, lat, **kwargs)

    def regional_argmin(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute per-region minimum value and spatial location for this single region."""
        return self.to_regions().regional_argmin(data, lon, lat, **kwargs)

    def regional_argmax(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute per-region maximum value and spatial location for this single region."""
        return self.to_regions().regional_argmax(data, lon, lat, **kwargs)

    def regional_area_km2(
        self, data_or_lon: Any = None, lon_or_lat: Any = None, lat: Any = None, **kwargs: Any
    ) -> Any:
        """Compute exact spherical area in ``km^2`` for this single region."""
        return self.to_regions().regional_area_km2(data_or_lon, lon_or_lat, lat, **kwargs)

    def mask_points(self, lon: Any, lat: Any = None, **kwargs: Any) -> Any:
        """Classify point coordinates against this single region."""
        return self.to_regions().mask_points(lon, lat, **kwargs)

    def nearest_region(self, lon: Any, lat: Any = None, **kwargs: Any) -> Any:
        """Snap point coordinates to this single region within ``max_distance_km``."""
        return self.to_regions().nearest_region(lon, lat, **kwargs)

    def assign_regions(self, table: Any, **kwargs: Any) -> Any:
        """Assign this single region label onto a DataFrame, Arrow Table, or mapping."""
        return self.to_regions().assign_regions(table, **kwargs)

    def regional_stats(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute multiple fused statistics in a single spatial pass for this single region."""
        return self.to_regions().regional_stats(data, lon, lat, **kwargs)

    def regional_value_counts(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute weighted categorical value counts for this single region."""
        return self.to_regions().regional_value_counts(data, lon, lat, **kwargs)

    def regional_majority(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute weighted categorical majority class for this single region."""
        return self.to_regions().regional_majority(data, lon, lat, **kwargs)

    def groupby(self, data: Any, lon: Any = None, lat: Any = None, **kwargs: Any) -> RegionGroupBy:
        """Return a fused :class:`RegionGroupBy` view for this single region."""
        return self.to_regions().groupby(data, lon, lat, **kwargs)

    def plot(
        self,
        projection: Any = None,
        *,
        ax: Any = None,
        add_label: bool = True,
        label: str = "number",
        add_coastlines: bool = True,
        add_ocean: bool = False,
        line_kws: dict[str, Any] | None = None,
        text_kws: dict[str, Any] | None = None,
        resolution: str = "110m",
        add_land: bool = False,
        coastline_kws: dict[str, Any] | None = None,
        ocean_kws: dict[str, Any] | None = None,
        land_kws: dict[str, Any] | None = None,
        label_multipolygon: str = "largest",
        tolerance: str | float | None = "auto",
        transform: Any = None,
        label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
        proj: Any = None,
    ) -> Any:
        """Plot this single region on a Cartopy GeoAxes."""
        return self.to_regions().plot(
            projection=projection,
            ax=ax,
            add_label=add_label,
            label=label,
            add_coastlines=add_coastlines,
            add_ocean=add_ocean,
            line_kws=line_kws,
            text_kws=text_kws,
            resolution=resolution,
            add_land=add_land,
            coastline_kws=coastline_kws,
            ocean_kws=ocean_kws,
            land_kws=land_kws,
            label_multipolygon=label_multipolygon,
            tolerance=tolerance,
            transform=transform,
            label_offset=label_offset,
            proj=proj,
        )

    def plot_regions(
        self,
        ax: Any = None,
        *,
        add_label: bool = True,
        label: str = "number",
        line_kws: dict[str, Any] | None = None,
        text_kws: dict[str, Any] | None = None,
        label_multipolygon: str = "largest",
        tolerance: str | float | None = "auto",
        transform: Any = None,
        label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
    ) -> Any:
        """Plot this single region on a Matplotlib Axes or Cartopy GeoAxes."""
        return self.to_regions().plot_regions(
            ax=ax,
            add_label=add_label,
            label=label,
            line_kws=line_kws,
            text_kws=text_kws,
            label_multipolygon=label_multipolygon,
            tolerance=tolerance,
            transform=transform,
            label_offset=label_offset,
        )

    def __add__(self, other: Regions | _OneRegion) -> Regions:
        rhs = other.to_regions() if isinstance(other, _OneRegion) else other
        return self.to_regions().union(rhs)

    def __repr__(self) -> str:
        return f"<regionmaskx._OneRegion {self.number}: {self.name} ({self.abbrev}) bounds={self.bounds}>"

    def _repr_html_(self) -> str:
        from .._repr import format_bounds, render_html_card

        cx, cy = self.centroid
        fields: list[tuple[str, Any]] = [
            ("number", self.number),
            ("abbrev", self.abbrev),
            ("name", self.name),
            ("bounds", format_bounds(self.bounds)),
            ("centroid", f"({cx:.4g}, {cy:.4g})"),
        ]
        if self.iso_a3 is not None:
            fields.append(("iso_a3", self.iso_a3))
        if self._parent._crs is not None:
            fields.append(("crs", self._parent._crs))
        return render_html_card(
            "regionmaskx._OneRegion",
            subtitle=f"{self.name} ({self.abbrev})",
            badges=[f"#{self.number}", self._parent._name],
            fields=fields,
        )


class RegionGroupBy:
    """High-speed fused replacement for ``ds.groupby(regions.mask(ds))``."""

    __slots__ = (
        "_regions",
        "_data",
        "_lon",
        "_lat",
        "_kwargs",
        "_drop",
        "_min_valid_frac",
        "_plan",
    )

    def __init__(
        self,
        regions: Regions,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        weights: Any = None,
        lon_b: Any = None,
        lat_b: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> None:
        self._regions = regions
        self._data = data
        self._lon = lon
        self._lat = lat
        self._drop = bool(drop)
        self._min_valid_frac = _validate_min_valid_frac(min_valid_frac)
        self._kwargs = {
            "weights": weights,
            "lon_b": lon_b,
            "lat_b": lat_b,
            "fractional": fractional,
            "area_mode": area_mode,
            "edge_rule": edge_rule,
            "wrap_lon": wrap_lon,
            "overlap": overlap,
            "use_cf": use_cf,
            "unstructured": unstructured,
            "index_coords": index_coords,
            "include_metadata": include_metadata,
            "grid_crs": grid_crs,
        }
        self._plan: ReductionPlan | None = None

    @property
    def regions(self) -> Regions:
        return self._regions

    def __len__(self) -> int:
        return len(self._regions)

    def _get_or_compile_plan(self) -> ReductionPlan | None:
        if self._plan is not None:
            return self._plan
        # Only cache a ReductionPlan on non-Dataset, non-multi-chunk-Dask inputs.
        if is_xarray_object(self._data) and hasattr(self._data, "data_vars"):
            return None
        if is_dask_collection(self._data) and self._kwargs["weights"] is not None:
            w_raw = _unwrap_array_data(self._kwargs["weights"])
            if is_dask_collection(w_raw):
                return None
        if self._lon is None and self._lat is None and not is_xarray_object(self._data):
            raise TypeError("lon and lat are required when grouping a NumPy array")
        grid_src = self._data if (self._lon is None and self._lat is None) else self._lon
        plan = self._regions.compile_reducer(
            grid_src,
            self._lat,
            lon_b=self._kwargs["lon_b"],
            lat_b=self._kwargs["lat_b"],
            weights=self._kwargs["weights"],
            fractional=self._kwargs["fractional"],
            area_mode=self._kwargs["area_mode"],
            edge_rule=self._kwargs["edge_rule"],
            wrap_lon=self._kwargs["wrap_lon"],
            overlap=self._kwargs["overlap"],
            use_cf=self._kwargs["use_cf"],
            unstructured=self._kwargs["unstructured"],
            grid_crs=self._kwargs["grid_crs"],
        )
        self._plan = plan
        return plan

    def _resolve_flags(self, drop: bool | None, min_valid_frac: float | None) -> tuple[bool, float | None]:
        eff_drop = self._drop if drop is None else bool(drop)
        eff_mvf = self._min_valid_frac if min_valid_frac is None else _validate_min_valid_frac(min_valid_frac)
        return eff_drop, eff_mvf

    def _apply_single(
        self,
        kind: str,
        *,
        ddof: int = 0,
        q: float | None = None,
        drop: bool | None = None,
        min_valid_frac: float | None = None,
    ) -> Any:
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        plan = self._get_or_compile_plan()
        if plan is not None:
            return plan._reduce(
                self._data,
                kind=kind,
                drop=eff_drop,
                ddof=ddof,
                q=q,
                min_valid_frac=eff_mvf,
                index_coords=self._kwargs["index_coords"],
                include_metadata=self._kwargs["include_metadata"],
            )
        return self._regions._reduce(
            self._data,
            lon=self._lon,
            lat=self._lat,
            kind=kind,
            ddof=ddof,
            q=q,
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            **self._kwargs,
        )

    def mean(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("mean", drop=drop, min_valid_frac=min_valid_frac)

    def sum(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("sum", drop=drop, min_valid_frac=min_valid_frac)

    def count(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("count", drop=drop, min_valid_frac=min_valid_frac)

    def std(self, ddof: int = 0, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("std", ddof=ddof, drop=drop, min_valid_frac=min_valid_frac)

    def var(self, ddof: int = 0, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("var", ddof=ddof, drop=drop, min_valid_frac=min_valid_frac)

    def min(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("min", drop=drop, min_valid_frac=min_valid_frac)

    def max(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("max", drop=drop, min_valid_frac=min_valid_frac)

    def quantile(
        self, q: float = 0.5, *, drop: bool | None = None, min_valid_frac: float | None = None
    ) -> Any:
        return self._apply_single("quantile", q=float(q), drop=drop, min_valid_frac=min_valid_frac)

    def median(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("quantile", q=0.5, drop=drop, min_valid_frac=min_valid_frac)

    def skew(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("skew", drop=drop, min_valid_frac=min_valid_frac)

    def kurtosis(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        return self._apply_single("kurtosis", drop=drop, min_valid_frac=min_valid_frac)

    def argmin(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        plan = self._get_or_compile_plan()
        if plan is not None:
            return plan.argmin(
                self._data,
                drop=eff_drop,
                min_valid_frac=eff_mvf,
                index_coords=self._kwargs["index_coords"],
                include_metadata=self._kwargs["include_metadata"],
            )
        return self._regions.regional_argmin(
            self._data,
            lon=self._lon,
            lat=self._lat,
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            lon_b=self._kwargs["lon_b"],
            lat_b=self._kwargs["lat_b"],
            edge_rule=self._kwargs["edge_rule"],
            wrap_lon=self._kwargs["wrap_lon"],
            overlap=self._kwargs["overlap"],
            use_cf=self._kwargs["use_cf"],
            unstructured=self._kwargs["unstructured"],
            index_coords=self._kwargs["index_coords"],
            include_metadata=self._kwargs["include_metadata"],
            grid_crs=self._kwargs["grid_crs"],
        )

    def argmax(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        plan = self._get_or_compile_plan()
        if plan is not None:
            return plan.argmax(
                self._data,
                drop=eff_drop,
                min_valid_frac=eff_mvf,
                index_coords=self._kwargs["index_coords"],
                include_metadata=self._kwargs["include_metadata"],
            )
        return self._regions.regional_argmax(
            self._data,
            lon=self._lon,
            lat=self._lat,
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            lon_b=self._kwargs["lon_b"],
            lat_b=self._kwargs["lat_b"],
            edge_rule=self._kwargs["edge_rule"],
            wrap_lon=self._kwargs["wrap_lon"],
            overlap=self._kwargs["overlap"],
            use_cf=self._kwargs["use_cf"],
            unstructured=self._kwargs["unstructured"],
            index_coords=self._kwargs["index_coords"],
            include_metadata=self._kwargs["include_metadata"],
            grid_crs=self._kwargs["grid_crs"],
        )

    def area_km2(self, *, drop: bool | None = None, min_valid_frac: float | None = None) -> Any:
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        return self._regions.regional_area_km2(
            self._data,
            lon=self._lon,
            lat=self._lat,
            lon_b=self._kwargs["lon_b"],
            lat_b=self._kwargs["lat_b"],
            fractional=self._kwargs["fractional"],
            area_mode=self._kwargs["area_mode"],
            edge_rule=self._kwargs["edge_rule"],
            wrap_lon=self._kwargs["wrap_lon"],
            overlap=self._kwargs["overlap"],
            use_cf=self._kwargs["use_cf"],
            unstructured=self._kwargs["unstructured"],
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            index_coords=self._kwargs["index_coords"],
            include_metadata=self._kwargs["include_metadata"],
            grid_crs=self._kwargs["grid_crs"],
        )

    def value_counts(
        self,
        *,
        nodata: int | None = None,
        normalize: bool = False,
        drop: bool | None = None,
        min_valid_frac: float | None = None,
    ) -> Any:
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        return self._regions.regional_value_counts(
            self._data,
            lon=self._lon,
            lat=self._lat,
            nodata=nodata,
            normalize=normalize,
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            **self._kwargs,
        )

    def majority(
        self,
        *,
        nodata: int | None = None,
        drop: bool | None = None,
        min_valid_frac: float | None = None,
    ) -> Any:
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        return self._regions.regional_majority(
            self._data,
            lon=self._lon,
            lat=self._lat,
            nodata=nodata,
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            **self._kwargs,
        )

    def agg(
        self,
        stats: str | Sequence[str | tuple[str, float | int]] = ("mean", "std", "count"),
        *,
        ddof: int = 0,
        drop: bool | None = None,
        min_valid_frac: float | None = None,
    ) -> Any:
        """Compute one or multiple statistics in a single fused spatial pass."""
        eff_drop, eff_mvf = self._resolve_flags(drop, min_valid_frac)
        if isinstance(stats, str):
            key = stats.strip().lower()
            if key in (
                "mean",
                "sum",
                "count",
                "min",
                "max",
                "median",
                "skew",
                "kurtosis",
                "argmin",
                "argmax",
                "area_km2",
            ):
                return getattr(self, key)(drop=eff_drop, min_valid_frac=eff_mvf)
            if key in ("std", "var"):
                return getattr(self, key)(ddof=ddof, drop=eff_drop, min_valid_frac=eff_mvf)
            ds = self.agg([stats], ddof=ddof, drop=eff_drop, min_valid_frac=eff_mvf)
            return ds[stats.strip()] if hasattr(ds, "__getitem__") and stats.strip() in ds else ds

        plan = self._get_or_compile_plan()
        if plan is not None:
            return plan.reduce_multi(
                self._data,
                stats,
                ddof=ddof,
                drop=eff_drop,
                min_valid_frac=eff_mvf,
                index_coords=self._kwargs["index_coords"],
                include_metadata=self._kwargs["include_metadata"],
            )
        return self._regions.regional_stats(
            self._data,
            lon=self._lon,
            lat=self._lat,
            stats=stats,
            ddof=ddof,
            drop=eff_drop,
            min_valid_frac=eff_mvf,
            **self._kwargs,
        )

    def __repr__(self) -> str:
        return f"<regionmaskx.RegionGroupBy regions={self._regions._name!r} n_regions={len(self._regions)}>"

    def _repr_html_(self) -> str:
        from .._repr import render_html_card

        data_type = type(self._data).__name__
        shape = getattr(self._data, "shape", None)
        dims = getattr(self._data, "dims", None)
        fields: list[tuple[str, Any]] = [
            ("regions", self._regions._name),
            ("n_regions", len(self._regions)),
            ("data_type", data_type),
        ]
        if dims is not None:
            fields.append(("dims", tuple(dims)))
        if shape is not None:
            fields.append(("shape", tuple(shape)))
        fields.append(("drop", self._drop))
        fields.append(("min_valid_frac", self._min_valid_frac))
        if self._regions._crs is not None:
            fields.append(("crs", self._regions._crs))
        return render_html_card(
            "regionmaskx.RegionGroupBy",
            subtitle=self._regions._name,
            badges=[f"{len(self._regions)} regions", data_type],
            fields=fields,
        )


def _densify_ring_coords(
    lons: NDArray[np.float64],
    lats: NDArray[np.float64],
    *,
    is_geographic: bool,
    densify_km: float | None,
    unit_conversion_factor: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    xs = np.asarray(lons, dtype=np.float64)
    ys = np.asarray(lats, dtype=np.float64)
    if xs.size < 2:
        return xs, ys
    if xs[0] != xs[-1] or ys[0] != ys[-1]:
        xs = np.append(xs, xs[0])
        ys = np.append(ys, ys[0])
    if densify_km is None or densify_km <= 0.0:
        return xs, ys

    out_x: list[float] = [float(xs[0])]
    out_y: list[float] = [float(ys[0])]
    if is_geographic:
        max_deg = max(float(densify_km) / 111.32, 1e-4)
        for i in range(xs.size - 1):
            x0, y0 = float(xs[i]), float(ys[i])
            x1, y1 = float(xs[i + 1]), float(ys[i + 1])
            if abs(x1 - x0) > 359.9 and (abs(y0) > 89.9 or abs(y1) > 89.9):
                out_x.append(x1)
                out_y.append(y1)
                continue
            dx = ((x1 - x0 + 180.0) % 360.0) - 180.0
            dy = y1 - y0
            mid_cos = math.cos(math.radians(max(-90.0, min(90.0, 0.5 * (y0 + y1)))))
            dist = math.hypot(dx * mid_cos, dy)
            if dist > max_deg:
                n_seg = min(int(math.ceil(dist / max_deg)), 512)
                for s in range(1, n_seg):
                    t = s / n_seg
                    px = ((x0 + t * dx + 180.0) % 360.0) - 180.0
                    py = y0 + t * dy
                    out_x.append(px)
                    out_y.append(py)
            out_x.append(x1)
            out_y.append(y1)
    else:
        step_src = max(float(densify_km) * 1000.0 / max(unit_conversion_factor, 1e-12), 1e-6)
        for i in range(xs.size - 1):
            x0, y0 = float(xs[i]), float(ys[i])
            x1, y1 = float(xs[i + 1]), float(ys[i + 1])
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist > step_src:
                n_seg = min(int(math.ceil(dist / step_src)), 512)
                for s in range(1, n_seg):
                    t = s / n_seg
                    out_x.append(x0 + t * (x1 - x0))
                    out_y.append(y0 + t * (y1 - y0))
            out_x.append(x1)
            out_y.append(y1)
    return np.asarray(out_x, dtype=np.float64), np.asarray(out_y, dtype=np.float64)


def _unpin_pole_vertices(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if xs.size < 3 or not bool(np.any(np.abs(ys) >= 89.9999)):
        return xs, ys
    if xs[0] == xs[-1] and ys[0] == ys[-1]:
        xs = xs[:-1]
        ys = ys[:-1]
    n = xs.size
    if n < 3 or bool(np.all(np.abs(ys) >= 89.9999)):
        return xs, ys
    out_x: list[float] = []
    out_y: list[float] = []
    for i in range(n):
        if abs(float(ys[i])) >= 89.9999:
            prev_x = float(xs[(i - 1) % n])
            next_x = float(xs[(i + 1) % n])
            py = 90.0 if ys[i] >= 0 else -90.0
            out_x.extend((prev_x, next_x))
            out_y.extend((py, py))
        else:
            out_x.append(float(xs[i]))
            out_y.append(float(ys[i]))
    out_x.append(out_x[0])
    out_y.append(out_y[0])
    return np.asarray(out_x, dtype=np.float64), np.asarray(out_y, dtype=np.float64)


def _unwrap_ring_lon_lat(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    xs, ys = _unpin_pole_vertices(xs, ys)
    if xs.size < 2:
        return xs, ys, 0.0
    if xs[0] != xs[-1] or ys[0] != ys[-1]:
        xs = np.append(xs, xs[0])
        ys = np.append(ys, ys[0])
    ux = np.empty_like(xs)
    ux[0] = xs[0]
    for i in range(xs.size - 1):
        raw_dx = float(xs[i + 1] - xs[i])
        if abs(abs(raw_dx) - 360.0) < 1e-6:
            step = 0.0
        else:
            step = ((raw_dx + 180.0) % 360.0) - 180.0
            if step == -180.0 and raw_dx > 0.0:
                step = 180.0
        ux[i + 1] = ux[i] + step
    sum_dlon = float(ux[-1] - ux[0])
    return ux, ys, sum_dlon


def _clip_ring_x_slab_numpy(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    x_lo: float,
    x_hi: float,
) -> NDArray[np.float64] | None:
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        return None

    def _clip_ge(ring: list[tuple[float, float]], bound: float) -> list[tuple[float, float]]:
        if len(ring) < 3:
            return []
        out: list[tuple[float, float]] = []
        px, py = ring[-1]
        pin = px >= bound
        for cx, cy in ring:
            cin = cx >= bound
            if cin:
                if not pin:
                    t = (bound - px) / (cx - px) if cx != px else 0.0
                    out.append((bound, py + t * (cy - py)))
                out.append((cx, cy))
            elif pin:
                t = (bound - px) / (cx - px) if cx != px else 0.0
                out.append((bound, py + t * (cy - py)))
            px, py, pin = cx, cy, cin
        return out

    def _clip_le(ring: list[tuple[float, float]], bound: float) -> list[tuple[float, float]]:
        if len(ring) < 3:
            return []
        out: list[tuple[float, float]] = []
        px, py = ring[-1]
        pin = px <= bound
        for cx, cy in ring:
            cin = cx <= bound
            if cin:
                if not pin:
                    t = (bound - px) / (cx - px) if cx != px else 0.0
                    out.append((bound, py + t * (cy - py)))
                out.append((cx, cy))
            elif pin:
                t = (bound - px) / (cx - px) if cx != px else 0.0
                out.append((bound, py + t * (cy - py)))
            px, py, pin = cx, cy, cin
        return out

    clipped = _clip_le(_clip_ge(pts, x_lo), x_hi)
    if len(clipped) < 3:
        return None
    clipped.append(clipped[0])
    return np.asarray(clipped, dtype=np.float64)


def _rotate_polar_ring_to_seam(
    ux: NDArray[np.float64],
    y: NDArray[np.float64],
    sum_dlon: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Snap a polar ring's 360-degree period and rotate it to start/end at ±180°."""
    ux = ux.copy()
    y = y.copy()
    period = 360.0 if sum_dlon > 0.0 else -360.0
    ux[-1] = ux[0] + period
    y[-1] = y[0]
    m = ux.size - 1
    if m < 3:
        return ux, y

    ext_x = np.concatenate((ux[:-1], ux + period))
    ext_y = np.concatenate((y[:-1], y))
    x_min = float(np.min(ux))
    x_max = float(np.max(ux))
    k_lo = math.floor((x_min - 180.0) / 360.0)
    k_hi = math.ceil((x_max - 180.0) / 360.0)

    seam_idx: int | None = None
    seam_x = 0.0
    seam_y = 0.0
    for k in range(k_lo, k_hi + 1):
        target_x = 180.0 + 360.0 * k
        for i in range(m):
            x0 = float(ux[i])
            x1 = float(ux[i + 1])
            if x0 != x1 and ((x0 <= target_x <= x1) or (x1 <= target_x <= x0)):
                t = (target_x - x0) / (x1 - x0)
                seam_idx = i
                seam_x = target_x
                seam_y = float(y[i] + t * (y[i + 1] - y[i]))
                break
        if seam_idx is not None:
            break

    if seam_idx is None:
        return ux, y

    mid_x = ext_x[seam_idx + 1 : seam_idx + 1 + m]
    mid_y = ext_y[seam_idx + 1 : seam_idx + 1 + m]
    sub_x = np.concatenate(([seam_x], mid_x, [seam_x + period]))
    sub_y = np.concatenate(([seam_y], mid_y, [seam_y]))
    target_start = -180.0 if period > 0.0 else 180.0
    shifted_x = sub_x + (target_start - seam_x)
    shifted_x[0] = target_start
    shifted_x[-1] = target_start + period
    return shifted_x, sub_y


def _fix_geo_part_antimeridian_and_polar(
    part_rings: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
) -> list[list[NDArray[np.float64]]]:
    """Normalize a transformed geographic polygon part into clean ``[-180, 180]`` Polygon(s)."""
    if not part_rings:
        return []

    unwrapped_rings: list[tuple[NDArray[np.float64], NDArray[np.float64], float]] = [
        _unwrap_ring_lon_lat(xs, ys) for xs, ys in part_rings
    ]
    ext_ux, ext_y, ext_sum = unwrapped_rings[0]
    ext_is_polar = abs(ext_sum) > 180.0

    # Fast path: single non-polar ring entirely inside [-180, 180] without antimeridian crossing.
    if (
        not ext_is_polar
        and float(np.min(ext_ux)) >= -180.0001
        and float(np.max(ext_ux)) <= 180.0001
        and all(
            abs(h_sum) <= 180.0 and float(np.min(h_ux)) >= -180.0001 and float(np.max(h_ux)) <= 180.0001
            for h_ux, _, h_sum in unwrapped_rings[1:]
        )
    ):
        return [
            [
                np.column_stack((np.clip(ux, -180.0, 180.0), np.clip(ys, -90.0, 90.0)))
                for ux, ys, _ in unwrapped_rings
            ]
        ]

    try:
        from shapely.affinity import translate
        from shapely.geometry import Polygon, box
        from shapely.ops import unary_union
        from shapely.validation import make_valid
    except ImportError:
        # Pure-NumPy fallback when shapely is not installed
        if ext_is_polar:
            ext_ux, ext_y = _rotate_polar_ring_to_seam(ext_ux, ext_y, ext_sum)
            cap_lat = 90.0 if float(np.mean(ext_y)) >= 0.0 else -90.0
            px = np.concatenate((ext_ux, [ext_ux[-1], ext_ux[0]]))
            py = np.concatenate((ext_y, [cap_lat, cap_lat]))
            k_lo = math.floor((float(np.min(px)) + 180.0) / 360.0)
            k_hi = math.ceil((float(np.max(px)) - 180.0) / 360.0)
            best_ring: NDArray[np.float64] | None = None
            best_span = -1.0
            for k in range(k_lo, k_hi + 1):
                clipped = _clip_ring_x_slab_numpy(px, py, -180.0 + 360.0 * k, 180.0 + 360.0 * k)
                if clipped is not None:
                    clipped[:, 0] -= 360.0 * k
                    span = float(np.max(clipped[:, 0]) - np.min(clipped[:, 0]))
                    if span > best_span:
                        best_span = span
                        best_ring = clipped
            if best_ring is None:
                return []
            rings_out = [best_ring]
            for h_ux, h_y, _ in unwrapped_rings[1:]:
                rings_out.append(np.column_stack((h_ux, h_y)))
            return [rings_out]

        k_lo = math.floor((float(np.min(ext_ux)) + 180.0) / 360.0)
        k_hi = math.ceil((float(np.max(ext_ux)) - 180.0) / 360.0)
        parts_out: list[list[NDArray[np.float64]]] = []
        for k in range(k_lo, k_hi + 1):
            clipped = _clip_ring_x_slab_numpy(ext_ux, ext_y, -180.0 + 360.0 * k, 180.0 + 360.0 * k)
            if clipped is not None:
                clipped[:, 0] -= 360.0 * k
                parts_out.append([clipped])
        return parts_out

    def _to_valid_polys(geom: Any) -> list[Any]:
        if geom.is_empty:
            return []
        if not geom.is_valid:
            geom = make_valid(geom)
        gtype = geom.geom_type
        if gtype == "Polygon":
            return [geom] if geom.area > 0.0 else []
        if gtype in ("MultiPolygon", "GeometryCollection"):
            out_p: list[Any] = []
            for sub in geom.geoms:
                out_p.extend(_to_valid_polys(sub))
            return out_p
        return []

    def _clip_poly_into_180(poly: Any) -> list[Any]:
        if poly.is_empty:
            return []
        minx, _, maxx, _ = poly.bounds
        k_lo = math.floor((minx + 180.0) / 360.0)
        k_hi = math.ceil((maxx - 180.0) / 360.0)
        pieces: list[Any] = []
        for k in range(k_lo, k_hi + 1):
            x_lo = -180.0 + 360.0 * k
            x_hi = 180.0 + 360.0 * k
            clipped = poly.intersection(box(x_lo, -90.0, x_hi, 90.0))
            for sub in _to_valid_polys(clipped):
                pieces.append(translate(sub, xoff=-360.0 * k) if k != 0 else sub)
        return pieces

    def _ring_to_180_polys(ux: NDArray[np.float64], y: NDArray[np.float64], sum_dlon: float) -> list[Any]:
        if abs(sum_dlon) > 180.0:
            ux, y = _rotate_polar_ring_to_seam(ux, y, sum_dlon)
            cap_lat = 90.0 if float(np.mean(y)) >= 0.0 else -90.0
            px = np.concatenate((ux, [ux[-1], ux[0]]))
            py = np.concatenate((y, [cap_lat, cap_lat]))
            poly = Polygon(np.column_stack((px, py)))
            if not poly.is_valid:
                poly = make_valid(poly)
            pieces: list[Any] = []
            for sub in _to_valid_polys(poly):
                pieces.extend(_clip_poly_into_180(sub))
            if not pieces:
                return []
            merged = unary_union(pieces) if len(pieces) > 1 else pieces[0]
            out_polys = _to_valid_polys(merged)
            if len(out_polys) > 1:
                try:
                    from shapely import set_precision

                    snapped = unary_union([set_precision(p, 1e-10) for p in pieces])
                    snapped_polys = _to_valid_polys(snapped)
                    if len(snapped_polys) == 1:
                        return snapped_polys
                except Exception:
                    pass
            return out_polys
        poly = Polygon(np.column_stack((ux, y)))
        if not poly.is_valid:
            poly = make_valid(poly)
        pieces = []
        for sub in _to_valid_polys(poly):
            pieces.extend(_clip_poly_into_180(sub))
        return pieces

    if ext_is_polar:
        ext_polys = _ring_to_180_polys(ext_ux, ext_y, ext_sum)
        if not ext_polys:
            return []
        geom_out = unary_union(ext_polys) if len(ext_polys) > 1 else ext_polys[0]
        if len(unwrapped_rings) > 1:
            hole_polys: list[Any] = []
            for h_ux, h_y, h_sum in unwrapped_rings[1:]:
                hole_polys.extend(_ring_to_180_polys(h_ux, h_y, h_sum))
            if hole_polys:
                geom_out = geom_out.difference(unary_union(hole_polys))
        final_polys = _to_valid_polys(geom_out)
    else:
        hole_coords = [np.column_stack((h_ux, h_y)) for h_ux, h_y, _ in unwrapped_rings[1:]]
        poly = Polygon(np.column_stack((ext_ux, ext_y)), hole_coords)
        if not poly.is_valid:
            poly = make_valid(poly)
        final_polys = []
        for sub in _to_valid_polys(poly):
            final_polys.extend(_clip_poly_into_180(sub))

    result: list[list[NDArray[np.float64]]] = []
    for p in final_polys:
        ext_arr = np.asarray(p.exterior.coords, dtype=np.float64)[:, :2]
        ext_arr[:, 0] = np.clip(ext_arr[:, 0], -180.0, 180.0)
        ext_arr[:, 1] = np.clip(ext_arr[:, 1], -90.0, 90.0)
        rings_list = [ext_arr]
        for interior in p.interiors:
            h_arr = np.asarray(interior.coords, dtype=np.float64)[:, :2]
            h_arr[:, 0] = np.clip(h_arr[:, 0], -180.0, 180.0)
            h_arr[:, 1] = np.clip(h_arr[:, 1], -90.0, 90.0)
            rings_list.append(h_arr)
        result.append(rings_list)
    return result


class Regions:
    """High-speed, low-memory pure-Rust region collection compatible with ``regionmask.Regions``."""

    __slots__ = (
        "_prepared",
        "_numbers",
        "_names",
        "_abbrevs",
        "_iso_a3s",
        "_name",
        "_source",
        "_overlap",
        "_crs",
        "_metadata",
        "_key_index",
        "_ambiguous_keys",
        "_polygons_cache",
        "_bounds_global_cache",
        "_clip_path_cache",
    )

    def __init__(
        self,
        outlines: Sequence[Any] | _rs.PreparedRegions,
        numbers: Sequence[int] | None = None,
        names: Sequence[str] | None = None,
        abbrevs: Sequence[str] | None = None,
        name: str = "unnamed",
        source: str | None = None,
        overlap: bool | None = None,
        *,
        crs: str | None = "EPSG:4326",
        iso_a3s: Sequence[str | None] | None = None,
        metadata: dict[str, list[Any]] | None = None,
        gcj02: bool = False,
    ) -> None:
        if isinstance(outlines, _rs.PreparedRegions):
            prepared = outlines
            n_reg = len(prepared)
            num_list = list(numbers) if numbers is not None else prepared.numbers
            name_list = list(names) if names is not None else prepared.names
            abbrev_list = list(abbrevs) if abbrevs is not None else prepared.abbrevs
            iso_list = list(iso_a3s) if iso_a3s is not None else prepared.iso_a3s
        else:
            outlines_list = list(outlines)
            n_reg = len(outlines_list)
            if n_reg == 0:
                raise ValueError("Regions requires at least one outline")
            num_list = list(range(n_reg)) if numbers is None else [int(x) for x in numbers]
            name_list = [f"Region{n}" for n in num_list] if names is None else [str(x) for x in names]
            abbrev_list = [f"r{n}" for n in num_list] if abbrevs is None else [str(x) for x in abbrevs]
            iso_list = [None] * n_reg if iso_a3s is None else list(iso_a3s)

            if len(num_list) != n_reg or len(name_list) != n_reg or len(abbrev_list) != n_reg:
                raise ValueError("outlines, numbers, names, and abbrevs must have the same length")
            if len(set(num_list)) != n_reg:
                raise ValueError("region numbers must be unique")

            prepared = _rs.PreparedRegions.from_geo_interfaces(
                outlines_list,
                num_list,
                name_list,
                abbrev_list,
                iso_list,
                gcj02=gcj02,
            )

        self._prepared = prepared
        self._numbers = num_list
        self._names = name_list
        self._abbrevs = abbrev_list
        self._iso_a3s = iso_list
        self._name = str(name)
        self._source = source
        self._overlap = overlap
        self._crs = crs
        self._metadata = {k: list(v) for k, v in (metadata or {}).items()}
        self._key_index, self._ambiguous_keys = _build_key_indices(
            self._numbers, self._names, self._abbrevs, self._iso_a3s
        )
        self._polygons_cache: list[Any] | None = None
        self._bounds_global_cache: tuple[float, float, float, float] | None = None
        self._clip_path_cache: dict[Any, Any] | None = None

    # ------------------------------------------------------------------
    # Properties & Metadata
    # ------------------------------------------------------------------

    @property
    def prepared(self) -> _rs.PreparedRegions:
        return self._prepared

    @property
    def numbers(self) -> list[int]:
        return list(self._numbers)

    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    def abbrevs(self) -> list[str]:
        return list(self._abbrevs)

    @property
    def region_ids(self) -> dict[int | str, int]:
        """Mapping from unambiguous region keys (number, abbrev, name, iso_a3) to region numbers."""
        return {k: self._numbers[idx] for k, idx in self._key_index.items()}

    @property
    def iso_a3s(self) -> list[str | None]:
        return list(self._iso_a3s)

    @property
    def name(self) -> str:
        return self._name

    @property
    def source(self) -> str | None:
        return self._source

    @property
    def overlap(self) -> bool:
        if self._overlap is None:
            self._overlap = bool(self._prepared.has_overlap())
        return self._overlap

    @overlap.setter
    def overlap(self, value: bool | None) -> None:
        self._overlap = None if value is None else bool(value)

    @property
    def crs(self) -> str | None:
        return self._crs

    @property
    def metadata(self) -> dict[str, list[Any]]:
        return {k: list(v) for k, v in self._metadata.items()}

    @property
    def bounds(self) -> list[tuple[float, float, float, float]]:
        return self._prepared.bboxes

    @property
    def bounds_global(self) -> tuple[float, float, float, float]:
        if self._bounds_global_cache is None:
            bboxes = self._prepared.bboxes
            self._bounds_global_cache = (
                min(b[0] for b in bboxes),
                min(b[1] for b in bboxes),
                max(b[2] for b in bboxes),
                max(b[3] for b in bboxes),
            )
        return self._bounds_global_cache

    @property
    def centroids(self) -> list[tuple[float, float]]:
        return self._prepared.centroids

    @property
    def lon_180(self) -> bool:
        b = self.bounds_global
        return b[0] < 0.0

    @property
    def lon_360(self) -> bool:
        b = self.bounds_global
        return b[2] > 180.0

    @property
    def polygons(self) -> list[Any]:
        """Lazily construct Shapely Polygon/MultiPolygon objects for all regions."""
        if self._polygons_cache is None:
            shapely_geom = import_optional_dependency("shapely.geometry", feature="Regions.polygons")
            MultiPolygon = shapely_geom.MultiPolygon
            Polygon = shapely_geom.Polygon

            polys: list[Any] = []
            for idx in range(len(self)):
                parts = self._prepared.ring_coords(idx)
                built_parts = []
                for part_rings in parts:
                    ext_lons, ext_lats = part_rings[0]
                    shell = list(zip(ext_lons, ext_lats))
                    holes = [list(zip(hl, ha)) for hl, ha in part_rings[1:]]
                    built_parts.append(Polygon(shell, holes))
                if len(built_parts) == 1:
                    polys.append(built_parts[0])
                else:
                    polys.append(MultiPolygon(built_parts))
            self._polygons_cache = polys
        return list(self._polygons_cache)

    @property
    def coords(self) -> list[NDArray[np.float64]]:
        return [cast(_OneRegion, self[i]).coords for i in self._numbers]

    def __len__(self) -> int:
        return len(self._numbers)

    def __iter__(self) -> Iterator[_OneRegion]:
        for idx in range(len(self)):
            yield _OneRegion(self, idx)

    def __contains__(self, key: Any) -> bool:
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return int(key) in self._key_index
        if isinstance(key, str):
            if key in self._key_index:
                return True
            if key in self._ambiguous_keys:
                return False
            return key.lower() in self._key_index
        try:
            self.map_keys(key)
            return True
        except KeyError:
            return False

    # ------------------------------------------------------------------
    # O(1) Lookup, Subsetting & Union
    # ------------------------------------------------------------------

    def _resolve_single_key(self, key: int | np.integer | str) -> int:
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            idx = self._key_index.get(int(key))
            if idx is not None:
                return idx
            raise KeyError(_format_unknown_number_error(int(key), self._name, self._numbers))
        if isinstance(key, str):
            idx = self._key_index.get(key)
            if idx is not None:
                return idx
            amb = self._ambiguous_keys.get(key)
            if amb is not None:
                raise KeyError(
                    _format_disambiguation_error(
                        key, amb, self._numbers, self._abbrevs, self._names, self._iso_a3s
                    )
                )
            low = key.lower()
            idx = self._key_index.get(low)
            if idx is not None:
                return idx
            amb = self._ambiguous_keys.get(low)
            if amb is not None:
                raise KeyError(
                    _format_disambiguation_error(
                        key, amb, self._numbers, self._abbrevs, self._names, self._iso_a3s
                    )
                )
            raise KeyError(
                _format_unknown_key_error(key, self._name, self._abbrevs, self._names, self._iso_a3s)
            )
        raise TypeError(f"Region key must be int, str, slice, or sequence; got {type(key).__name__}")

    def map_keys(self, key: int | str | Iterable[int | str]) -> int | list[int]:
        """Map a single key or sequence of keys (number, abbrev, name, iso_a3) to region number(s)."""
        if isinstance(key, (int, np.integer, str)) and not isinstance(key, bool):
            idx = self._resolve_single_key(key)
            return self._numbers[idx]
        if isinstance(key, Iterable):
            return [self._numbers[self._resolve_single_key(k)] for k in key]
        raise TypeError(f"Unsupported key type {type(key).__name__}")

    def _subset_by_indices(self, indices: list[int]) -> Regions:
        if not indices:
            raise ValueError("Cannot create an empty subset of Regions")
        sub_prep = self._prepared.subset(indices)
        sub_meta = {
            col: [vals[i] for i in indices] for col, vals in self._metadata.items() if len(vals) == len(self)
        }
        sub_overlap: bool | None = False if len(indices) <= 1 else (False if self._overlap is False else None)
        return Regions(
            sub_prep,
            numbers=[self._numbers[i] for i in indices],
            names=[self._names[i] for i in indices],
            abbrevs=[self._abbrevs[i] for i in indices],
            name=self._name,
            source=self._source,
            overlap=sub_overlap,
            crs=self._crs,
            iso_a3s=[self._iso_a3s[i] for i in indices],
            metadata=sub_meta,
        )

    def subset(self, keys: Iterable[int | str]) -> Regions:
        """Return a new :class:`Regions` containing only the selected keys."""
        indices = [self._resolve_single_key(k) for k in keys]
        return self._subset_by_indices(indices)

    def __getitem__(self, key: int | np.integer | str | slice | Iterable[int | str]) -> _OneRegion | Regions:
        if isinstance(key, slice):
            indices = list(range(*key.indices(len(self))))
            return self._subset_by_indices(indices)
        if isinstance(key, (int, np.integer, str)) and not isinstance(key, bool):
            idx = self._resolve_single_key(key)
            return _OneRegion(self, idx)
        if isinstance(key, Iterable):
            items = list(key)
            if items and all(isinstance(x, (bool, np.bool_)) for x in items):
                if len(items) != len(self):
                    raise IndexError(f"Boolean mask length {len(items)} != region count {len(self)}")
                indices = [i for i, keep in enumerate(items) if keep]
            else:
                indices = [self._resolve_single_key(k) for k in items]
            return self._subset_by_indices(indices)
        raise TypeError(f"Invalid subscript type {type(key).__name__}")

    def union(self, other: Regions | _OneRegion) -> Regions:
        """Combine ``self`` and ``other`` into a single :class:`Regions` (also available via ``+``)."""
        rhs = other.to_regions() if isinstance(other, _OneRegion) else other
        if not isinstance(rhs, Regions):
            raise TypeError(f"Cannot union Regions with {type(other).__name__}")

        used = set(self._numbers)
        rhs_nums: list[int] = []
        next_num = (max(used) + 1) if used else 0
        for n in rhs._numbers:
            if n not in used:
                rhs_nums.append(n)
                used.add(n)
            else:
                while next_num in used:
                    next_num += 1
                rhs_nums.append(next_num)
                used.add(next_num)
                next_num += 1

        merged_numbers = self._numbers + rhs_nums
        merged_prep = self._prepared.union(rhs._prepared, merged_numbers)

        all_cols = set(self._metadata) | set(rhs._metadata)
        merged_meta: dict[str, list[Any]] = {}
        for col in all_cols:
            lhs_vals = self._metadata.get(col, [None] * len(self))
            rhs_vals = rhs._metadata.get(col, [None] * len(rhs))
            merged_meta[col] = list(lhs_vals) + list(rhs_vals)

        return Regions(
            merged_prep,
            numbers=merged_numbers,
            names=self._names + rhs._names,
            abbrevs=self._abbrevs + rhs._abbrevs,
            name=f"{self._name}+{rhs._name}",
            source=self._source or rhs._source,
            overlap=True if (self._overlap or rhs._overlap) else None,
            crs=self._crs or rhs._crs,
            iso_a3s=self._iso_a3s + rhs._iso_a3s,
            metadata=merged_meta,
        )

    def __add__(self, other: Regions | _OneRegion) -> Regions:
        return self.union(other)

    def _merge_indices_into_prepared(
        self,
        groups: list[list[int]],
        numbers: list[int] | None = None,
        names: list[str] | None = None,
        abbrevs: list[str] | None = None,
        iso_a3s: list[str | None] | None = None,
    ) -> _rs.PreparedRegions:
        """Merge each group of region indices into a dissolved PreparedRegions."""
        n_grp = len(groups)
        out_nums = list(range(n_grp)) if numbers is None else [int(v) for v in numbers]
        out_names = [f"Group{k}" for k in range(n_grp)] if names is None else [str(v) for v in names]
        out_abbrevs = [f"g{k}" for k in range(n_grp)] if abbrevs is None else [str(v) for v in abbrevs]
        out_isos = [None] * n_grp if iso_a3s is None else list(iso_a3s)
        try:
            from shapely.ops import unary_union

            wkbs = [unary_union([self.polygons[i] for i in idxs]).wkb for idxs in groups]
            return _rs.PreparedRegions.from_wkb(
                wkbs,
                out_nums,
                out_names,
                out_abbrevs,
                out_isos,
            )
        except ImportError:
            geoms = []
            for idxs in groups:
                polys = []
                for idx in idxs:
                    for part in self._prepared.ring_coords(idx):
                        rings = []
                        for lons, lats in part:
                            ring = [[float(lo), float(la)] for lo, la in zip(lons, lats)]
                            if ring and ring[0] != ring[-1]:
                                ring.append(list(ring[0]))
                            rings.append(ring)
                        if rings:
                            polys.append(rings)
                geoms.append({"type": "MultiPolygon", "coordinates": polys})
            return _rs.PreparedRegions.from_geo_interfaces(
                geoms,
                out_nums,
                out_names,
                out_abbrevs,
                out_isos,
            )

    def merge(
        self,
        keys: int | str | Iterable[int | str],
        *,
        number: int | None = None,
        name: str | None = None,
        abbrev: str | None = None,
        iso_a3: str | None = None,
    ) -> Regions:
        """Merge selected regions into a single dissolved :class:`Regions` object."""
        if isinstance(keys, (int, np.integer, str)) and not isinstance(keys, bool):
            key_list: list[int | str] = [int(keys) if isinstance(keys, np.integer) else keys]
        else:
            key_list = list(cast(Iterable[int | str], keys))
        if not key_list:
            raise ValueError("merge keys must not be empty")
        indices = list(dict.fromkeys(self._resolve_single_key(k) for k in key_list))
        num_val = self._numbers[indices[0]] if number is None else int(number)
        if abbrev is None:
            abbrev_val = (
                "+".join(self._abbrevs[i] for i in indices) if len(indices) <= 4 else f"merged_{len(indices)}"
            )
        else:
            abbrev_val = str(abbrev)
        if name is None:
            name_val = (
                ", ".join(self._names[i] for i in indices)
                if len(indices) <= 4
                else f"Merged ({len(indices)} regions)"
            )
        else:
            name_val = str(name)
        prep = self._merge_indices_into_prepared(
            [indices],
            numbers=[num_val],
            names=[name_val],
            abbrevs=[abbrev_val],
            iso_a3s=[iso_a3],
        )
        return Regions(
            prep,
            numbers=[num_val],
            names=[name_val],
            abbrevs=[abbrev_val],
            name=name_val,
            source=self._source,
            overlap=False,
            crs=self._crs,
            iso_a3s=[iso_a3],
        )

    def dissolve(
        self,
        by: str | Mapping[Any, Any] | Callable[[_OneRegion], Any] | Sequence[Any],
        *,
        numbers: Sequence[int] | None = None,
        names: Sequence[str] | None = None,
        abbrevs: Sequence[str] | None = None,
        name: str | None = None,
        unmapped: str = "drop",
    ) -> Regions:
        """Dissolve/aggregate regions by metadata column, mapping, callable, or sequence."""
        if unmapped not in ("drop", "keep", "raise"):
            raise ValueError(f"unmapped must be 'drop', 'keep', or 'raise', got {unmapped!r}")
        n_reg = len(self)
        if isinstance(by, str):
            if by in self._metadata:
                raw_labels = list(self._metadata[by])
            elif by == "abbrevs":
                raw_labels = list(self._abbrevs)
            elif by == "names":
                raw_labels = list(self._names)
            elif by in ("iso_a3", "iso_a3s"):
                raw_labels = list(self._iso_a3s)
            else:
                raise KeyError(f"Dissolve column {by!r} not found in metadata ({sorted(self._metadata)})")
            group_col: str | None = by
        elif isinstance(by, Mapping):
            raw_labels = []
            for i in range(n_reg):
                val = None
                matched = False
                for cand in (
                    self._numbers[i],
                    self._abbrevs[i],
                    self._names[i],
                    self._iso_a3s[i],
                ):
                    if cand is not None and cand in by:
                        val = by[cand]
                        matched = True
                        break
                if not matched:
                    if unmapped == "drop":
                        val = None
                    elif unmapped == "keep":
                        val = self._abbrevs[i] or self._names[i] or str(self._numbers[i])
                    else:
                        raise KeyError(
                            f"Region ({self._numbers[i]}, {self._abbrevs[i]!r}) missing from dissolve mapping"
                        )
                raw_labels.append(val)
            group_col = "group"
        elif callable(by):
            raw_labels = [by(reg) for reg in self]
            group_col = "group"
        else:
            raw_labels = list(by)
            if len(raw_labels) != n_reg:
                raise ValueError(
                    f"dissolve sequence length ({len(raw_labels)}) != number of regions ({n_reg})"
                )
            group_col = "group"

        grouped: dict[Any, list[int]] = {}
        for idx, lbl in enumerate(raw_labels):
            if lbl is None or (isinstance(lbl, float) and np.isnan(lbl)):
                continue
            grouped.setdefault(lbl, []).append(idx)
        if not grouped:
            raise ValueError("dissolve produced zero non-empty region groups")

        group_keys = list(grouped.keys())
        group_indices = list(grouped.values())
        n_grp = len(group_keys)

        if numbers is not None:
            out_nums = [int(v) for v in numbers]
        elif (
            all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in group_keys)
            and len({int(k) for k in group_keys}) == n_grp
        ):
            out_nums = [int(k) for k in group_keys]
        else:
            out_nums = list(range(n_grp))

        out_names = [str(k) for k in group_keys] if names is None else [str(v) for v in names]
        out_abbrevs = [str(k) for k in group_keys] if abbrevs is None else [str(v) for v in abbrevs]
        if len(out_nums) != n_grp or len(out_names) != n_grp or len(out_abbrevs) != n_grp:
            raise ValueError("numbers, names, and abbrevs must match dissolved group count")

        prep = self._merge_indices_into_prepared(
            group_indices,
            numbers=out_nums,
            names=out_names,
            abbrevs=out_abbrevs,
        )
        meta_out = {group_col: list(group_keys)} if group_col else {}
        return Regions(
            prep,
            numbers=out_nums,
            names=out_names,
            abbrevs=out_abbrevs,
            name=name or f"{self._name}_dissolved",
            source=self._source,
            overlap=False,
            crs=self._crs,
            metadata=meta_out,
        )

    # ------------------------------------------------------------------
    # Constructors & Converters
    # ------------------------------------------------------------------

    @classmethod
    def _from_geopandas_impl(
        cls,
        geodataframe: Any,
        numbers: str | Sequence[int] | None = None,
        names: str | Sequence[str] | None = None,
        abbrevs: str | Sequence[str] | None = None,
        name: str = "unnamed",
        source: str | None = None,
        overlap: bool | None = None,
        *,
        gcj02: bool = False,
        auto_reproject: bool = False,
        target_crs: str | None = None,
        stacklevel: int = 3,
    ) -> Regions:
        """Shared ingestion implementation for ``Regions.from_geodataframe`` and ``from_geopandas``."""
        n_rows = len(geodataframe)
        if n_rows == 0:
            raise ValueError("GeoDataFrame or GeoSeries is empty")

        gdf = geodataframe
        has_columns = hasattr(gdf, "columns")
        gdf_crs = getattr(gdf, "crs", None)
        if gdf_crs is not None:
            if auto_reproject or target_crs is not None:
                dst_crs = target_crs or "EPSG:4326"
                if str(gdf_crs) != dst_crs:
                    gdf = gdf.to_crs(dst_crs)
                    gdf_crs = getattr(gdf, "crs", None)
            elif getattr(gdf_crs, "is_geographic", True) is False:
                warnings.warn(
                    f"GeoDataFrame has projected CRS ({gdf_crs}); preserving projected coordinates "
                    "in Regions. Pass auto_reproject=True to reproject to EPSG:4326 or pass "
                    "grid_crs=... when masking/reducing grids.",
                    UserWarning,
                    stacklevel=stacklevel,
                )

        def _resolve_col(arg: Any, default_vals: list[Any], transform: Any, *, param_name: str) -> list[Any]:
            if arg is None:
                return default_vals
            if isinstance(arg, str):
                if not has_columns:
                    raise ValueError(
                        f"Cannot resolve column {arg!r} for '{param_name}' because input of type "
                        f"{type(gdf).__name__} has no columns; pass a sequence or None instead."
                    )
                return [transform(v) for v in gdf[arg].tolist()]
            return [transform(v) for v in arg]

        if numbers is None:
            num_list = _resolve_default_numbers(gdf, n_rows)
        else:
            num_list = _resolve_col(numbers, [], int, param_name="numbers")

        if len(num_list) != n_rows:
            raise ValueError("numbers must have the same length as geodataframe")
        if len(set(num_list)) != n_rows:
            raise ValueError("region numbers must be unique; duplicate values found in 'numbers' or index")

        name_list = _resolve_col(names, [f"Region{n}" for n in num_list], str, param_name="names")
        if len(name_list) != n_rows:
            raise ValueError("names must have the same length as geodataframe")

        if abbrevs == "_from_name":
            abbrev_list = _abbrevs_from_names(name_list, num_list)
        elif abbrevs == "from_names" and not (has_columns and "from_names" in gdf.columns):
            warnings.warn(
                "Passing abbrevs='from_names' is deprecated; use abbrevs='_from_name' instead.",
                DeprecationWarning,
                stacklevel=stacklevel,
            )
            abbrev_list = _abbrevs_from_names(name_list, num_list)
        else:
            abbrev_list = _resolve_col(abbrevs, [f"r{n}" for n in num_list], str, param_name="abbrevs")
            if len(abbrev_list) != n_rows:
                raise ValueError("abbrevs must have the same length as geodataframe")

        def _normalize_iso(v: Any) -> str | None:
            if v is None:
                return None
            if isinstance(v, (float, np.floating)) and math.isnan(float(v)):
                return None
            if type(v).__name__ == "NAType":
                return None
            return str(v)

        iso_list: list[str | None]
        metadata: dict[str, list[Any]] = {}
        if has_columns:
            if "iso_a3" in gdf.columns:
                iso_list = [_normalize_iso(v) for v in gdf["iso_a3"].tolist()]
            elif "ISO_A3" in gdf.columns:
                iso_list = [_normalize_iso(v) for v in gdf["ISO_A3"].tolist()]
            else:
                iso_list = [None] * n_rows

            geom_col = gdf.geometry.name
            for col in gdf.columns:
                if col != geom_col:
                    metadata[str(col)] = gdf[col].tolist()
        else:
            iso_list = [None] * n_rows

        crs_str = str(gdf_crs) if gdf_crs is not None else "EPSG:4326"
        geoms = gdf.geometry.tolist() if hasattr(gdf, "geometry") else list(gdf)

        # Use vectorized Shapely 2 WKB export when available for maximum ingestion speed.
        try:
            import shapely

            wkb_arr = shapely.to_wkb(geoms)
            prep = _rs.PreparedRegions.from_wkb(
                [bytes(b) for b in wkb_arr],
                num_list,
                name_list,
                abbrev_list,
                iso_list,
                gcj02=gcj02,
            )
        except Exception:
            prep = _rs.PreparedRegions.from_geo_interfaces(
                geoms,
                num_list,
                name_list,
                abbrev_list,
                iso_list,
                gcj02=gcj02,
            )

        return cls(
            prep,
            numbers=num_list,
            names=name_list,
            abbrevs=abbrev_list,
            name=name,
            source=source,
            overlap=overlap,
            crs=crs_str,
            iso_a3s=iso_list,
            metadata=metadata,
        )

    @classmethod
    def from_geodataframe(
        cls,
        geodataframe: Any,
        numbers: str | Sequence[int] | None = None,
        names: str | Sequence[str] | None = "names",
        abbrevs: str | Sequence[str] | None = "abbrevs",
        name: str | None = None,
        source: str | None = None,
        overlap: bool | None = None,
        *,
        gcj02: bool = False,
        auto_reproject: bool = False,
        target_crs: str | None = None,
    ) -> Regions:
        """Create :class:`Regions` from a ``geopandas.GeoDataFrame`` exported by :meth:`to_geodataframe`.

        Matches upstream ``regionmask.Regions.from_geodataframe`` round-trip defaults:
        ``numbers`` defaults to ``geodataframe.index`` (unique integers), ``names`` defaults
        to the ``"names"`` column, ``abbrevs`` defaults to the ``"abbrevs"`` column, and
        omitted ``name``, ``source``, and ``overlap`` values are read from
        ``geodataframe.attrs`` (falling back to ``"unnamed"`` for ``name`` when absent).

        For arbitrary ``GeoDataFrame`` or ``GeoSeries`` inputs without round-trip columns,
        use :func:`from_geopandas` or pass explicit ``names`` and ``abbrevs`` arguments.
        """
        raw_attrs = getattr(geodataframe, "attrs", None)
        attrs: Mapping[Any, Any] = raw_attrs if isinstance(raw_attrs, Mapping) else {}

        if name is None:
            attr_name = attrs.get("name")
            resolved_name = "unnamed" if attr_name is None else str(attr_name)
        else:
            resolved_name = name

        if source is None:
            attr_source = attrs.get("source")
            resolved_source: str | None = None if attr_source is None else str(attr_source)
        else:
            resolved_source = source

        if overlap is None:
            attr_overlap = attrs.get("overlap")
            resolved_overlap: bool | None = None if attr_overlap is None else bool(attr_overlap)
        else:
            resolved_overlap = overlap

        return cls._from_geopandas_impl(
            geodataframe,
            numbers=numbers,
            names=names,
            abbrevs=abbrevs,
            name=resolved_name,
            source=resolved_source,
            overlap=resolved_overlap,
            gcj02=gcj02,
            auto_reproject=auto_reproject,
            target_crs=target_crs,
            stacklevel=3,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        numbers: str | None = None,
        names: str | None = None,
        abbrevs: str | None = None,
        iso_a3: str | None = None,
        name: str | None = None,
        source: str | None = None,
        overlap: bool | None = None,
        gcj02: bool = False,
        dataset_id: str | None = None,
        bbox: tuple[float, float, float, float] | Sequence[float] | None = None,
        geom_col: str | None = None,
    ) -> Regions:
        """Pure-Rust reader for ``.shp``, ``.geojson``/``.json``, ``.fgb``, ``.parquet``/``.geoparquet``, and ``.rmx.zst`` files (zero GDAL/GeoPandas)."""
        p = Path(path)
        suffix = p.suffix.lower()
        name_val = name or p.stem
        src_val = source or str(p)

        if suffix == ".zst" or str(p).lower().endswith(".rmx.zst"):
            return cls.from_pack(p, dataset_id=dataset_id, name=name_val, source=src_val)

        if suffix in (".parquet", ".geoparquet"):
            return cls.from_parquet(
                p,
                numbers=numbers,
                names=names,
                abbrevs=abbrevs,
                iso_a3=iso_a3,
                name=name_val,
                source=src_val,
                overlap=overlap,
                gcj02=gcj02,
                geom_col=geom_col,
                bbox=bbox,
            )

        eff_bbox = None
        if bbox is not None:
            vals = tuple(float(v) for v in bbox)
            if len(vals) != 4 or not all(np.isfinite(v) for v in vals):
                raise ValueError(f"bbox must be 4 finite floats (minx, miny, maxx, maxy), got {bbox!r}")
            if vals[0] > vals[2] or vals[1] > vals[3]:
                raise ValueError(f"bbox min must be <= max, got {vals!r}")
            eff_bbox = vals

        eff_crs: str = "EPSG:4326"
        if suffix == ".fgb":
            prep, crs_str, cols = _rs.PreparedRegions.from_fgb(
                str(p),
                bbox=eff_bbox,
                number_col=numbers,
                name_col=names,
                abbrev_col=abbrevs,
                iso_col=iso_a3,
                gcj02=gcj02,
            )
            if crs_str:
                eff_crs = crs_str
        elif suffix in (".geojson", ".json"):
            if eff_bbox is not None:
                raise NotImplementedError(
                    f"bbox filtering is not supported for {suffix!r} files in Regions.from_file(); "
                    "supported formats for bbox filtering are .fgb, .parquet, and .geoparquet. "
                    "Omit bbox to load all regions or convert the file to FlatGeobuf/GeoParquet."
                )
            text = p.read_text(encoding="utf-8")
            prep, cols = _rs.PreparedRegions.from_geojson(
                text,
                number_col=numbers,
                name_col=names,
                abbrev_col=abbrevs,
                iso_col=iso_a3,
                gcj02=gcj02,
            )
        elif suffix == ".shp":
            if eff_bbox is not None:
                raise NotImplementedError(
                    f"bbox filtering is not supported for {suffix!r} files in Regions.from_file(); "
                    "supported formats for bbox filtering are .fgb, .parquet, and .geoparquet. "
                    "Omit bbox to load all regions or convert the file to FlatGeobuf/GeoParquet."
                )
            prep, cols = _rs.PreparedRegions.from_shapefile(
                str(p),
                number_col=numbers,
                name_col=names,
                abbrev_col=abbrevs,
                iso_col=iso_a3,
                gcj02=gcj02,
            )
        else:
            raise ValueError(
                f"Unsupported file extension {suffix!r} for {str(p)!r}; "
                "supported formats: .shp, .geojson, .json, .fgb, .parquet, .geoparquet, .rmx.zst"
            )

        return cls(
            prep,
            name=name_val,
            source=src_val,
            overlap=overlap,
            crs=eff_crs,
            metadata=cols,
        )

    @classmethod
    def from_geoarrow(
        cls,
        data: Any,
        *,
        geom_col: str | None = None,
        number_col: str | None = None,
        name_col: str | None = None,
        abbrev_col: str | None = None,
        iso_col: str | None = None,
        gcj02_to_wgs84: bool = False,
        name: str = "geoarrow",
        crs: str | None = None,
        source: str | None = None,
        overlap: bool | None = None,
    ) -> Regions:
        """Zero-copy GeoArrow / Arrow C Data Interface reader (zero Shapely/GeoPandas)."""
        eff_geom, schema_crs = _extract_geoarrow_schema_crs_and_geom_col(data, geom_col)
        prep, detected_crs, cols = _rs.PreparedRegions.from_geoarrow(
            data,
            geom_col=eff_geom,
            number_col=number_col,
            name_col=name_col,
            abbrev_col=abbrev_col,
            iso_col=iso_col,
            gcj02=bool(gcj02_to_wgs84),
        )
        eff_crs = crs if crs is not None else (detected_crs or schema_crs or "EPSG:4326")
        return cls(
            prep,
            name=name,
            source=source,
            overlap=overlap,
            crs=eff_crs,
            metadata=cols,
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        numbers: str | None = None,
        names: str | None = None,
        abbrevs: str | None = None,
        iso_a3: str | None = None,
        name: str | None = None,
        source: str | None = None,
        overlap: bool | None = None,
        gcj02: bool = False,
        geom_col: str | None = None,
        bbox: tuple[float, float, float, float] | Sequence[float] | None = None,
        columns: Sequence[str] | None = None,
    ) -> Regions:
        """Zero-GeoPandas GeoParquet reader via ``pyarrow.parquet`` or ``polars`` + Rust GeoArrow."""
        p = Path(path)
        name_val = name or p.stem
        src_val = source or str(p)
        table_obj: Any = None
        pq = try_import_optional("pyarrow.parquet")
        if pq is not None:
            table_obj = pq.read_table(str(p), columns=list(columns) if columns is not None else None)
        else:
            try:
                pl = import_optional_dependency("polars", feature="Regions.from_parquet()")
            except ImportError as exc:
                raise ImportError(
                    "Reading GeoParquet files requires 'pyarrow' or 'polars' "
                    "(install with `pip install pyarrow` or `pip install polars`)."
                ) from exc
            table_obj = pl.read_parquet(str(p), columns=list(columns) if columns is not None else None)

        regs = cls.from_geoarrow(
            table_obj,
            geom_col=geom_col,
            number_col=numbers,
            name_col=names,
            abbrev_col=abbrevs,
            iso_col=iso_a3,
            gcj02_to_wgs84=gcj02,
            name=name_val,
            source=src_val,
            overlap=overlap,
        )
        if bbox is not None:
            vals = tuple(float(v) for v in bbox)
            if len(vals) != 4 or not all(np.isfinite(v) for v in vals):
                raise ValueError(f"bbox must be 4 finite floats (minx, miny, maxx, maxy), got {bbox!r}")
            minx, miny, maxx, maxy = vals
            if minx > maxx or miny > maxy:
                raise ValueError(f"bbox min must be <= max, got {vals!r}")
            keep = [
                i
                for i, (bx0, by0, bx1, by1) in enumerate(regs.bounds)
                if not (bx1 < minx or bx0 > maxx or by1 < miny or by0 > maxy)
            ]
            regs = regs._subset_by_indices(keep)
        return regs

    @classmethod
    def from_pack(
        cls,
        path: str | Path,
        dataset_id: str | None = None,
        *,
        name: str | None = None,
        source: str | None = None,
        overlap: bool | None = None,
    ) -> Regions:
        """Load a compiled ``RMXR`` v1 ``.rmx.zst`` pack directly in pure Rust."""
        p = Path(path)
        prep, meta = _rs.load_rmx_pack(str(p), dataset_id=dataset_id)
        ds_id = str(meta.get("dataset_id", p.stem))
        cols = meta.get("columns", {})
        return cls(
            prep,
            name=name or ds_id,
            source=source or str(p),
            overlap=overlap,
            crs=str(meta.get("crs", "EPSG:4326")),
            metadata=cols,
        )

    @classmethod
    def from_mask(
        cls,
        mask: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        names: Sequence[str] | Mapping[int, str] | None = None,
        abbrevs: Sequence[str] | Mapping[int, str] | None = None,
        fill_value: int = -1,
        simplify_tol: float | None = None,
        name: str = "unnamed",
        source: str | None = None,
        crs: str | None = "EPSG:4326",
        use_cf: bool | None = None,
    ) -> Regions:
        """Vectorize a 2D integer, boolean, or MaskedArray raster mask into :class:`Regions` (pure Rust)."""
        mask_obj = mask
        if is_dask_collection(mask_obj):
            if hasattr(mask_obj, "compute"):
                mask_obj = mask_obj.compute()
            else:
                raise TypeError("Pass a computed NumPy array or xarray.DataArray for mask")

        if is_xarray_object(mask_obj):
            if hasattr(mask_obj, "data_vars"):
                raise TypeError("Pass a 2D xarray.DataArray (not Dataset) to Regions.from_mask()")
            grid = extract_grid_coords(
                mask_obj if (lon is None and lat is None) else lon,
                lat,
                use_cf=use_cf,
            )
            if grid.kind != "rectilinear":
                raise ValueError(f"Regions.from_mask requires a 2D rectilinear grid, got {grid.kind!r}")
            lat_dim, lon_dim = grid.dims
            if tuple(mask_obj.dims) != (lat_dim, lon_dim):
                if set(mask_obj.dims) == {lat_dim, lon_dim}:
                    mask_obj = mask_obj.transpose(lat_dim, lon_dim)
                else:
                    raise ValueError(
                        f"mask dims {mask_obj.dims} incompatible with expected grid dims {(lat_dim, lon_dim)}"
                    )
            lb_arr, pb_arr = _resolve_grid_bounds(grid, mask_obj, lon_b, lat_b, use_cf)
            lon_np, lat_np = grid.lon, grid.lat
            raw_data = mask_obj.data
        else:
            if lon is None or (lat is None and not isinstance(lon, Mapping) and not is_xarray_object(lon)):
                raise TypeError("lon and lat are required when passing a NumPy mask array")
            grid = extract_grid_coords(lon, lat, use_cf=use_cf)
            if grid.kind != "rectilinear":
                raise ValueError(f"Regions.from_mask requires a 2D rectilinear grid, got {grid.kind!r}")
            lb_arr, pb_arr = _resolve_grid_bounds(grid, None, lon_b, lat_b, use_cf)
            lon_np, lat_np = grid.lon, grid.lat
            raw_data = mask_obj

        if not np.all(np.isfinite(lon_np)) or not np.all(np.isfinite(lat_np)):
            raise ValueError("lon and lat coordinates must be finite")
        if lon_np.size >= 2:
            dl = np.diff(lon_np)
            if not (bool(np.all(dl > 0.0)) or bool(np.all(dl < 0.0))):
                raise ValueError("lon coordinates must be strictly monotonic")
        if lat_np.size >= 2:
            dp = np.diff(lat_np)
            if not (bool(np.all(dp > 0.0)) or bool(np.all(dp < 0.0))):
                raise ValueError("lat coordinates must be strictly monotonic")

        fv = int(fill_value)
        if isinstance(raw_data, np.ma.MaskedArray):
            m = np.ma.getmaskarray(raw_data)
            d = np.asarray(np.ma.getdata(raw_data))
            if d.dtype == np.bool_:
                base = np.where(d, 1, fv)
            elif d.dtype.kind == "f":
                fin = d[np.isfinite(d) & (~m)] if np.ma.is_masked(raw_data) else d[np.isfinite(d)]
                if fin.size and not np.all(np.abs(np.rint(fin) - fin) <= 1e-6):
                    raise ValueError("Float mask must contain integer region labels or NaN")
                base = np.where(np.isfinite(d), np.rint(np.where(np.isfinite(d), d, 0.0)), fv)
            else:
                base = d
            if np.ma.is_masked(raw_data):
                base = np.where(m, fv, base)
            mask_i32 = np.ascontiguousarray(base, dtype=np.int32)
        else:
            arr = np.asarray(raw_data)
            if arr.dtype == np.bool_:
                if fv == 1:
                    fv = -1
                mask_i32 = np.ascontiguousarray(np.where(arr, 1, fv), dtype=np.int32)
            elif arr.dtype.kind == "f":
                fin = arr[np.isfinite(arr)]
                if fin.size and not np.all(np.abs(np.rint(fin) - fin) <= 1e-6):
                    raise ValueError("Float mask must contain integer region labels or NaN")
                safe = np.where(np.isfinite(arr), arr, 0.0)
                mask_i32 = np.ascontiguousarray(np.where(np.isfinite(arr), np.rint(safe), fv), dtype=np.int32)
            elif arr.dtype.kind in ("i", "u"):
                mask_i32 = np.ascontiguousarray(arr, dtype=np.int32)
            else:
                raise TypeError(f"Unsupported mask dtype {arr.dtype}; expected int, bool, or float")

        if mask_i32.ndim != 2 or mask_i32.shape != (lat_np.size, lon_np.size):
            raise ValueError(
                f"mask shape {mask_i32.shape} does not match expected (lat={lat_np.size}, lon={lon_np.size})"
            )

        labels, prep = _rs.PreparedRegions.from_mask_2d(
            mask_i32,
            lon_np,
            lat_np,
            lon_b=lb_arr,
            lat_b=pb_arr,
            fill_value=fv,
            simplify_tol=simplify_tol,
        )
        if not labels:
            raise ValueError("Mask contains no non-fill regions to polygonize")

        n_reg = len(labels)
        if names is None:
            name_list = prep.names
        elif isinstance(names, Mapping):
            name_list = [str(names.get(lbl, f"Region{lbl}")) for lbl in labels]
        else:
            name_list = [str(x) for x in names]
            if len(name_list) != n_reg:
                raise ValueError(f"names length ({len(name_list)}) != detected regions ({n_reg})")

        if abbrevs is None:
            abbrev_list = prep.abbrevs
        elif isinstance(abbrevs, Mapping):
            abbrev_list = [str(abbrevs.get(lbl, f"r{lbl}")) for lbl in labels]
        else:
            abbrev_list = [str(x) for x in abbrevs]
            if len(abbrev_list) != n_reg:
                raise ValueError(f"abbrevs length ({len(abbrev_list)}) != detected regions ({n_reg})")

        return cls(
            prep,
            numbers=labels,
            names=name_list,
            abbrevs=abbrev_list,
            name=name,
            source=source,
            overlap=False,
            crs=crs,
        )

    def to_dataframe(self) -> Any:
        """Return region metadata as a ``pandas.DataFrame`` indexed by region numbers (lazy pandas import)."""
        pd = import_optional_dependency("pandas", feature="Regions.to_dataframe()")

        data: dict[str, Any] = {
            "abbrevs": self._abbrevs,
            "names": self._names,
        }
        if any(x is not None for x in self._iso_a3s):
            data["iso_a3"] = self._iso_a3s
        for col, vals in self._metadata.items():
            if col != "numbers" and col not in data and len(vals) == len(self):
                data[col] = vals
        index = pd.Index(self._numbers, name="numbers")
        return pd.DataFrame(data, index=index)

    def to_geoseries(self) -> Any:
        """Return region geometries as a ``geopandas.GeoSeries`` indexed by region numbers (lazy geopandas import)."""
        gpd = import_optional_dependency("geopandas", feature="Regions.to_geoseries()")
        pd = import_optional_dependency("pandas", feature="Regions.to_geoseries()")

        index = pd.Index(self._numbers, name="numbers")
        gs = gpd.GeoSeries(self.polygons, index=index, crs=self._crs or "EPSG:4326")
        gs.attrs = {"name": self.name, "source": self.source, "overlap": self.overlap}
        return gs

    def to_geodataframe(self) -> Any:
        """Return regions and preserved metadata as a ``geopandas.GeoDataFrame``."""
        gpd = import_optional_dependency("geopandas", feature="Regions.to_geodataframe()")

        df = self.to_dataframe()
        gdf = gpd.GeoDataFrame(df, geometry=self.polygons, crs=self._crs or "EPSG:4326")
        gdf.attrs = {"name": self.name, "source": self.source, "overlap": self.overlap}
        return gdf

    def _is_projected_crs(self) -> bool:
        """Return True if ``self._crs`` denotes a non-geographic (projected) CRS without importing pyproj."""
        crs = self._crs
        if crs is None:
            return False
        s = str(crs).strip()
        if not s:
            return False
        low = s.lower()
        if low in ("epsg:4326", "epsg:4269", "epsg:4267", "ogc:crs84", "crs:84", "wgs84", "wgs 84", "nad83"):
            return False
        if "geogcs" in low or "+proj=longlat" in low or "+proj=lonlat" in low:
            return False
        if low.startswith("projcs") or "+proj=" in low or low.startswith(("epsg:", "esri:", "iau:")):
            return True
        b = self.bounds_global
        return b[0] < -360.001 or b[2] > 360.001 or b[1] < -90.001 or b[3] > 90.001

    def _resolve_wrap_lon(self, wrap_lon: bool | int | None) -> bool:
        if wrap_lon is None:
            return not self._is_projected_crs()
        if isinstance(wrap_lon, (bool, np.bool_)):
            return bool(wrap_lon)
        if isinstance(wrap_lon, (int, np.integer)) and int(wrap_lon) in (180, 360):
            return True
        raise ValueError(f"wrap_lon must be one of None, True, False, 180, or 360; got {wrap_lon!r}")

    def to_crs(
        self,
        target_crs: Any,
        *,
        densify_km: float | None = 50.0,
        fix_antimeridian: bool = True,
    ) -> Regions:
        """Reproject all region polygon rings to *target_crs* (lazy ``pyproj`` import)."""
        pyproj = import_optional_dependency("pyproj", feature="Regions.to_crs()")

        if self._crs is None:
            raise ValueError("Cannot reproject Regions with crs=None")

        src_crs = pyproj.CRS.from_user_input(self._crs)
        dst_crs = pyproj.CRS.from_user_input(target_crs)
        transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        src_is_geo = bool(src_crs.is_geographic)
        dst_is_geo = bool(dst_crs.is_geographic)
        unit_factor = (
            float(src_crs.axis_info[0].unit_conversion_factor or 1.0)
            if (not src_is_geo and getattr(src_crs, "axis_info", None))
            else 1.0
        )

        new_geoms: list[dict[str, Any]] = []
        for idx in range(len(self)):
            parts = self._prepared.ring_coords(idx)
            poly_coords: list[list[NDArray[np.float64]]] = []
            for part in parts:
                transformed_rings: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
                for lons, lats in part:
                    dx_in, dy_in = _densify_ring_coords(
                        np.asarray(lons, dtype=np.float64),
                        np.asarray(lats, dtype=np.float64),
                        is_geographic=src_is_geo,
                        densify_km=densify_km,
                        unit_conversion_factor=unit_factor,
                    )
                    tx, ty = transformer.transform(dx_in, dy_in)
                    tx_arr = np.asarray(tx, dtype=np.float64)
                    ty_arr = np.asarray(ty, dtype=np.float64)
                    fin = np.isfinite(tx_arr) & np.isfinite(ty_arr)
                    if not bool(np.all(fin)):
                        tx_arr = tx_arr[fin]
                        ty_arr = ty_arr[fin]
                    if tx_arr.size < 3:
                        continue
                    if tx_arr[0] != tx_arr[-1] or ty_arr[0] != ty_arr[-1]:
                        tx_arr = np.append(tx_arr, tx_arr[0])
                        ty_arr = np.append(ty_arr, ty_arr[0])
                    transformed_rings.append((tx_arr, ty_arr))

                if not transformed_rings:
                    continue
                if dst_is_geo and fix_antimeridian:
                    fixed_parts = _fix_geo_part_antimeridian_and_polar(transformed_rings)
                    poly_coords.extend(fixed_parts)
                else:
                    poly_coords.append([np.column_stack((rx, ry)) for rx, ry in transformed_rings])

            if not poly_coords:
                raise ValueError(
                    f"Reprojecting region {self._names[idx]!r} to {target_crs!r} produced no valid geometry"
                )
            if len(poly_coords) == 1:
                new_geoms.append({"type": "Polygon", "coordinates": poly_coords[0]})
            else:
                new_geoms.append({"type": "MultiPolygon", "coordinates": poly_coords})

        reproj_overlap: bool | None = False if len(self) <= 1 else (False if self._overlap is False else None)
        return Regions(
            new_geoms,
            numbers=self._numbers,
            names=self._names,
            abbrevs=self._abbrevs,
            name=self._name,
            source=self._source,
            overlap=reproj_overlap,
            crs=str(target_crs),
            iso_a3s=self._iso_a3s,
            metadata=self._metadata,
        )

    def _prepare_grid_for_regions(
        self,
        grid: GridCoords,
        *,
        grid_crs: Any = None,
        wrap_lon: bool | int | None = None,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        infer_bounds_if_transformed: bool = False,
    ) -> tuple[GridCoords, bool, NDArray[np.float64] | None, NDArray[np.float64] | None]:
        wrap = self._resolve_wrap_lon(wrap_lon)
        wrap_target = _wrap_lon_domain(wrap_lon)
        if grid_crs is None:
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            grid, lon_b = _apply_wrap_lon_to_grid(grid, wrap_target, lon_b)
            return grid, wrap, lon_b, lat_b

        pyproj = import_optional_dependency("pyproj", feature="grid_crs reprojection")

        if self._crs is None:
            raise ValueError("Cannot reproject grid coordinates when Regions.crs is None")

        src_crs = pyproj.CRS.from_user_input(grid_crs)
        dst_crs = pyproj.CRS.from_user_input(self._crs)
        if not dst_crs.is_geographic and wrap_lon is None:
            wrap = False

        if src_crs != dst_crs:
            transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
            if grid.kind == "healpix":
                assert grid.healpix_nside is not None
                hp_lon, hp_lat = healpix_centers(
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                )
                tx, ty = transformer.transform(hp_lon, hp_lat)
                grid = GridCoords(
                    kind="unstructured",
                    lon=np.ascontiguousarray(tx, dtype=np.float64),
                    lat=np.ascontiguousarray(ty, dtype=np.float64),
                    dims=grid.dims,
                    coords=grid.coords,
                    is_xarray=grid.is_xarray,
                    is_dask=grid.is_dask,
                    spatial_shape=grid.spatial_shape,
                )
            elif grid.kind == "rectilinear":
                if infer_bounds_if_transformed and lon_b is None and lat_b is None:
                    if lon_b is not None and lat_b is not None:
                        le = _edges_1d_n1_from_bounds(lon_b, grid.lon.size, "lon_b")
                        pe = _edges_1d_n1_from_bounds(lat_b, grid.lat.size, "lat_b")
                    else:
                        le = _infer_rectilinear_edges_1d(grid.lon, clamp_lat=False)
                        pe = _infer_rectilinear_edges_1d(grid.lat, clamp_lat=bool(src_crs.is_geographic))
                    lb2d, pb2d = np.meshgrid(le, pe)
                    tbx, tby = transformer.transform(lb2d, pb2d)
                    lon_b = np.ascontiguousarray(tbx, dtype=np.float64)
                    lat_b = np.ascontiguousarray(tby, dtype=np.float64)

                lon2d, lat2d = np.meshgrid(grid.lon, grid.lat)
                tx, ty = transformer.transform(lon2d, lat2d)
                grid = GridCoords(
                    kind="curvilinear",
                    lon=np.ascontiguousarray(tx, dtype=np.float64),
                    lat=np.ascontiguousarray(ty, dtype=np.float64),
                    dims=grid.dims,
                    coords=grid.coords,
                    is_xarray=grid.is_xarray,
                    is_dask=grid.is_dask,
                    lon_source=grid.lon_source,
                    lat_source=grid.lat_source,
                    spatial_shape=(grid.lat.size, grid.lon.size),
                )
            else:
                tx, ty = transformer.transform(grid.lon, grid.lat)
                grid = GridCoords(
                    kind=grid.kind,
                    lon=np.ascontiguousarray(tx, dtype=np.float64),
                    lat=np.ascontiguousarray(ty, dtype=np.float64),
                    dims=grid.dims,
                    coords=grid.coords,
                    is_xarray=grid.is_xarray,
                    is_dask=grid.is_dask,
                    lon_source=grid.lon_source,
                    lat_source=grid.lat_source,
                    spatial_shape=grid.spatial_shape,
                )
                if lon_b is not None and lat_b is not None:
                    tbx, tby = transformer.transform(lon_b, lat_b)
                    lon_b = np.ascontiguousarray(tbx, dtype=np.float64)
                    lat_b = np.ascontiguousarray(tby, dtype=np.float64)

        validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
        grid, lon_b = _apply_wrap_lon_to_grid(grid, wrap_target, lon_b)
        return grid, wrap, lon_b, lat_b

    @staticmethod
    def _resolve_all_touched_and_min_frac(
        all_touched: bool,
        min_frac: float | None,
        grid_kind: str,
        edge_rule: str,
    ) -> tuple[float | None, str]:
        if all_touched and min_frac is not None:
            raise ValueError("Cannot specify both all_touched=True and min_frac")
        mf = _validate_min_frac(min_frac)
        if all_touched:
            if grid_kind in ("rectilinear", "curvilinear"):
                return 0.0, edge_rule
            return None, "all_touched"
        return mf, edge_rule

    # ------------------------------------------------------------------
    # Masking API
    # ------------------------------------------------------------------

    def _effective_overlap_resolution(self, overlap: bool | None) -> bool:
        use_ov = self.overlap if overlap is None else bool(overlap)
        # In regionmask, overlap=False/None resolves overlaps (keeps last/first cleanly),
        # whereas overlap=True raises on 2D mask() or preserves all in 3D.
        return not bool(use_ov)

    @staticmethod
    def _overlap_resolution_without_detection(overlap: bool | None) -> bool:
        # 3D masks and regional reductions preserve all overlapping regions and never
        # read MaskOptions.use_overlap_resolution in Rust, so avoid triggering lazy
        # all-pairs overlap detection when overlap is omitted.
        return False if overlap is None else not bool(overlap)

    def mask(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        method: str | None = None,
        wrap_lon: bool | int | None = None,
        flag: str | None = "abbrevs",
        use_cf: bool | None = None,
        *,
        dtype: Any = None,
        fill_value: int = -1,
        name: str | None = None,
        edge_rule: str = "regionmask",
        overlap: bool | None = None,
        unstructured: bool = False,
        as_numpy: bool | None = None,
        min_frac: float | None = None,
        all_touched: bool = False,
        grid_crs: Any = None,
    ) -> Any:
        """Create a 2D integer (``int16``/``int32``, ``-1`` sentinel), ``float64``, or ``str`` region mask."""
        _validate_mask_method(method)
        effective_overlap = self.overlap if overlap is None else bool(overlap)
        if effective_overlap:
            raise ValueError(
                "Creating a 2D mask with overlapping regions yields ambiguous results. "
                "Use mask_3D() instead, or pass overlap=False to force overlap resolution."
            )
        if all_touched and min_frac is not None:
            raise ValueError("Cannot specify both all_touched=True and min_frac")
        _validate_min_frac(min_frac)
        opts = get_options()
        eff_mask_name = opts["mask_2d_name"] if name is None else name
        if not isinstance(eff_mask_name, str) or not eff_mask_name:
            raise ValueError(f"mask name must be a non-empty string, got {eff_mask_name!r}")
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)
        req_dtype, eff_fill = _normalize_mask_dtype(dtype, self._numbers, fill_value)
        is_str_dtype = req_dtype == "str"
        if is_str_dtype:
            if flag in ("abbrevs", None):
                str_labels = tuple(self._abbrevs)
            elif flag == "names":
                str_labels = tuple(self._names)
            else:
                raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")
        else:
            str_labels = None

        is_dask_input = (
            lat is None
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        )
        grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
        grid, wrap, _, _ = self._prepare_grid_for_regions(grid, grid_crs=grid_crs, wrap_lon=wrap_lon)
        mf, eff_edge_rule = self._resolve_all_touched_and_min_frac(
            all_touched, min_frac, grid.kind, edge_rule
        )
        if mf is not None and grid.kind not in ("rectilinear", "curvilinear"):
            raise NotImplementedError(
                f"min_frac is supported on 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
            )
        area_mode_eff = "planar" if (mf is not None and self._is_projected_crs()) else "spherical"

        mask_attrs = _build_2d_mask_attrs(
            numbers=self._numbers,
            abbrevs=self._abbrevs,
            names=self._names,
            flag=flag,
            is_str=is_str_dtype,
            is_integer=(not is_str_dtype and req_dtype in ("int16", "int32")),
            fill_value=None if req_dtype in ("float64", "str") else eff_fill,
        )

        # Dask spatial chunk fast path when lon_or_obj is a Dask-backed DataArray
        if is_dask_input:
            if grid.kind == "rectilinear":
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lat.size,))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.size,))),
                )
                return dask_mask_rectilinear(
                    self._prepared,
                    grid.lon_source,
                    grid.lat_source,
                    lon_values=_rectilinear_eval_lon(grid),
                    mode="2d",
                    map_numbers=not is_str_dtype,
                    fill_value=eff_fill,
                    dtype=req_dtype,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                    str_labels=str_labels,
                    spatial_chunks=spatial_chunks,
                    attrs=mask_attrs,
                    name=eff_mask_name,
                )
            if grid.kind == "curvilinear":
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lon.shape[0],))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.shape[1],))),
                )
                return dask_mask_curvilinear(
                    self._prepared,
                    grid,
                    mode="2d",
                    map_numbers=not is_str_dtype,
                    fill_value=eff_fill,
                    dtype=req_dtype,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                    str_labels=str_labels,
                    spatial_chunks=spatial_chunks,
                    attrs=mask_attrs,
                    name=eff_mask_name,
                )
            if grid.kind == "unstructured":
                cell_dim = grid.dims[0]
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                c_chunks = tuple(chunksizes.get(cell_dim, (grid.lon.size,)))
                return dask_mask_unstructured(
                    self._prepared,
                    grid,
                    mode="2d",
                    map_numbers=not is_str_dtype,
                    fill_value=eff_fill,
                    dtype=req_dtype,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    str_labels=str_labels,
                    cell_chunks=c_chunks,
                    name=eff_mask_name,
                )
            if grid.kind == "healpix":
                assert grid.healpix_nside is not None
                cell_dim = grid.dims[0]
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                n_cells = (
                    int(grid.healpix_cell_ids.size)
                    if grid.healpix_cell_ids is not None
                    else 12 * grid.healpix_nside * grid.healpix_nside
                )
                c_chunks = tuple(chunksizes.get(cell_dim, (n_cells,)))
                return dask_mask_healpix(
                    self._prepared,
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    cell_dim=cell_dim,
                    coords=grid.coords,
                    mode="2d",
                    map_numbers=not is_str_dtype,
                    fill_value=eff_fill,
                    dtype=req_dtype,
                    edge_rule=eff_edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    str_labels=str_labels,
                    cell_chunks=c_chunks,
                    name=eff_mask_name,
                )

        if grid.kind == "healpix":
            assert grid.healpix_nside is not None
            arr = self._mask_healpix_2d_array(
                grid.healpix_nside,
                nest=grid.healpix_nest,
                cell_ids=grid.healpix_cell_ids,
                req_dtype="int32" if is_str_dtype else req_dtype,
                map_numbers=not is_str_dtype,
                fill_value=-1 if is_str_dtype else eff_fill,
                edge_rule=eff_edge_rule,
                use_ov_res=use_ov_res,
                parallel=parallel,
            )
        elif grid.kind == "rectilinear":

            def _eval_rect_2d(lo: NDArray[np.float64], la: NDArray[np.float64]) -> NDArray[Any]:
                if is_str_dtype:
                    return self._prepared.mask_rectilinear_i32(
                        lo,
                        la,
                        map_numbers=False,
                        fill_value=-1,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                if req_dtype == "int16":
                    return self._prepared.mask_rectilinear_i16(
                        lo,
                        la,
                        map_numbers=True,
                        fill_value=eff_fill,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                if req_dtype == "int32":
                    return self._prepared.mask_rectilinear_i32(
                        lo,
                        la,
                        map_numbers=True,
                        fill_value=eff_fill,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                return self._prepared.mask_rectilinear_f64(
                    lo,
                    la,
                    map_numbers=True,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )

            rect_lon = _rectilinear_eval_lon(grid)
            lon_fin = np.isfinite(rect_lon)
            lat_fin = np.isfinite(grid.lat)
            if bool(np.all(lon_fin)) and bool(np.all(lat_fin)):
                arr = _eval_rect_2d(rect_lon, grid.lat)
            else:
                out_np_dtype = (
                    np.int32
                    if is_str_dtype
                    else {"int16": np.int16, "int32": np.int32, "float64": np.float64}[req_dtype]
                )
                sentinel_2d: Any = (
                    -1 if is_str_dtype else (np.nan if out_np_dtype is np.float64 else eff_fill)
                )
                arr = np.full((grid.lat.size, rect_lon.size), sentinel_2d, dtype=out_np_dtype)
                if bool(np.any(lon_fin)) and bool(np.any(lat_fin)):
                    sub = _eval_rect_2d(
                        np.ascontiguousarray(rect_lon[lon_fin], dtype=np.float64),
                        np.ascontiguousarray(grid.lat[lat_fin], dtype=np.float64),
                    )
                    arr[np.ix_(lat_fin, lon_fin)] = sub
        elif grid.kind == "curvilinear":
            if is_str_dtype:
                arr = self._prepared.mask_curvilinear_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=False,
                    fill_value=-1,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            elif req_dtype == "int16":
                arr = self._prepared.mask_curvilinear_i16(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    fill_value=eff_fill,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            elif req_dtype == "int32":
                arr = self._prepared.mask_curvilinear_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    fill_value=eff_fill,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            else:
                arr = self._prepared.mask_curvilinear_f64(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
        else:
            if is_str_dtype:
                arr = self._prepared.mask_unstructured_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=False,
                    fill_value=-1,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            elif req_dtype == "int16":
                arr = self._prepared.mask_unstructured_i16(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    fill_value=eff_fill,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            elif req_dtype == "int32":
                arr = self._prepared.mask_unstructured_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    fill_value=eff_fill,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                arr = self._prepared.mask_unstructured_f64(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            if grid.kind == "nd" and grid.spatial_shape is not None:
                arr = arr.reshape(grid.spatial_shape)

        if is_str_dtype:
            lut = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
            arr = lut[arr]

        if as_numpy is True:
            return arr
        if grid.is_xarray or as_numpy is False:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_2d_mask_xarray(
                    xr,
                    arr,
                    grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    flag=flag,
                    name=eff_mask_name,
                    fill_value=None if req_dtype in ("float64", "str") else eff_fill,
                )
        elif as_numpy is None:
            xr = _try_import_xarray()
            if xr is not None and is_xarray_object(lon_or_obj):
                return _wrap_2d_mask_xarray(
                    xr,
                    arr,
                    grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    flag=flag,
                    name=eff_mask_name,
                    fill_value=None if req_dtype in ("float64", "str") else eff_fill,
                )
        return arr

    def mask_points(
        self,
        lon: Any,
        lat: Any = None,
        *,
        lon_col: str | None = None,
        lat_col: str | None = None,
        nearest: bool = False,
        max_distance_km: float | None = None,
        return_distance: bool = False,
        overlap: bool | None = None,
        wrap_lon: bool | int | None = None,
        edge_rule: str = "regionmask",
        grid_crs: Any = None,
        dtype: Any = None,
        flag: str | None = None,
        as_names: bool = False,
    ) -> Any:
        """Classify point clouds or tables (``DataFrame``, ``pyarrow.Table``, ``dict``) into regions."""
        if max_distance_km is not None:
            if isinstance(max_distance_km, bool) or not isinstance(
                max_distance_km, (int, float, np.floating)
            ):
                raise TypeError(
                    "max_distance_km must be a non-negative float or None, "
                    f"got {type(max_distance_km).__name__}"
                )
            max_dist_cand = float(max_distance_km)
            if not np.isfinite(max_dist_cand) or max_dist_cand < 0.0:
                raise ValueError(f"max_distance_km must be finite and >= 0.0, got {max_distance_km!r}")
            max_dist_val: float | None = max_dist_cand
        else:
            max_dist_val = None

        lon_1d, lat_1d, orig_shape = _extract_point_coords(lon, lat, lon_col=lon_col, lat_col=lat_col)
        wrap = self._resolve_wrap_lon(wrap_lon)
        wrap_target = _wrap_lon_domain(wrap_lon)

        if grid_crs is not None:
            pyproj = import_optional_dependency("pyproj", feature="grid_crs reprojection")
            if self._crs is None:
                raise ValueError("Cannot reproject point coordinates when Regions.crs is None")
            src_crs = pyproj.CRS.from_user_input(grid_crs)
            dst_crs = pyproj.CRS.from_user_input(self._crs)
            if not dst_crs.is_geographic and wrap_lon is None:
                wrap = False
            if src_crs != dst_crs and lon_1d.size > 0:
                transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
                fin = np.isfinite(lon_1d) & np.isfinite(lat_1d)
                if bool(np.all(fin)):
                    tx, ty = transformer.transform(lon_1d, lat_1d)
                    lon_1d = np.ascontiguousarray(tx, dtype=np.float64)
                    lat_1d = np.ascontiguousarray(ty, dtype=np.float64)
                else:
                    tx_full = np.full_like(lon_1d, np.nan)
                    ty_full = np.full_like(lat_1d, np.nan)
                    if bool(np.any(fin)):
                        tx, ty = transformer.transform(lon_1d[fin], lat_1d[fin])
                        tx_full[fin] = tx
                        ty_full[fin] = ty
                    lon_1d = np.ascontiguousarray(tx_full, dtype=np.float64)
                    lat_1d = np.ascontiguousarray(ty_full, dtype=np.float64)

        if wrap_target is not None and lon_1d.size > 0:
            lon_1d = _wrap_lon_array(lon_1d, wrap_target)

        planar_metric = self._is_projected_crs()
        use_ov_res = self._effective_overlap_resolution(overlap)
        parallel = bool(get_options()["parallel"])

        if as_names:
            if dtype is not None and dtype not in ("str", str, np.str_):
                raise ValueError(f"as_names=True requires string output, incompatible with dtype={dtype!r}")
            if flag not in (None, "names", "abbrevs"):
                raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")
            is_str_dtype = True
            req_dtype = "str"
            eff_fill = -1
            str_labels: tuple[str, ...] | None = (
                tuple(self._abbrevs) if flag == "abbrevs" else tuple(self._names)
            )
        else:
            req_dtype, eff_fill = _normalize_mask_dtype(dtype, self._numbers, -1)
            is_str_dtype = req_dtype == "str"
            if is_str_dtype:
                if flag in ("abbrevs", None):
                    str_labels = tuple(self._abbrevs)
                elif flag == "names":
                    str_labels = tuple(self._names)
                else:
                    raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")
            else:
                if flag is not None and flag not in ("abbrevs", "names"):
                    raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")
                str_labels = None

        if is_str_dtype or req_dtype == "float64":
            idx_i32, dist_f64 = self._prepared.mask_points_with_distance(
                lon_1d,
                lat_1d,
                nearest=bool(nearest),
                max_distance_km=max_dist_val,
                planar_metric=planar_metric,
                wrap_lon=wrap,
                edge_rule=edge_rule,
                use_overlap_resolution=use_ov_res,
                map_numbers=False,
                fill_value=-1,
                parallel=parallel,
            )
            if is_str_dtype:
                lut_str = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
                out_1d: NDArray[Any] = lut_str[idx_i32]
            else:
                lut_f64 = np.asarray([*(float(n) for n in self._numbers), np.nan], dtype=np.float64)
                out_1d = lut_f64[idx_i32]
        else:
            idx_i32, dist_f64 = self._prepared.mask_points_with_distance(
                lon_1d,
                lat_1d,
                nearest=bool(nearest),
                max_distance_km=max_dist_val,
                planar_metric=planar_metric,
                wrap_lon=wrap,
                edge_rule=edge_rule,
                use_overlap_resolution=use_ov_res,
                map_numbers=True,
                fill_value=eff_fill,
                parallel=parallel,
            )
            np_dt = np.int16 if req_dtype == "int16" else np.int32
            out_1d = idx_i32.astype(np_dt, copy=False)

        regions_out = out_1d.reshape(orig_shape)
        if return_distance:
            return regions_out, dist_f64.reshape(orig_shape)
        return regions_out

    def nearest_region(
        self,
        lon: Any,
        lat: Any = None,
        *,
        max_distance_km: float | None = None,
        return_distance: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Assign points to their containing or nearest coastal region within ``max_distance_km``."""
        return self.mask_points(
            lon,
            lat,
            nearest=True,
            max_distance_km=max_distance_km,
            return_distance=return_distance,
            **kwargs,
        )

    def assign_regions(
        self,
        table: Any,
        *,
        lon_col: str | None = None,
        lat_col: str | None = None,
        col: str = "region",
        distance_col: str | None = None,
        nearest: bool = False,
        max_distance_km: float | None = None,
        as_names: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Return a shallow copy of *table* with assigned region (and optional distance) columns."""
        want_dist = distance_col is not None
        res = self.mask_points(
            table,
            lon_col=lon_col,
            lat_col=lat_col,
            nearest=nearest,
            max_distance_km=max_distance_km,
            return_distance=want_dist,
            as_names=as_names,
            **kwargs,
        )
        if want_dist:
            regions_out, dist_out = res
        else:
            regions_out, dist_out = res, None

        if isinstance(table, Mapping):
            out_map = dict(table)
            out_map[col] = regions_out
            if distance_col is not None:
                out_map[distance_col] = dist_out
            return out_map

        if hasattr(table, "schema") and hasattr(table, "column_names") and hasattr(table, "append_column"):
            pa = import_optional_dependency("pyarrow", feature="Regions.assign_regions() with pyarrow.Table")

            out_tbl = table
            if col in out_tbl.column_names:
                out_tbl = out_tbl.set_column(out_tbl.column_names.index(col), col, pa.array(regions_out))
            else:
                out_tbl = out_tbl.append_column(col, pa.array(regions_out))
            if distance_col is not None:
                if distance_col in out_tbl.column_names:
                    out_tbl = out_tbl.set_column(
                        out_tbl.column_names.index(distance_col),
                        distance_col,
                        pa.array(dist_out),
                    )
                else:
                    out_tbl = out_tbl.append_column(distance_col, pa.array(dist_out))
            return out_tbl

        if hasattr(table, "with_columns"):
            pl = import_optional_dependency(
                "polars", feature="Regions.assign_regions() with polars.DataFrame"
            )

            cols_to_add = [pl.Series(col, regions_out)]
            if distance_col is not None:
                cols_to_add.append(pl.Series(distance_col, dist_out))
            return table.with_columns(cols_to_add)

        if hasattr(table, "columns") and hasattr(table, "copy"):
            out_df = table.copy(deep=False)
            out_df[col] = regions_out
            if distance_col is not None:
                out_df[distance_col] = dist_out
            return out_df

        raise TypeError(
            "assign_regions supports pandas.DataFrame, polars.DataFrame, pyarrow.Table, and dict/Mapping; "
            f"got {type(table).__name__}"
        )

    def _resolve_active_subset(self, active_indices: list[int] | None) -> tuple[Any, dict[str, Any]]:
        if active_indices is None:
            return self._prepared, {
                "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                "abbrevs": ("region", np.asarray(self._abbrevs)),
                "names": ("region", np.asarray(self._names)),
            }
        if not active_indices:
            prep_use: Any = None
        elif len(active_indices) == len(self):
            prep_use = self._prepared
        else:
            prep_use = self._prepared.subset(active_indices)
        return prep_use, {
            "region": ("region", np.asarray([self._numbers[i] for i in active_indices], dtype=np.int64)),
            "abbrevs": ("region", np.asarray([self._abbrevs[i] for i in active_indices])),
            "names": ("region", np.asarray([self._names[i] for i in active_indices])),
        }

    def mask_3D(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        drop: bool = True,
        method: str | None = None,
        wrap_lon: bool | int | None = None,
        use_cf: bool | None = None,
        *,
        edge_rule: str = "regionmask",
        overlap: bool | None = None,
        unstructured: bool = False,
        sparse: bool = False,
        bitpacked: bool = False,
        as_numpy: bool | None = None,
        min_frac: float | None = None,
        all_touched: bool = False,
        index_coords: bool = False,
        grid_crs: Any = None,
    ) -> Any:
        """Create a 3D ``(region, ...)`` boolean mask (or ``SparseMask3D`` / ``BitpackedMask3D``)."""
        _validate_mask_method(method)
        if sparse and bitpacked:
            raise ValueError("Cannot specify both sparse=True and bitpacked=True")
        if all_touched and min_frac is not None:
            raise ValueError("Cannot specify both all_touched=True and min_frac")
        _validate_min_frac(min_frac)
        opts = get_options()
        parallel = bool(opts["parallel"])
        use_ov_res = self._overlap_resolution_without_detection(overlap)

        is_dask_input = (
            lat is None
            and not sparse
            and not bitpacked
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        )
        grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
        grid, wrap, _, _ = self._prepare_grid_for_regions(grid, grid_crs=grid_crs, wrap_lon=wrap_lon)
        mf, eff_edge_rule = self._resolve_all_touched_and_min_frac(
            all_touched, min_frac, grid.kind, edge_rule
        )
        if mf is not None and grid.kind not in ("rectilinear", "curvilinear"):
            raise NotImplementedError(
                f"min_frac is supported on 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
            )
        area_mode_eff = "planar" if (mf is not None and self._is_projected_crs()) else "spherical"

        if is_dask_input:
            if grid.kind == "rectilinear":
                active_idx: list[int] | None = None
                if drop:
                    rect_lon = _rectilinear_eval_lon(grid)
                    lon_fin = np.isfinite(rect_lon)
                    lat_fin = np.isfinite(grid.lat)
                    all_fin = bool(np.all(lon_fin)) and bool(np.all(lat_fin))
                    lo_use = (
                        rect_lon if all_fin else np.ascontiguousarray(rect_lon[lon_fin], dtype=np.float64)
                    )
                    la_use = (
                        grid.lat if all_fin else np.ascontiguousarray(grid.lat[lat_fin], dtype=np.float64)
                    )
                    if lo_use.size == 0 or la_use.size == 0:
                        active_idx = []
                    else:
                        if mf is not None:
                            lo_use, _, _ = _sort_rectilinear_lon(lo_use)
                        active_idx = self._prepared.active_rectilinear_regions(
                            lo_use,
                            la_use,
                            area_mode=area_mode_eff,
                            edge_rule=eff_edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            min_frac=mf,
                        )
                prep_use, region_coords = self._resolve_active_subset(active_idx)
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lat.size,))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.size,))),
                )
                da_out = dask_mask_rectilinear(
                    prep_use,
                    grid.lon_source,
                    grid.lat_source,
                    lon_values=_rectilinear_eval_lon(grid),
                    mode="3d_bool",
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                    region_coords=region_coords,
                    spatial_chunks=spatial_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
            if grid.kind == "curvilinear":
                active_idx = (
                    self._prepared.active_curvilinear_regions(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                    if drop
                    else None
                )
                prep_use, region_coords = self._resolve_active_subset(active_idx)
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lon.shape[0],))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.shape[1],))),
                )
                da_out = dask_mask_curvilinear(
                    prep_use,
                    grid,
                    mode="3d_bool",
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                    region_coords=region_coords,
                    spatial_chunks=spatial_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
            if grid.kind == "unstructured":
                active_idx = (
                    self._prepared.active_unstructured_regions(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                    if drop
                    else None
                )
                prep_use, region_coords = self._resolve_active_subset(active_idx)
                cell_dim = grid.dims[0]
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                c_chunks = tuple(chunksizes.get(cell_dim, (grid.lon.size,)))
                da_out = dask_mask_unstructured(
                    prep_use,
                    grid,
                    mode="3d_bool",
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords=region_coords,
                    cell_chunks=c_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
            if grid.kind == "healpix":
                assert grid.healpix_nside is not None
                active_idx = (
                    self._prepared.active_healpix_regions(
                        grid.healpix_nside,
                        nest=grid.healpix_nest,
                        cell_ids=grid.healpix_cell_ids,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                    if drop
                    else None
                )
                prep_use, region_coords = self._resolve_active_subset(active_idx)
                cell_dim = grid.dims[0]
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                n_cells = (
                    int(grid.healpix_cell_ids.size)
                    if grid.healpix_cell_ids is not None
                    else 12 * grid.healpix_nside * grid.healpix_nside
                )
                c_chunks = tuple(chunksizes.get(cell_dim, (n_cells,)))
                da_out = dask_mask_healpix(
                    prep_use,
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    cell_dim=cell_dim,
                    coords=grid.coords,
                    mode="3d_bool",
                    edge_rule=eff_edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords=region_coords,
                    cell_chunks=c_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out

        if sparse:
            if grid.kind != "rectilinear":
                raise NotImplementedError("sparse=True currently supports 1D rectilinear grids")
            raw_sp = self._prepared.mask_rectilinear_3d_sparse(
                _rectilinear_eval_lon(grid),
                grid.lat,
                fractional=False,
                area_mode=area_mode_eff,
                edge_rule=eff_edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
                min_frac=mf,
            )
            return self._wrap_sparse_mask_3d(raw_sp, grid=grid, drop=drop, as_numpy=as_numpy)

        if bitpacked:
            bp_indices: list[int]
            if grid.kind == "healpix":
                assert grid.healpix_nside is not None
                if drop:
                    bp_indices, packed_arr = self._prepared.mask_healpix_3d_bitpacked_active(
                        grid.healpix_nside,
                        nest=grid.healpix_nest,
                        cell_ids=grid.healpix_cell_ids,
                        edge_rule=eff_edge_rule,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                else:
                    bp_indices = list(range(len(self)))
                    packed_arr = self._prepared.mask_healpix_3d_bitpacked(
                        grid.healpix_nside,
                        nest=grid.healpix_nest,
                        cell_ids=grid.healpix_cell_ids,
                        edge_rule=eff_edge_rule,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
            elif grid.kind == "rectilinear":
                rect_lon = _rectilinear_eval_lon(grid)
                lon_fin = np.isfinite(rect_lon)
                lat_fin = np.isfinite(grid.lat)
                all_fin = bool(np.all(lon_fin)) and bool(np.all(lat_fin))
                lo_use = rect_lon if all_fin else np.ascontiguousarray(rect_lon[lon_fin], dtype=np.float64)
                la_use = grid.lat if all_fin else np.ascontiguousarray(grid.lat[lat_fin], dtype=np.float64)
                if not all_fin and (lo_use.size == 0 or la_use.size == 0):
                    bp_indices = [] if drop else list(range(len(self)))
                    n_b = (len(bp_indices) + 7) // 8
                    packed_arr = np.zeros((n_b, grid.lat.size, rect_lon.size), dtype=np.uint8)
                else:
                    if drop:
                        bp_indices, sub_bp = self._prepared.mask_rectilinear_3d_bitpacked_active(
                            lo_use,
                            la_use,
                            area_mode=area_mode_eff,
                            edge_rule=eff_edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            min_frac=mf,
                        )
                    else:
                        bp_indices = list(range(len(self)))
                        sub_bp = self._prepared.mask_rectilinear_3d_bitpacked(
                            lo_use,
                            la_use,
                            area_mode=area_mode_eff,
                            edge_rule=eff_edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            min_frac=mf,
                        )
                    if all_fin:
                        packed_arr = sub_bp
                    else:
                        packed_arr = np.zeros((sub_bp.shape[0], grid.lat.size, grid.lon.size), dtype=np.uint8)
                        ri = np.flatnonzero(lat_fin)
                        ci = np.flatnonzero(lon_fin)
                        packed_arr[:, ri[:, None], ci[None, :]] = sub_bp
            elif grid.kind == "curvilinear":
                if drop:
                    bp_indices, packed_arr = self._prepared.mask_curvilinear_3d_bitpacked_active(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                else:
                    bp_indices = list(range(len(self)))
                    packed_arr = self._prepared.mask_curvilinear_3d_bitpacked(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
            else:
                if drop:
                    bp_indices, packed_arr = self._prepared.mask_unstructured_3d_bitpacked_active(
                        grid.lon,
                        grid.lat,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                else:
                    bp_indices = list(range(len(self)))
                    packed_arr = self._prepared.mask_unstructured_3d_bitpacked(
                        grid.lon,
                        grid.lat,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                if grid.kind == "nd" and grid.spatial_shape is not None:
                    packed_arr = packed_arr.reshape((packed_arr.shape[0], *grid.spatial_shape))

            return BitpackedMask3D(
                packed_arr,
                len(bp_indices),
                numbers=[self._numbers[i] for i in bp_indices],
                abbrevs=[self._abbrevs[i] for i in bp_indices],
                names=[self._names[i] for i in bp_indices],
                grid=grid,
                is_xarray=bool(grid.is_xarray if as_numpy is None else (not as_numpy)),
            )

        keep_indices: list[int]
        if grid.kind == "healpix":
            assert grid.healpix_nside is not None
            if drop:
                keep_indices, arr = self._prepared.mask_healpix_3d_bool_active(
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    edge_rule=eff_edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                keep_indices = list(range(len(self)))
                arr = self._prepared.mask_healpix_3d_bool(
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    edge_rule=eff_edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
        elif grid.kind == "rectilinear":
            rect_lon = _rectilinear_eval_lon(grid)
            lon_fin = np.isfinite(rect_lon)
            lat_fin = np.isfinite(grid.lat)
            all_fin = bool(np.all(lon_fin)) and bool(np.all(lat_fin))
            lo_use = rect_lon if all_fin else np.ascontiguousarray(rect_lon[lon_fin], dtype=np.float64)
            la_use = grid.lat if all_fin else np.ascontiguousarray(grid.lat[lat_fin], dtype=np.float64)
            if not all_fin and (lo_use.size == 0 or la_use.size == 0):
                keep_indices = [] if drop else list(range(len(self)))
                arr = np.zeros((len(keep_indices), grid.lat.size, rect_lon.size), dtype=bool)
            else:
                if drop:
                    keep_indices, sub = self._prepared.mask_rectilinear_3d_bool_active(
                        lo_use,
                        la_use,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                else:
                    keep_indices = list(range(len(self)))
                    sub = self._prepared.mask_rectilinear_3d_bool(
                        lo_use,
                        la_use,
                        area_mode=area_mode_eff,
                        edge_rule=eff_edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        min_frac=mf,
                    )
                if all_fin:
                    arr = sub
                else:
                    arr = np.zeros((len(keep_indices), grid.lat.size, grid.lon.size), dtype=bool)
                    ri = np.flatnonzero(lat_fin)
                    ci = np.flatnonzero(lon_fin)
                    arr[:, ri[:, None], ci[None, :]] = sub
        elif grid.kind == "curvilinear":
            if drop:
                keep_indices, arr = self._prepared.mask_curvilinear_3d_bool_active(
                    grid.lon,
                    grid.lat,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            else:
                keep_indices = list(range(len(self)))
                arr = self._prepared.mask_curvilinear_3d_bool(
                    grid.lon,
                    grid.lat,
                    area_mode=area_mode_eff,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
        else:
            if drop:
                keep_indices, arr = self._prepared.mask_unstructured_3d_bool_active(
                    grid.lon,
                    grid.lat,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                keep_indices = list(range(len(self)))
                arr = self._prepared.mask_unstructured_3d_bool(
                    grid.lon,
                    grid.lat,
                    edge_rule=eff_edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            if grid.kind == "nd" and grid.spatial_shape is not None:
                arr = arr.reshape((arr.shape[0], *grid.spatial_shape))

        if as_numpy is True:
            return arr
        if grid.is_xarray or as_numpy is False:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_3d_mask_xarray(
                    xr,
                    arr,
                    grid,
                    numbers=[self._numbers[i] for i in keep_indices],
                    abbrevs=[self._abbrevs[i] for i in keep_indices],
                    names=[self._names[i] for i in keep_indices],
                    index_coords=index_coords,
                )
        return arr

    def _mask_healpix_2d_array(
        self,
        nside: int,
        *,
        nest: bool,
        cell_ids: NDArray[np.uint64] | None,
        req_dtype: str,
        map_numbers: bool = True,
        fill_value: int,
        edge_rule: str,
        use_ov_res: bool,
        parallel: bool,
    ) -> NDArray[Any]:
        if req_dtype == "int16":
            return self._prepared.mask_healpix_i16(
                nside,
                nest=nest,
                cell_ids=cell_ids,
                map_numbers=map_numbers,
                fill_value=fill_value,
                edge_rule=edge_rule,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        if req_dtype == "int32":
            return self._prepared.mask_healpix_i32(
                nside,
                nest=nest,
                cell_ids=cell_ids,
                map_numbers=map_numbers,
                fill_value=fill_value,
                edge_rule=edge_rule,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        return self._prepared.mask_healpix_f64(
            nside,
            nest=nest,
            cell_ids=cell_ids,
            map_numbers=map_numbers,
            edge_rule=edge_rule,
            use_overlap_resolution=use_ov_res,
            parallel=parallel,
        )

    def mask_healpix(
        self,
        nside: int,
        *,
        nest: bool = True,
        cell_ids: Any = None,
        dtype: Any = None,
        fill_value: int = -1,
        flag: str | None = "abbrevs",
        name: str | None = None,
        edge_rule: str = "regionmask",
        overlap: bool | None = None,
        as_numpy: bool | None = None,
        chunks: int | tuple[int, ...] | None = None,
    ) -> Any:
        """Create a 1D HEALPix region mask directly from ``nside`` without allocating ``lon``/``lat``."""
        effective_overlap = self.overlap if overlap is None else bool(overlap)
        if effective_overlap:
            raise ValueError(
                "Creating a 1D/2D mask with overlapping regions yields ambiguous results. "
                "Use mask_3D() instead, or pass overlap=False to force overlap resolution."
            )
        opts = get_options()
        eff_mask_name = opts["mask_2d_name"] if name is None else name
        if not isinstance(eff_mask_name, str) or not eff_mask_name:
            raise ValueError(f"mask name must be a non-empty string, got {eff_mask_name!r}")
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)
        req_dtype, eff_fill = _normalize_mask_dtype(dtype, self._numbers, fill_value)
        is_str_dtype = req_dtype == "str"
        if is_str_dtype:
            if flag in ("abbrevs", None):
                str_labels = tuple(self._abbrevs)
            elif flag == "names":
                str_labels = tuple(self._names)
            else:
                raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")
        else:
            str_labels = None
        ids_np = (
            None
            if cell_ids is None
            else np.ascontiguousarray(np.asarray(_unwrap_array_data(cell_ids)), dtype=np.uint64)
        )

        if chunks is not None and as_numpy is not True:
            coords = {"cell_ids": ("cell", ids_np)} if ids_np is not None else {}
            return dask_mask_healpix(
                self._prepared,
                int(nside),
                nest=bool(nest),
                cell_ids=ids_np,
                cell_dim="cell",
                coords=coords,
                mode="2d",
                map_numbers=not is_str_dtype,
                fill_value=eff_fill,
                dtype=req_dtype,
                edge_rule=edge_rule,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
                str_labels=str_labels,
                cell_chunks=chunks,
                name=eff_mask_name,
            )

        arr = self._mask_healpix_2d_array(
            int(nside),
            nest=bool(nest),
            cell_ids=ids_np,
            req_dtype="int32" if is_str_dtype else req_dtype,
            map_numbers=not is_str_dtype,
            fill_value=-1 if is_str_dtype else eff_fill,
            edge_rule=edge_rule,
            use_ov_res=use_ov_res,
            parallel=parallel,
        )
        if is_str_dtype:
            lut = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
            arr = lut[arr]
        if as_numpy is False:
            xr = _try_import_xarray()
            if xr is not None:
                grid = GridCoords(
                    kind="healpix",
                    lon=np.empty(0, dtype=np.float64),
                    lat=np.empty(0, dtype=np.float64),
                    dims=("cell",),
                    coords={"cell_ids": ("cell", ids_np)} if ids_np is not None else {},
                    is_xarray=True,
                    is_dask=False,
                    spatial_shape=(arr.size,),
                    healpix_nside=int(nside),
                    healpix_nest=bool(nest),
                    healpix_cell_ids=ids_np,
                )
                return _wrap_2d_mask_xarray(
                    xr,
                    arr,
                    grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    flag=flag,
                    name=eff_mask_name,
                    fill_value=None if req_dtype in ("float64", "str") else eff_fill,
                )
        return arr

    def mask_3D_frac(
        self,
        lon_or_obj: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        drop: bool = True,
        area_mode: str = "spherical",
        wrap_lon: bool | int | None = None,
        edge_rule: str = "regionmask",
        use_cf: bool | None = None,
        overlap: bool | None = None,
        dtype: Any = "float32",
        sparse: bool = False,
        as_numpy: bool | None = None,
        index_coords: bool = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute exact analytical cell-polygon fractional overlap in ``[0.0, 1.0]``."""
        opts = get_options()
        parallel = bool(opts["parallel"])
        use_ov_res = self._overlap_resolution_without_detection(overlap)

        is_f64 = dtype in ("float64", np.float64, float)
        if not is_f64 and dtype not in ("float32", np.float32, None):
            raise ValueError(f"Unsupported fractional mask dtype {dtype!r}")

        is_dask_input = (
            lat is None
            and lon_b is None
            and lat_b is None
            and not sparse
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        )

        if lon_or_obj is None and lat is None and lon_b is not None and lat_b is not None:
            lb_raw = np.ascontiguousarray(
                _as_f64_contiguous(_unwrap_array_data(lon_b), "lon_b", allow_nonfinite=True),
                dtype=np.float64,
            )
            pb_raw = np.ascontiguousarray(
                _as_f64_contiguous(_unwrap_array_data(lat_b), "lat_b", allow_nonfinite=True),
                dtype=np.float64,
            )
            if (
                lb_raw.ndim == 2
                and pb_raw.ndim == 2
                and lb_raw.shape == pb_raw.shape
                and lb_raw.shape[1] != 2
            ):
                lb_arr: NDArray[np.float64] | None = lb_raw
                pb_arr: NDArray[np.float64] | None = pb_raw
                with np.errstate(invalid="ignore"):
                    lb_min = float(np.nanmin(lb_raw))
                    lb_max = float(np.nanmax(lb_raw))
                    pb_min = float(np.nanmin(pb_raw))
                    pb_max = float(np.nanmax(pb_raw))
                is_geo_bounds = (
                    np.isfinite(lb_min)
                    and np.isfinite(lb_max)
                    and np.isfinite(pb_min)
                    and np.isfinite(pb_max)
                    and lb_min >= -360.001
                    and lb_max <= 360.001
                    and pb_min >= -90.001
                    and pb_max <= 90.001
                )
                if is_geo_bounds:
                    lb00 = lb_raw[:-1, :-1]
                    dl01 = ((lb_raw[:-1, 1:] - lb00 + 180.0) % 360.0) - 180.0
                    dl10 = ((lb_raw[1:, :-1] - lb00 + 180.0) % 360.0) - 180.0
                    dl11 = ((lb_raw[1:, 1:] - lb00 + 180.0) % 360.0) - 180.0
                    cen_lon = ((lb00 + 0.25 * (dl01 + dl10 + dl11) + 180.0) % 360.0) - 180.0
                else:
                    cen_lon = 0.25 * (lb_raw[:-1, :-1] + lb_raw[:-1, 1:] + lb_raw[1:, :-1] + lb_raw[1:, 1:])
                cen_lat = 0.25 * (pb_raw[:-1, :-1] + pb_raw[:-1, 1:] + pb_raw[1:, :-1] + pb_raw[1:, 1:])
                grid = extract_grid_coords(cen_lon, cen_lat, use_cf=use_cf)
            else:
                cen_lon_1d = _centers_from_1d_bounds(lb_raw, "lon_b")
                cen_lat_1d = _centers_from_1d_bounds(pb_raw, "lat_b")
                grid = extract_grid_coords(cen_lon_1d, cen_lat_1d, use_cf=use_cf)
                lb_arr = normalize_1d_bounds(lon_b, grid.lon.size, "lon_b")
                pb_arr = normalize_1d_bounds(lat_b, grid.lat.size, "lat_b")
        else:
            grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf)
            lb_arr, pb_arr = _resolve_grid_bounds(grid, lon_or_obj, lon_b, lat_b, use_cf)

        grid, wrap, lb_arr, pb_arr = self._prepare_grid_for_regions(
            grid,
            grid_crs=grid_crs,
            wrap_lon=wrap_lon,
            lon_b=lb_arr,
            lat_b=pb_arr,
            infer_bounds_if_transformed=True,
        )

        if is_dask_input and lb_arr is None and pb_arr is None:
            if grid.kind == "rectilinear":
                active_idx: list[int] | None = None
                if drop:
                    rect_lon = _rectilinear_eval_lon(grid)
                    lon_fin = np.isfinite(rect_lon)
                    lat_fin = np.isfinite(grid.lat)
                    all_fin = bool(np.all(lon_fin)) and bool(np.all(lat_fin))
                    lo_use = (
                        rect_lon if all_fin else np.ascontiguousarray(rect_lon[lon_fin], dtype=np.float64)
                    )
                    la_use = (
                        grid.lat if all_fin else np.ascontiguousarray(grid.lat[lat_fin], dtype=np.float64)
                    )
                    if lo_use.size == 0 or la_use.size == 0:
                        active_idx = []
                    else:
                        lo_use, _, _ = _sort_rectilinear_lon(lo_use)
                        active_idx = self._prepared.active_rectilinear_frac_regions(
                            lo_use,
                            la_use,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            f64=is_f64,
                        )
                prep_use, region_coords = self._resolve_active_subset(active_idx)
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lat.size,))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.size,))),
                )
                da_out = dask_mask_rectilinear(
                    prep_use,
                    grid.lon_source,
                    grid.lat_source,
                    lon_values=_rectilinear_eval_lon(grid),
                    mode="3d_frac",
                    dtype="float64" if is_f64 else "float32",
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords=region_coords,
                    spatial_chunks=spatial_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
            if grid.kind == "curvilinear":
                active_idx = (
                    self._prepared.active_curvilinear_frac_regions(
                        lon=grid.lon,
                        lat=grid.lat,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        f64=is_f64,
                    )
                    if drop
                    else None
                )
                prep_use, region_coords = self._resolve_active_subset(active_idx)
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lon.shape[0],))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.shape[1],))),
                )
                da_out = dask_mask_curvilinear(
                    prep_use,
                    grid,
                    mode="3d_frac",
                    dtype="float64" if is_f64 else "float32",
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords=region_coords,
                    spatial_chunks=spatial_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out

        if grid.kind not in ("rectilinear", "curvilinear"):
            raise NotImplementedError(
                f"Analytical mask_3D_frac supports 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
            )

        if sparse:
            if grid.kind != "rectilinear":
                raise NotImplementedError(
                    "sparse=True fractional mask currently supports 1D rectilinear grids"
                )
            raw_sp = self._prepared.mask_rectilinear_3d_sparse(
                _rectilinear_eval_lon(grid),
                grid.lat,
                fractional=True,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
                lon_b=lb_arr,
                lat_b=pb_arr,
            )
            return self._wrap_sparse_mask_3d(raw_sp, grid=grid, drop=drop, as_numpy=as_numpy)

        if grid.kind == "rectilinear":
            rect_lon = _rectilinear_eval_lon(grid)
            lon_fin = np.isfinite(rect_lon)
            lat_fin = np.isfinite(grid.lat)
            all_fin = bool(np.all(lon_fin)) and bool(np.all(lat_fin))
            lo_use = rect_lon if all_fin else np.ascontiguousarray(rect_lon[lon_fin], dtype=np.float64)
            la_use = grid.lat if all_fin else np.ascontiguousarray(grid.lat[lat_fin], dtype=np.float64)
            lb_use = lb_arr if all_fin else _filter_1d_bounds(lb_arr, lon_fin)
            pb_use = pb_arr if all_fin else _filter_1d_bounds(pb_arr, lat_fin)
            lo_use, lb_use, lon_order = _sort_rectilinear_lon(lo_use, lb_use)
            out_np_dtype: Any = np.float64 if is_f64 else np.float32
            arr: NDArray[Any]
            sub: NDArray[Any]
            if not all_fin and (lo_use.size == 0 or la_use.size == 0):
                keep_indices = [] if drop else list(range(len(self)))
                arr = np.zeros((len(keep_indices), grid.lat.size, grid.lon.size), dtype=out_np_dtype)
            else:
                if drop:
                    if is_f64:
                        keep_indices, sub = self._prepared.mask_rectilinear_3d_frac_f64_active(
                            lo_use,
                            la_use,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            lon_b=lb_use,
                            lat_b=pb_use,
                        )
                    else:
                        keep_indices, sub = self._prepared.mask_rectilinear_3d_frac_active(
                            lo_use,
                            la_use,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            lon_b=lb_use,
                            lat_b=pb_use,
                        )
                else:
                    keep_indices = list(range(len(self)))
                    if is_f64:
                        sub = self._prepared.mask_rectilinear_3d_frac_f64(
                            lo_use,
                            la_use,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            lon_b=lb_use,
                            lat_b=pb_use,
                        )
                    else:
                        sub = self._prepared.mask_rectilinear_3d_frac(
                            lo_use,
                            la_use,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap,
                            use_overlap_resolution=use_ov_res,
                            parallel=parallel,
                            lon_b=lb_use,
                            lat_b=pb_use,
                        )
                if lon_order is not None:
                    unsorted = np.empty_like(sub)
                    unsorted[:, :, lon_order] = sub
                    sub = unsorted
                if all_fin:
                    arr = sub
                else:
                    arr = np.zeros((len(keep_indices), grid.lat.size, grid.lon.size), dtype=out_np_dtype)
                    ri = np.flatnonzero(lat_fin)
                    ci = np.flatnonzero(lon_fin)
                    arr[:, ri[:, None], ci[None, :]] = sub
        else:
            if drop:
                if is_f64:
                    keep_indices, arr_curv = self._prepared.mask_curvilinear_3d_frac_f64_active(
                        grid.lon,
                        grid.lat,
                        lon_b=lb_arr,
                        lat_b=pb_arr,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                    arr = arr_curv
                else:
                    keep_indices, arr_curv32 = self._prepared.mask_curvilinear_3d_frac_active(
                        grid.lon,
                        grid.lat,
                        lon_b=lb_arr,
                        lat_b=pb_arr,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                    arr = arr_curv32
            else:
                keep_indices = list(range(len(self)))
                if is_f64:
                    arr = self._prepared.mask_curvilinear_3d_frac_f64(
                        grid.lon,
                        grid.lat,
                        lon_b=lb_arr,
                        lat_b=pb_arr,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                else:
                    arr_curv32 = self._prepared.mask_curvilinear_3d_frac(
                        grid.lon,
                        grid.lat,
                        lon_b=lb_arr,
                        lat_b=pb_arr,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                    arr = arr_curv32

        if as_numpy is True:
            return arr
        if grid.is_xarray or as_numpy is False:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_3d_mask_xarray(
                    xr,
                    arr,
                    grid,
                    numbers=[self._numbers[i] for i in keep_indices],
                    abbrevs=[self._abbrevs[i] for i in keep_indices],
                    names=[self._names[i] for i in keep_indices],
                    index_coords=index_coords,
                )
        return arr

    def mask_3D_frac_approx(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        drop: bool = True,
        wrap_lon: bool | int | None = None,
        use_cf: bool | None = None,
        *,
        overlap: bool | None = None,
        dtype: Any = "float64",
        as_numpy: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Drop-in alias using exact analytical ``mask_3D_frac`` (zero 10x10 supersampling bloat)."""
        return self.mask_3D_frac(
            lon_or_obj,
            lat,
            drop=drop,
            area_mode="planar",
            wrap_lon=wrap_lon,
            use_cf=use_cf,
            overlap=overlap,
            dtype=dtype,
            as_numpy=as_numpy,
            index_coords=index_coords,
        )

    # ------------------------------------------------------------------
    # Fused Regional Reductions (`compile_reducer` / `regional_mean` / `regional_sum` / `regional_count`)
    # ------------------------------------------------------------------

    def _compile_reducer_from_grid(
        self,
        grid: GridCoords,
        *,
        lon_b: NDArray[np.float64] | None = None,
        lat_b: NDArray[np.float64] | None = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        grid_crs: Any = None,
        pre_validated: bool = False,
    ) -> ReductionPlan:
        opts = get_options()
        parallel = bool(opts["parallel"])
        use_ov_res = self._overlap_resolution_without_detection(overlap)
        lb_arr = lon_b
        pb_arr = lat_b
        if pre_validated:
            wrap = self._resolve_wrap_lon(wrap_lon)
        else:
            use_bounds_xform = bool(fractional or (isinstance(weights, str) and weights.lower() == "area"))
            grid, wrap, lb_arr, pb_arr = self._prepare_grid_for_regions(
                grid,
                grid_crs=grid_crs,
                wrap_lon=wrap_lon,
                lon_b=lb_arr,
                lat_b=pb_arr,
                infer_bounds_if_transformed=use_bounds_xform,
            )

        if grid.kind == "rectilinear" and (
            not np.all(np.isfinite(grid.lon)) or not np.all(np.isfinite(grid.lat))
        ):
            lon2d, lat2d = np.meshgrid(grid.lon, grid.lat)
            grid = GridCoords(
                kind="curvilinear",
                lon=np.ascontiguousarray(lon2d, dtype=np.float64),
                lat=np.ascontiguousarray(lat2d, dtype=np.float64),
                dims=grid.dims,
                coords=grid.coords,
                is_xarray=grid.is_xarray,
                is_dask=grid.is_dask,
                lon_source=grid.lon_source,
                lat_source=grid.lat_source,
                spatial_shape=(grid.lat.size, grid.lon.size),
            )
            lb_arr = None
            pb_arr = None

        use_cell_area = isinstance(weights, str) and weights.lower() == "area"
        w_norm, cos_lat, eff_frac, eff_area_mode = _normalize_weights_for_grid(
            weights, grid, fractional, area_mode
        )
        w_np: NDArray[Any] | None = None
        if w_norm is not None:
            w_raw = _unwrap_array_data(w_norm)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_np = _coerce_weights_np(w_raw)
            if grid.kind == "nd" and w_np.ndim > 1:
                w_np = np.ascontiguousarray(w_np.ravel())

        if grid.kind == "healpix":
            assert grid.healpix_nside is not None
            rs_plan = self._prepared.compile_healpix_plan(
                grid.healpix_nside,
                nest=grid.healpix_nest,
                cell_ids=grid.healpix_cell_ids,
                weights=w_np,
                cos_lat=cos_lat,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        elif grid.kind == "rectilinear":
            rs_plan = self._prepared.compile_rectilinear_plan(
                _rectilinear_eval_lon(grid),
                grid.lat,
                weights=w_np,
                fractional=eff_frac,
                cos_lat=cos_lat,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
                lon_b=lb_arr,
                lat_b=pb_arr,
            )
        elif grid.kind == "curvilinear":
            if eff_frac:
                lb_2d = lb_arr if (lb_arr is not None and lb_arr.ndim == 2) else None
                pb_2d = pb_arr if (pb_arr is not None and pb_arr.ndim == 2) else None
                rs_plan = self._prepared.compile_curvilinear_frac_plan(
                    grid.lon,
                    grid.lat,
                    lon_b=lb_2d,
                    lat_b=pb_2d,
                    weights=w_np,
                    cos_lat=cos_lat,
                    use_cell_area=use_cell_area,
                    area_mode=eff_area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                rs_plan = self._prepared.compile_curvilinear_plan(
                    grid.lon,
                    grid.lat,
                    weights=w_np,
                    cos_lat=cos_lat,
                    area_mode=eff_area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
        else:
            if eff_frac:
                raise NotImplementedError(
                    "Analytical fractional reduction is currently supported on 1D rectilinear and 2D curvilinear grids"
                )
            rs_plan = self._prepared.compile_unstructured_plan(
                grid.lon,
                grid.lat,
                weights=w_np,
                cos_lat=cos_lat,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )

        return ReductionPlan(
            self,
            rs_plan,
            grid,
            weights_np=w_np,
            cos_lat=cos_lat,
            fractional=eff_frac,
            area_mode=eff_area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap,
            use_overlap_resolution=use_ov_res,
            lon_b=lb_arr,
            lat_b=pb_arr,
        )

    def compile_reducer(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        grid_crs: Any = None,
    ) -> ReductionPlan:
        """Compile a reusable :class:`ReductionPlan` for repeated regional reductions on a grid."""
        grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
        lb_arr, pb_arr = _resolve_grid_bounds(grid, lon_or_obj, lon_b, lat_b, use_cf)
        return self._compile_reducer_from_grid(
            grid,
            lon_b=lb_arr,
            lat_b=pb_arr,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            grid_crs=grid_crs,
        )

    def _reduce_dataset(
        self,
        ds: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        kind: str,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        xr = _require_xarray()
        if not ds.data_vars:
            return xr.Dataset({}, attrs=dict(ds.attrs))

        opts = get_options()
        parallel = bool(opts["parallel"])
        use_ov_res = self._overlap_resolution_without_detection(overlap)
        use_cell_area = isinstance(weights, str) and weights.lower() == "area"
        infer_b_xform = bool(fractional or use_cell_area)

        out_vars: dict[Any, Any] = {}
        # Group variables sharing identical spatial (kind, dims, lon_var_id, lat_var_id)
        # so ONE ReductionPlan is compiled and reused across all variables in the group.
        groups: dict[tuple[Any, ...], dict[str, Any]] = {}

        explicit_grid: GridCoords | None = None
        explicit_wrap: bool | None = None
        explicit_lb: NDArray[np.float64] | None = None
        explicit_pb: NDArray[np.float64] | None = None
        if lon is not None or lat is not None:
            raw_grid = extract_grid_coords(lon, lat, use_cf=use_cf, unstructured=unstructured)
            lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, ds, lon_b, lat_b, use_cf)
            explicit_grid, explicit_wrap, explicit_lb, explicit_pb = self._prepare_grid_for_regions(
                raw_grid,
                grid_crs=grid_crs,
                wrap_lon=wrap_lon,
                lon_b=lb_raw,
                lat_b=pb_raw,
                infer_bounds_if_transformed=infer_b_xform,
            )

        for vname, da in ds.data_vars.items():
            if explicit_grid is not None:
                if not all(d in da.dims for d in explicit_grid.dims):
                    out_vars[vname] = da
                    continue
                gkey: tuple[Any, ...] = ("explicit",)
                if gkey not in groups:
                    assert explicit_wrap is not None
                    groups[gkey] = {
                        "grid": explicit_grid,
                        "wrap": explicit_wrap,
                        "lon_b": explicit_lb,
                        "lat_b": explicit_pb,
                        "vars": [],
                    }
                groups[gkey]["vars"].append((vname, da))
            else:
                hp_grid = None
                try:
                    lon_obj, lat_obj = detect_coord_pair(da, use_cf=use_cf)
                except KeyError:
                    hp_grid = detect_healpix_grid(da)
                    if hp_grid is None:
                        out_vars[vname] = da
                        continue

                if hp_grid is not None:
                    spatial_dims = hp_grid.dims
                    if not all(d in da.dims for d in spatial_dims):
                        out_vars[vname] = da
                        continue
                    gkey = (
                        "healpix",
                        spatial_dims,
                        hp_grid.healpix_nside,
                        hp_grid.healpix_nest,
                        id(hp_grid.lon_source) if hp_grid.lon_source is not None else None,
                    )
                    if gkey not in groups:
                        hp_prep, hp_wrap, _, _ = self._prepare_grid_for_regions(
                            hp_grid, grid_crs=grid_crs, wrap_lon=wrap_lon
                        )
                        groups[gkey] = {
                            "grid": hp_prep,
                            "wrap": hp_wrap,
                            "lon_b": None,
                            "lat_b": None,
                            "vars": [],
                        }
                    groups[gkey]["vars"].append((vname, da))
                    out_vars[vname] = None
                    continue

                if lon_obj.ndim == 1 and lat_obj.ndim == 1:
                    is_unstr = unstructured or (
                        lon_obj.dims == lat_obj.dims
                        and (lon_obj.name != lon_obj.dims[0] or lat_obj.name != lat_obj.dims[0])
                    )
                    if is_unstr:
                        spatial_dims = tuple(str(d) for d in lon_obj.dims)
                        gkind = "unstructured"
                    else:
                        spatial_dims = (str(lat_obj.dims[0]), str(lon_obj.dims[0]))
                        gkind = "rectilinear"
                elif lon_obj.ndim == 2 and lat_obj.ndim == 2:
                    spatial_dims = tuple(str(d) for d in lat_obj.dims)
                    gkind = "curvilinear"
                elif lon_obj.ndim >= 3 and lon_obj.shape == lat_obj.shape:
                    spatial_dims = tuple(str(d) for d in lat_obj.dims)
                    gkind = "nd"
                else:
                    out_vars[vname] = da
                    continue

                if not all(d in da.dims for d in spatial_dims):
                    out_vars[vname] = da
                    continue

                lon_var = getattr(lon_obj, "variable", lon_obj)
                lat_var = getattr(lat_obj, "variable", lat_obj)
                gkey = (gkind, spatial_dims, id(lon_var), id(lat_var))
                if gkey not in groups:
                    raw_grid = extract_grid_coords(lon_obj, lat_obj, use_cf=use_cf, unstructured=unstructured)
                    lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, ds, lon_b, lat_b, use_cf)
                    grid, g_wrap, g_lb, g_pb = self._prepare_grid_for_regions(
                        raw_grid,
                        grid_crs=grid_crs,
                        wrap_lon=wrap_lon,
                        lon_b=lb_raw,
                        lat_b=pb_raw,
                        infer_bounds_if_transformed=infer_b_xform,
                    )
                    groups[gkey] = {
                        "grid": grid,
                        "wrap": g_wrap,
                        "lon_b": g_lb,
                        "lat_b": g_pb,
                        "refs": (lon_var, lat_var),
                        "vars": [],
                    }
                groups[gkey]["vars"].append((vname, da))

            out_vars[vname] = None  # placeholder to preserve variable order

        if not groups:
            raise ValueError("No variables in Dataset contain matching spatial coordinates and dimensions")

        reg_coords = _build_region_coords(self, include_metadata=include_metadata)

        for grp in groups.values():
            grid = grp["grid"]
            g_wrap = grp["wrap"]
            g_lb = grp.get("lon_b")
            g_pb = grp.get("lat_b")
            ordered_items = [(vname, da, *_order_xarray_for_grid(da, grid)) for vname, da in grp["vars"]]
            all_multi_dask = not drop and all(
                is_dask_collection(da_ord) and _is_multi_spatial_chunk(da_ord, grid)
                for _, _, da_ord, _ in ordered_items
            )
            if all_multi_dask:
                w_norm, cos_lat, eff_frac, eff_area_mode = _normalize_weights_for_grid(
                    weights, grid, fractional, area_mode
                )
                w_is_dask = w_norm is not None and is_dask_collection(w_norm)
                shared_chunk_cache: dict[tuple[Any, ...], Any] = {}
                shared_rs_plan = (
                    self._compile_reducer_from_grid(
                        grid,
                        lon_b=g_lb,
                        lat_b=g_pb,
                        weights=weights,
                        fractional=fractional,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=g_wrap,
                        overlap=overlap,
                        pre_validated=True,
                    )._rs_plan
                    if (grid.kind in ("rectilinear", "curvilinear") and eff_frac and not w_is_dask)
                    else None
                )
                for vname, _, da_ord, _ in ordered_items:
                    da_arg = (
                        da_ord.chunk({d: -1 for d in grid.dims})
                        if kind in ("skew", "kurtosis", "weight_sum")
                        and _is_multi_spatial_chunk(da_ord, grid)
                        else da_ord
                    )
                    out_vars[vname] = dask_reduce(
                        self._prepared,
                        da_arg,
                        grid,
                        kind=kind,
                        weights=w_norm,
                        cos_lat=cos_lat,
                        use_cell_area=use_cell_area,
                        fractional=eff_frac,
                        area_mode=eff_area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=g_wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        ddof=ddof,
                        q=q,
                        min_valid_frac=mvf,
                        region_coords=reg_coords,
                        rs_plan=shared_rs_plan,
                        chunk_cache=shared_chunk_cache,
                        lon_b=g_lb,
                        lat_b=g_pb,
                    )
            else:
                plan = self._compile_reducer_from_grid(
                    grid,
                    lon_b=g_lb,
                    lat_b=g_pb,
                    weights=weights,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=g_wrap,
                    overlap=overlap,
                    pre_validated=True,
                )
                for vname, orig_da, da_ord, lead_dims in ordered_items:
                    out_vars[vname] = plan._reduce_ordered_da(
                        da_ord,
                        lead_dims,
                        orig_da=orig_da,
                        kind=kind,
                        drop=drop,
                        ddof=ddof,
                        q=q,
                        min_valid_frac=mvf,
                        include_metadata=include_metadata,
                    )

        ds_out = xr.Dataset(out_vars, attrs=dict(ds.attrs))
        return set_region_indexes(ds_out) if index_coords else ds_out

    def _reduce(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        kind: str,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        ddof: int = 0,
        q: float | None = None,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        opts = get_options()
        parallel = bool(opts["parallel"])
        use_ov_res = self._overlap_resolution_without_detection(overlap)
        use_cell_area = isinstance(weights, str) and weights.lower() == "area"
        infer_b_xform = bool(fractional or use_cell_area)

        is_xr = is_xarray_object(data)
        if is_xr:
            if hasattr(data, "data_vars"):
                return self._reduce_dataset(
                    data,
                    lon=lon,
                    lat=lat,
                    kind=kind,
                    lon_b=lon_b,
                    lat_b=lat_b,
                    weights=weights,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    overlap=overlap,
                    use_cf=use_cf,
                    unstructured=unstructured,
                    drop=drop,
                    ddof=ddof,
                    q=q,
                    min_valid_frac=mvf,
                    index_coords=index_coords,
                    include_metadata=include_metadata,
                    grid_crs=grid_crs,
                )

            grid_src = data if (lon is None and lat is None) else lon
            raw_grid = extract_grid_coords(
                grid_src,
                lat,
                use_cf=use_cf,
                unstructured=unstructured,
            )
            lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, grid_src, lon_b, lat_b, use_cf)
            grid, wrap, lb_arr, pb_arr = self._prepare_grid_for_regions(
                raw_grid,
                grid_crs=grid_crs,
                wrap_lon=wrap_lon,
                lon_b=lb_raw,
                lat_b=pb_raw,
                infer_bounds_if_transformed=infer_b_xform,
            )
            if grid.kind == "rectilinear" and (
                not np.all(np.isfinite(grid.lon)) or not np.all(np.isfinite(grid.lat))
            ):
                lon2d, lat2d = np.meshgrid(grid.lon, grid.lat)
                grid = GridCoords(
                    kind="curvilinear",
                    lon=np.ascontiguousarray(lon2d, dtype=np.float64),
                    lat=np.ascontiguousarray(lat2d, dtype=np.float64),
                    dims=grid.dims,
                    coords=grid.coords,
                    is_xarray=grid.is_xarray,
                    is_dask=grid.is_dask,
                    lon_source=grid.lon_source,
                    lat_source=grid.lat_source,
                    spatial_shape=(grid.lat.size, grid.lon.size),
                )
                lb_arr = None
                pb_arr = None
            da_ordered, lead_dims = _order_xarray_for_grid(data, grid)

            if is_dask_collection(da_ordered):
                if drop:
                    raise ValueError(
                        "drop=True is not supported for lazy Dask reductions because active non-NaN "
                        "regions depend on deferred data values; pass drop=False or call .compute() first."
                    )
                if kind in ("skew", "kurtosis", "weight_sum") and _is_multi_spatial_chunk(da_ordered, grid):
                    da_ordered = da_ordered.chunk({d: -1 for d in grid.dims})
                w_norm, cos_lat, eff_frac, eff_area_mode = _normalize_weights_for_grid(
                    weights, grid, fractional, area_mode
                )
                da_res = dask_reduce(
                    self._prepared,
                    da_ordered,
                    grid,
                    kind=kind,
                    weights=w_norm,
                    cos_lat=cos_lat,
                    use_cell_area=use_cell_area,
                    fractional=eff_frac,
                    area_mode=eff_area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    ddof=ddof,
                    q=q,
                    min_valid_frac=mvf,
                    region_coords=_build_region_coords(self, include_metadata=include_metadata),
                    lon_b=lb_arr,
                    lat_b=pb_arr,
                )
                return set_region_indexes(da_res) if index_coords else da_res

            arr_np = _coerce_reduction_array(da_ordered.data)
        else:
            if lon is None or (lat is None and not isinstance(lon, Mapping) and not is_xarray_object(lon)):
                raise TypeError("lon and lat are required when reducing a NumPy array")
            raw_grid = extract_grid_coords(lon, lat, use_cf=use_cf, unstructured=unstructured)
            lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, None, lon_b, lat_b, use_cf)
            grid, wrap, lb_arr, pb_arr = self._prepare_grid_for_regions(
                raw_grid,
                grid_crs=grid_crs,
                wrap_lon=wrap_lon,
                lon_b=lb_raw,
                lat_b=pb_raw,
                infer_bounds_if_transformed=infer_b_xform,
            )
            if grid.kind == "rectilinear" and (
                not np.all(np.isfinite(grid.lon)) or not np.all(np.isfinite(grid.lat))
            ):
                lon2d, lat2d = np.meshgrid(grid.lon, grid.lat)
                grid = GridCoords(
                    kind="curvilinear",
                    lon=np.ascontiguousarray(lon2d, dtype=np.float64),
                    lat=np.ascontiguousarray(lat2d, dtype=np.float64),
                    dims=grid.dims,
                    coords=grid.coords,
                    is_xarray=grid.is_xarray,
                    is_dask=grid.is_dask,
                    lon_source=grid.lon_source,
                    lat_source=grid.lat_source,
                    spatial_shape=(grid.lat.size, grid.lon.size),
                )
                lb_arr = None
                pb_arr = None
            arr_np = _coerce_reduction_array(data)
            da_ordered = None
            lead_dims = ()

        if grid.kind == "nd" and grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(grid.spatial_shape)
            reshaped: NDArray[Any] = arr_np.reshape((*arr_np.shape[:n_lead], grid.lon.size))
            arr_np = (
                np.asarray(reshaped, dtype=np.float32)
                if arr_np.dtype == np.float32
                else np.asarray(reshaped, dtype=np.float64)
            )

        w_norm, cos_lat, eff_frac, eff_area_mode = _normalize_weights_for_grid(
            weights, grid, fractional, area_mode
        )
        w_arr: NDArray[Any] | None = None
        if w_norm is not None:
            w_raw = _unwrap_array_data(w_norm)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_arr = _coerce_weights_np(w_raw)
            if grid.kind == "nd" and w_arr.ndim > 1:
                w_arr = np.ascontiguousarray(w_arr.ravel())

        if (
            cos_lat
            or (grid.kind == "curvilinear" and eff_frac)
            or (eff_frac and (lb_arr is not None or pb_arr is not None))
        ):
            plan = self._compile_reducer_from_grid(
                grid,
                lon_b=lb_arr,
                lat_b=pb_arr,
                weights=weights,
                fractional=eff_frac,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                overlap=overlap,
                pre_validated=True,
            )
            out = plan._rs_plan.reduce(
                arr_np, kind=kind, ddof=ddof, q=q, min_valid_frac=mvf, parallel=parallel
            )
        elif grid.kind == "healpix":
            assert grid.healpix_nside is not None
            out = self._prepared.reduce_healpix(
                arr_np,
                grid.healpix_nside,
                nest=grid.healpix_nest,
                cell_ids=grid.healpix_cell_ids,
                weights=w_arr,
                kind=kind,
                edge_rule=edge_rule,
                use_overlap_resolution=use_ov_res,
                ddof=ddof,
                q=q,
                min_valid_frac=mvf,
                parallel=parallel,
            )
        elif grid.kind == "rectilinear":
            out = self._prepared.reduce_rectilinear(
                arr_np,
                _rectilinear_eval_lon(grid),
                grid.lat,
                weights=w_arr,
                kind=kind,
                fractional=eff_frac,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                ddof=ddof,
                q=q,
                min_valid_frac=mvf,
                parallel=parallel,
            )
        elif grid.kind == "curvilinear":
            out = self._prepared.reduce_curvilinear(
                arr_np,
                grid.lon,
                grid.lat,
                weights=w_arr,
                kind=kind,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                ddof=ddof,
                q=q,
                min_valid_frac=mvf,
                parallel=parallel,
            )
        else:
            if eff_frac:
                raise NotImplementedError(
                    "Analytical fractional reduction is currently supported on 1D rectilinear and 2D curvilinear grids"
                )
            out = self._prepared.reduce_unstructured(
                arr_np,
                grid.lon,
                grid.lat,
                weights=w_arr,
                kind=kind,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                ddof=ddof,
                q=q,
                min_valid_frac=mvf,
                parallel=parallel,
            )

        return _finalize_drop_and_wrap(
            self,
            out,
            kind=kind,
            drop=drop,
            is_xr=is_xr,
            da_ordered=da_ordered,
            lead_dims=lead_dims,
            orig_data=data,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def regional_mean(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted regional mean without materializing ``.where()`` copies."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="mean",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_sum(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted regional sum without materializing ``.where()`` copies."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="sum",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_count(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Count valid (non-NaN) grid cells per region without materializing ``.where()`` copies."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="count",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=None,
            fractional=False,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_std(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        ddof: int = 0,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional standard deviation."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="std",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            ddof=ddof,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_var(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        ddof: int = 0,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional variance."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="var",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            ddof=ddof,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_min(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe regional minimum."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="min",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=None,
            fractional=False,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_max(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe regional maximum."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="max",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=None,
            fractional=False,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_quantile(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        q: float = 0.5,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional quantile in ``[0.0, 1.0]``."""
        if (
            is_xarray_object(data)
            and lat is None
            and isinstance(lon, (int, float, np.floating))
            and not isinstance(lon, bool)
        ):
            q = float(lon)
            lon = None
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="quantile",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            q=float(q),
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_skew(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional sample skewness."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="skew",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_kurtosis(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional excess kurtosis."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="kurtosis",
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def _regional_arg_extrema(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        is_max: bool,
        lon_b: Any = None,
        lat_b: Any = None,
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        mvf = _validate_min_valid_frac(min_valid_frac)
        if is_xarray_object(data) and hasattr(data, "data_vars"):
            xr = _require_xarray()
            if not data.data_vars:
                return xr.Dataset({}, attrs=dict(data.attrs))
            out_vars: dict[Any, Any] = {}
            reduced_any = False
            explicit_grid: GridCoords | None = None
            if lon is not None or lat is not None:
                raw_grid = extract_grid_coords(lon, lat, use_cf=use_cf, unstructured=unstructured)
                explicit_grid, _, _, _ = self._prepare_grid_for_regions(
                    raw_grid, grid_crs=grid_crs, wrap_lon=wrap_lon
                )
            plan_cache: dict[tuple[Any, ...], ReductionPlan] = {}
            for vname, da in data.data_vars.items():
                if explicit_grid is not None:
                    if not all(d in da.dims for d in explicit_grid.dims):
                        out_vars[vname] = da
                        continue
                    v_grid = explicit_grid
                    pkey: tuple[Any, ...] = ("explicit",)
                else:
                    hp = None
                    try:
                        lon_obj, lat_obj = detect_coord_pair(da, use_cf=use_cf)
                    except KeyError:
                        hp = detect_healpix_grid(da)
                        if hp is None:
                            out_vars[vname] = da
                            continue
                    if hp is not None:
                        if not all(d in da.dims for d in hp.dims):
                            out_vars[vname] = da
                            continue
                        v_grid, _, _, _ = self._prepare_grid_for_regions(
                            hp, grid_crs=grid_crs, wrap_lon=wrap_lon
                        )
                        pkey = (
                            "healpix",
                            v_grid.dims,
                            v_grid.healpix_nside,
                            v_grid.healpix_nest,
                            id(v_grid.lon_source) if v_grid.lon_source is not None else None,
                        )
                    else:
                        raw_grid = extract_grid_coords(
                            lon_obj, lat_obj, use_cf=use_cf, unstructured=unstructured
                        )
                        if not all(d in da.dims for d in raw_grid.dims):
                            out_vars[vname] = da
                            continue
                        v_grid, _, _, _ = self._prepare_grid_for_regions(
                            raw_grid, grid_crs=grid_crs, wrap_lon=wrap_lon
                        )
                        pkey = (
                            v_grid.kind,
                            v_grid.dims,
                            id(getattr(lon_obj, "variable", lon_obj)),
                            id(getattr(lat_obj, "variable", lat_obj)),
                        )
                plan = plan_cache.get(pkey)
                if plan is None:
                    plan = self._compile_reducer_from_grid(
                        v_grid,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        overlap=overlap,
                        pre_validated=True,
                    )
                    plan_cache[pkey] = plan
                ds_var = plan._arg_extrema_da(
                    da,
                    is_max=is_max,
                    drop=drop,
                    mvf=mvf,
                    index_coords=False,
                    include_metadata=include_metadata,
                )
                for sub_name, sub_da in ds_var.data_vars.items():
                    out_vars[f"{vname}_{sub_name}"] = sub_da
                reduced_any = True
            if not reduced_any:
                raise ValueError(
                    "No variables in Dataset contain matching spatial coordinates and dimensions"
                )
            ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
            return set_region_indexes(ds_out) if index_coords else ds_out

        if is_xarray_object(data):
            grid_src = data if (lon is None and lat is None) else lon
            plan = self.compile_reducer(
                grid_src,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                overlap=overlap,
                use_cf=use_cf,
                unstructured=unstructured,
                grid_crs=grid_crs,
            )
            return plan._arg_extrema(
                data,
                is_max=is_max,
                drop=drop,
                min_valid_frac=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if lon is None or (lat is None and not isinstance(lon, Mapping) and not is_xarray_object(lon)):
            raise TypeError("lon and lat are required when computing argmin/argmax on a NumPy array")
        plan = self.compile_reducer(
            lon,
            lat,
            lon_b=lon_b,
            lat_b=lat_b,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            grid_crs=grid_crs,
        )
        return plan._arg_extrema(
            data,
            is_max=is_max,
            drop=drop,
            min_valid_frac=mvf,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def regional_argmin(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute per-region minimum value and exact spatial coordinates/indices."""
        return self._regional_arg_extrema(
            data,
            lon=lon,
            lat=lat,
            is_max=False,
            lon_b=lon_b,
            lat_b=lat_b,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_argmax(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute per-region maximum value and exact spatial coordinates/indices."""
        return self._regional_arg_extrema(
            data,
            lon=lon,
            lat=lat,
            is_max=True,
            lon_b=lon_b,
            lat_b=lat_b,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    def regional_area_km2(
        self,
        data_or_lon: Any = None,
        lon_or_lat: Any = None,
        lat: Any = None,
        *,
        lon: Any = None,
        lon_b: Any = None,
        lat_b: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute exact spherical region area in ``km^2`` (static grid or valid finite ``data`` coverage)."""
        mvf = _validate_min_valid_frac(min_valid_frac)
        if self._is_projected_crs():
            raise ValueError(
                "regional_area_km2 requires geographic (lon, lat) coordinates in degrees, "
                f"got projected CRS {self._crs!r}"
            )

        # Resolve flexible positional/keyword signature:
        # 1. regional_area_km2(lon_b=..., lat_b=...) -> static bounds-only
        # 2. regional_area_km2(lon, lat) / (lon=..., lat=...) / (lon, lat=...) -> static coords-only
        # 3. regional_area_km2(data_da) -> data-aware on DataArray/Dataset
        # 4. regional_area_km2(data_np, lon, lat) / (data_np, lon=..., lat=...) -> data-aware
        eff_data: Any = None
        eff_lon: Any = lon
        eff_lat: Any = lat
        if data_or_lon is None:
            pass
        elif lon_or_lat is not None and lat is not None:
            eff_data = data_or_lon
            eff_lon = lon_or_lat
            eff_lat = lat
        elif lon_or_lat is not None:
            if lon is not None:
                raise TypeError("Pass either (data, lon, lat) or (lon, lat), not conflicting lon")
            if isinstance(lon_or_lat, Mapping) and not is_xarray_object(lon_or_lat):
                eff_data = data_or_lon
                eff_lon = lon_or_lat
            else:
                eff_lon = data_or_lon
                eff_lat = lon_or_lat
        elif lon is not None or lat is not None:
            if lon is None and lat is not None:
                # regional_area_km2(lon_arr, lat=lat_arr)
                eff_lon = data_or_lon
                eff_lat = lat
            else:
                # regional_area_km2(data, lon=..., lat=...)
                eff_data = data_or_lon
        elif is_xarray_object(data_or_lon):
            eff_data = data_or_lon
        elif isinstance(data_or_lon, Mapping):
            eff_lon = data_or_lon
        else:
            raise TypeError(
                "Pass (lon, lat), (lon_b=..., lat_b=...), a Mapping, an xarray DataArray/Dataset, "
                "or (data, lon, lat) to regional_area_km2"
            )

        if eff_data is None:
            if eff_lon is None and eff_lat is None and lon_b is not None and lat_b is not None:
                lb_raw = np.ascontiguousarray(
                    _as_f64_contiguous(_unwrap_array_data(lon_b), "lon_b", allow_nonfinite=True),
                    dtype=np.float64,
                )
                pb_raw = np.ascontiguousarray(
                    _as_f64_contiguous(_unwrap_array_data(lat_b), "lat_b", allow_nonfinite=True),
                    dtype=np.float64,
                )
                if (
                    lb_raw.ndim == 2
                    and pb_raw.ndim == 2
                    and lb_raw.shape == pb_raw.shape
                    and lb_raw.shape[1] != 2
                ):
                    cen_lon = 0.25 * (lb_raw[:-1, :-1] + lb_raw[:-1, 1:] + lb_raw[1:, :-1] + lb_raw[1:, 1:])
                    cen_lat = 0.25 * (pb_raw[:-1, :-1] + pb_raw[:-1, 1:] + pb_raw[1:, :-1] + pb_raw[1:, 1:])
                    raw_grid = extract_grid_coords(cen_lon, cen_lat, use_cf=use_cf)
                    lb_arr: NDArray[np.float64] | None = lb_raw
                    pb_arr: NDArray[np.float64] | None = pb_raw
                else:
                    cen_lon_1d = _centers_from_1d_bounds(lb_raw, "lon_b")
                    cen_lat_1d = _centers_from_1d_bounds(pb_raw, "lat_b")
                    raw_grid = extract_grid_coords(cen_lon_1d, cen_lat_1d, use_cf=use_cf)
                    lb_arr = normalize_1d_bounds(lon_b, raw_grid.lon.size, "lon_b")
                    pb_arr = normalize_1d_bounds(lat_b, raw_grid.lat.size, "lat_b")
            else:
                raw_grid = extract_grid_coords(eff_lon, eff_lat, use_cf=use_cf, unstructured=unstructured)
                lb_arr, pb_arr = _resolve_grid_bounds(raw_grid, eff_lon, lon_b, lat_b, use_cf)
            grid, wrap, lb_arr, pb_arr = self._prepare_grid_for_regions(
                raw_grid,
                grid_crs=grid_crs,
                wrap_lon=wrap_lon,
                lon_b=lb_arr,
                lat_b=pb_arr,
                infer_bounds_if_transformed=True,
            )
            cell_areas = _compute_grid_cell_areas_km2(grid, lb_arr, pb_arr)
            area_plan = self._compile_reducer_from_grid(
                grid,
                lon_b=lb_arr,
                lat_b=pb_arr,
                weights=cell_areas,
                fractional=fractional,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                overlap=overlap,
                pre_validated=True,
            )
            return area_plan.area_km2(
                None,
                drop=drop,
                min_valid_frac=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if is_xarray_object(eff_data) and hasattr(eff_data, "data_vars"):
            xr = _require_xarray()
            if not eff_data.data_vars:
                raw_grid = extract_grid_coords(
                    eff_data if (eff_lon is None and eff_lat is None) else eff_lon,
                    eff_lat,
                    use_cf=use_cf,
                    unstructured=unstructured,
                )
                lb_empty, pb_empty = _resolve_grid_bounds(raw_grid, eff_data, lon_b, lat_b, use_cf)
                grid_empty, wrap_empty, lb_arr_empty, pb_arr_empty = self._prepare_grid_for_regions(
                    raw_grid,
                    grid_crs=grid_crs,
                    wrap_lon=wrap_lon,
                    lon_b=lb_empty,
                    lat_b=pb_empty,
                    infer_bounds_if_transformed=True,
                )
                cell_areas = _compute_grid_cell_areas_km2(grid_empty, lb_arr_empty, pb_arr_empty)
                area_plan = self._compile_reducer_from_grid(
                    grid_empty,
                    lon_b=lb_arr_empty,
                    lat_b=pb_arr_empty,
                    weights=cell_areas,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_empty,
                    overlap=overlap,
                    pre_validated=True,
                )
                return area_plan.area_km2(
                    None,
                    drop=drop,
                    min_valid_frac=mvf,
                    index_coords=index_coords,
                    include_metadata=include_metadata,
                )

            out_vars: dict[Any, Any] = {}
            reduced_any = False
            for vname, da in eff_data.data_vars.items():
                try:
                    if eff_lon is not None or eff_lat is not None:
                        grid_check = extract_grid_coords(
                            eff_lon, eff_lat, use_cf=use_cf, unstructured=unstructured
                        )
                        has_dims = all(d in da.dims for d in grid_check.dims)
                    else:
                        try:
                            lon_obj, lat_obj = detect_coord_pair(da, use_cf=use_cf)
                            grid_check = extract_grid_coords(
                                lon_obj, lat_obj, use_cf=use_cf, unstructured=unstructured
                            )
                        except KeyError:
                            hp = detect_healpix_grid(da)
                            if hp is None:
                                out_vars[vname] = da
                                continue
                            grid_check = hp
                        has_dims = all(d in da.dims for d in grid_check.dims)
                except KeyError:
                    out_vars[vname] = da
                    continue
                if not has_dims:
                    out_vars[vname] = da
                    continue
                out_vars[vname] = self.regional_area_km2(
                    da,
                    lon=eff_lon,
                    lat=eff_lat,
                    lon_b=lon_b,
                    lat_b=lat_b,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    overlap=overlap,
                    use_cf=use_cf,
                    unstructured=unstructured,
                    drop=drop,
                    min_valid_frac=mvf,
                    index_coords=False,
                    include_metadata=include_metadata,
                    grid_crs=grid_crs,
                )
                reduced_any = True
            if not reduced_any:
                raise ValueError(
                    "No variables in Dataset contain matching spatial coordinates and dimensions"
                )
            ds_out = xr.Dataset(out_vars, attrs=dict(eff_data.attrs))
            return set_region_indexes(ds_out) if index_coords else ds_out

        grid_src = eff_data if (eff_lon is None and eff_lat is None) else eff_lon
        raw_grid = extract_grid_coords(grid_src, eff_lat, use_cf=use_cf, unstructured=unstructured)
        lb_raw_d, pb_raw_d = _resolve_grid_bounds(raw_grid, grid_src, lon_b, lat_b, use_cf)
        grid_d, wrap_d, lb_arr_d, pb_arr_d = self._prepare_grid_for_regions(
            raw_grid,
            grid_crs=grid_crs,
            wrap_lon=wrap_lon,
            lon_b=lb_raw_d,
            lat_b=pb_raw_d,
            infer_bounds_if_transformed=True,
        )
        cell_areas = _compute_grid_cell_areas_km2(grid_d, lb_arr_d, pb_arr_d)
        area_plan = self._compile_reducer_from_grid(
            grid_d,
            lon_b=lb_arr_d,
            lat_b=pb_arr_d,
            weights=cell_areas,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_d,
            overlap=overlap,
            pre_validated=True,
        )
        return area_plan._reduce(
            eff_data,
            kind="weight_sum",
            drop=drop,
            min_valid_frac=mvf,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def regional_stats(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        stats: Sequence[str | tuple[str, float | int]] = ("mean", "std", "count"),
        ddof: int = 0,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute multiple fused statistics in a single spatial pass."""
        mvf = _validate_min_valid_frac(min_valid_frac)
        rust_kinds, stat_names = _normalize_multi_stats(stats)
        infer_b_xform = bool(fractional or (isinstance(weights, str) and weights.lower() == "area"))

        if is_xarray_object(data) and hasattr(data, "data_vars"):
            xr = _require_xarray()
            if not data.data_vars:
                return xr.Dataset({}, attrs=dict(data.attrs))
            out_vars: dict[Any, Any] = {}
            reduced_any = False
            explicit_grid: GridCoords | None = None
            explicit_lb: NDArray[np.float64] | None = None
            explicit_pb: NDArray[np.float64] | None = None
            if lon is not None or lat is not None:
                raw_grid = extract_grid_coords(lon, lat, use_cf=use_cf, unstructured=unstructured)
                lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, data, lon_b, lat_b, use_cf)
                explicit_grid, _, explicit_lb, explicit_pb = self._prepare_grid_for_regions(
                    raw_grid,
                    grid_crs=grid_crs,
                    wrap_lon=wrap_lon,
                    lon_b=lb_raw,
                    lat_b=pb_raw,
                    infer_bounds_if_transformed=infer_b_xform,
                )
            plan_cache: dict[tuple[Any, ...], ReductionPlan] = {}
            for vname, da in data.data_vars.items():
                if explicit_grid is not None:
                    if not all(d in da.dims for d in explicit_grid.dims):
                        out_vars[vname] = da
                        continue
                    v_grid = explicit_grid
                    v_lb = explicit_lb
                    v_pb = explicit_pb
                    pkey: tuple[Any, ...] = ("explicit",)
                else:
                    hp = None
                    try:
                        lon_obj, lat_obj = detect_coord_pair(da, use_cf=use_cf)
                    except KeyError:
                        hp = detect_healpix_grid(da)
                        if hp is None:
                            out_vars[vname] = da
                            continue
                    if hp is not None:
                        if not all(d in da.dims for d in hp.dims):
                            out_vars[vname] = da
                            continue
                        v_grid, _, v_lb, v_pb = self._prepare_grid_for_regions(
                            hp, grid_crs=grid_crs, wrap_lon=wrap_lon
                        )
                        pkey = (
                            "healpix",
                            v_grid.dims,
                            v_grid.healpix_nside,
                            v_grid.healpix_nest,
                            id(v_grid.lon_source) if v_grid.lon_source is not None else None,
                        )
                    else:
                        raw_grid = extract_grid_coords(
                            lon_obj, lat_obj, use_cf=use_cf, unstructured=unstructured
                        )
                        if not all(d in da.dims for d in raw_grid.dims):
                            out_vars[vname] = da
                            continue
                        lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, data, lon_b, lat_b, use_cf)
                        v_grid, _, v_lb, v_pb = self._prepare_grid_for_regions(
                            raw_grid,
                            grid_crs=grid_crs,
                            wrap_lon=wrap_lon,
                            lon_b=lb_raw,
                            lat_b=pb_raw,
                            infer_bounds_if_transformed=infer_b_xform,
                        )
                        pkey = (
                            v_grid.kind,
                            v_grid.dims,
                            id(getattr(lon_obj, "variable", lon_obj)),
                            id(getattr(lat_obj, "variable", lat_obj)),
                        )
                plan = plan_cache.get(pkey)
                if plan is None:
                    plan = self._compile_reducer_from_grid(
                        v_grid,
                        lon_b=v_lb,
                        lat_b=v_pb,
                        weights=weights,
                        fractional=fractional,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        overlap=overlap,
                        pre_validated=True,
                    )
                    plan_cache[pkey] = plan
                da_ordered, lead_dims = plan._order_xarray_for_plan(da)
                ds_var = plan._reduce_multi_ordered_da(
                    da_ordered,
                    lead_dims,
                    orig_da=da,
                    rust_kinds=rust_kinds,
                    stat_names=stat_names,
                    ddof=ddof,
                    drop=drop,
                    min_valid_frac=mvf,
                    index_coords=False,
                    include_metadata=include_metadata,
                )
                for sname in stat_names:
                    out_vars[f"{vname}_{sname}"] = ds_var[sname]
                reduced_any = True
            if not reduced_any:
                raise ValueError(
                    "No variables in Dataset contain matching spatial coordinates and dimensions"
                )
            ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
            return set_region_indexes(ds_out) if index_coords else ds_out

        if is_xarray_object(data):
            grid_src = data if (lon is None and lat is None) else lon
            plan = self.compile_reducer(
                grid_src,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                weights=weights,
                fractional=fractional,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                overlap=overlap,
                use_cf=use_cf,
                unstructured=unstructured,
                grid_crs=grid_crs,
            )
            return plan.reduce_multi(
                data,
                stats,
                ddof=ddof,
                drop=drop,
                min_valid_frac=mvf,
                index_coords=index_coords,
                include_metadata=include_metadata,
            )

        if lon is None or (lat is None and not isinstance(lon, Mapping) and not is_xarray_object(lon)):
            raise TypeError("lon and lat are required when reducing a NumPy array")
        plan = self.compile_reducer(
            lon,
            lat,
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            grid_crs=grid_crs,
        )
        return plan.reduce_multi(
            data,
            stats,
            ddof=ddof,
            drop=drop,
            min_valid_frac=mvf,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def _compile_categorical_plan(
        self,
        data: Any,
        lon: Any,
        lat: Any,
        *,
        lon_b: Any,
        lat_b: Any,
        weights: Any,
        fractional: bool,
        area_mode: str,
        edge_rule: str,
        wrap_lon: bool | int | None,
        overlap: bool | None,
        use_cf: bool | None,
        unstructured: bool,
        grid_crs: Any,
    ) -> ReductionPlan:
        if is_xarray_object(data) and hasattr(data, "data_vars"):
            for da in data.data_vars.values():
                if lon is not None or lat is not None:
                    return self.compile_reducer(
                        lon,
                        lat,
                        lon_b=lon_b,
                        lat_b=lat_b,
                        weights=weights,
                        fractional=fractional,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        overlap=overlap,
                        use_cf=use_cf,
                        unstructured=unstructured,
                        grid_crs=grid_crs,
                    )
                try:
                    detect_coord_pair(da, use_cf=use_cf)
                except KeyError:
                    hp = detect_healpix_grid(da)
                    if hp is None:
                        continue
                raw_grid = extract_grid_coords(da, use_cf=use_cf, unstructured=unstructured)
                lb_raw, pb_raw = _resolve_grid_bounds(raw_grid, data, lon_b, lat_b, use_cf)
                return self._compile_reducer_from_grid(
                    raw_grid,
                    lon_b=lb_raw,
                    lat_b=pb_raw,
                    weights=weights,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    overlap=overlap,
                    grid_crs=grid_crs,
                )
            raise ValueError("No variables in Dataset contain matching spatial coordinates and dimensions")
        if is_xarray_object(data):
            grid_src = data if (lon is None and lat is None) else lon
            return self.compile_reducer(
                grid_src,
                lat,
                lon_b=lon_b,
                lat_b=lat_b,
                weights=weights,
                fractional=fractional,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                overlap=overlap,
                use_cf=use_cf,
                unstructured=unstructured,
                grid_crs=grid_crs,
            )
        if lon is None or (lat is None and not isinstance(lon, Mapping) and not is_xarray_object(lon)):
            raise TypeError("lon and lat are required when reducing a NumPy array")
        return self.compile_reducer(
            lon,
            lat,
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            grid_crs=grid_crs,
        )

    def regional_value_counts(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        nodata: int | None = None,
        normalize: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute area/weight-aggregated categorical class counts per region."""
        plan = self._compile_categorical_plan(
            data,
            lon,
            lat,
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            grid_crs=grid_crs,
        )
        return plan.value_counts(
            data,
            nodata=nodata,
            normalize=normalize,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def regional_majority(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        nodata: int | None = None,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> Any:
        """Compute area/weight-weighted dominant categorical class per region."""
        plan = self._compile_categorical_plan(
            data,
            lon,
            lat,
            lon_b=lon_b,
            lat_b=lat_b,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            grid_crs=grid_crs,
        )
        return plan.majority(
            data,
            nodata=nodata,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
        )

    def groupby(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        lon_b: Any = None,
        lat_b: Any = None,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | int | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        min_valid_frac: float | None = None,
        index_coords: bool = False,
        include_metadata: bool | Sequence[str] = False,
        grid_crs: Any = None,
    ) -> RegionGroupBy:
        """Return a fused :class:`RegionGroupBy` replacement for ``data.groupby(mask)``."""
        return RegionGroupBy(
            self,
            data,
            lon=lon,
            lat=lat,
            weights=weights,
            lon_b=lon_b,
            lat_b=lat_b,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            min_valid_frac=min_valid_frac,
            index_coords=index_coords,
            include_metadata=include_metadata,
            grid_crs=grid_crs,
        )

    # ------------------------------------------------------------------
    # Lazy Plotting & Representations
    # ------------------------------------------------------------------

    def plot(
        self,
        projection: Any = None,
        *,
        ax: Any = None,
        add_label: bool = True,
        label: str = "number",
        add_coastlines: bool = True,
        add_ocean: bool = False,
        line_kws: dict[str, Any] | None = None,
        text_kws: dict[str, Any] | None = None,
        resolution: str = "110m",
        add_land: bool = False,
        coastline_kws: dict[str, Any] | None = None,
        ocean_kws: dict[str, Any] | None = None,
        land_kws: dict[str, Any] | None = None,
        label_multipolygon: str = "largest",
        tolerance: str | float | None = "auto",
        transform: Any = None,
        label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
        proj: Any = None,
    ) -> Any:
        """Plot regions on a Cartopy GeoAxes (lazy matplotlib/cartopy import)."""
        from ..plot import plot_regions_cartopy

        return plot_regions_cartopy(
            self,
            projection=projection,
            ax=ax,
            add_label=add_label,
            label=label,
            add_coastlines=add_coastlines,
            add_ocean=add_ocean,
            line_kws=line_kws,
            text_kws=text_kws,
            resolution=resolution,
            add_land=add_land,
            coastline_kws=coastline_kws,
            ocean_kws=ocean_kws,
            land_kws=land_kws,
            label_multipolygon=label_multipolygon,
            tolerance=tolerance,
            transform=transform,
            label_offset=label_offset,
            proj=proj,
        )

    def plot_regions(
        self,
        ax: Any = None,
        *,
        add_label: bool = True,
        label: str = "number",
        line_kws: dict[str, Any] | None = None,
        text_kws: dict[str, Any] | None = None,
        label_multipolygon: str = "largest",
        tolerance: str | float | None = "auto",
        transform: Any = None,
        label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
    ) -> Any:
        """Plot regions on a Matplotlib Axes or Cartopy GeoAxes (lazy matplotlib/cartopy import)."""
        from ..plot import plot_regions_axes

        return plot_regions_axes(
            self,
            ax=ax,
            add_label=add_label,
            label=label,
            line_kws=line_kws,
            text_kws=text_kws,
            label_multipolygon=label_multipolygon,
            tolerance=tolerance,
            transform=transform,
            label_offset=label_offset,
        )

    def _wrap_sparse_mask_3d(
        self,
        raw_sp: _rs.SparseMask3D,
        *,
        grid: GridCoords,
        drop: bool,
        as_numpy: bool | None,
    ) -> SparseMask3D:
        if drop:
            indptr = raw_sp.indptr
            active_rows = [int(i) for i in range(int(raw_sp.n_regions)) if indptr[i] < indptr[i + 1]]
        else:
            active_rows = list(range(int(raw_sp.n_regions)))
        return SparseMask3D(
            raw_sp,
            active_rows=active_rows if drop else None,
            numbers=[self._numbers[i] for i in active_rows],
            abbrevs=[self._abbrevs[i] for i in active_rows],
            names=[self._names[i] for i in active_rows],
            grid=grid,
            is_xarray=bool(grid.is_xarray if as_numpy is None else (not as_numpy)),
        )

    def __repr__(self) -> str:
        max_rows = get_options()["display_max_rows"]
        header = f"<regionmaskx.Regions {self._name!r} ({len(self)} regions)>"
        lines = [header]
        if self._source:
            lines.append(f"Source:   {self._source}")
        lines.append(f"overlap:  {self._overlap}")
        if self._crs:
            lines.append(f"crs:      {self._crs}")
        lines.append("Regions:")
        show_n = min(len(self), max_rows)
        for i in range(show_n):
            lines.append(f"  {self._numbers[i]:>4}  {self._abbrevs[i]:<8}  {self._names[i]}")
        if len(self) > show_n:
            lines.append(f"  ... ({len(self) - show_n} more)")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        from .._repr import render_html_card

        max_rows = int(get_options()["display_max_rows"])
        show_n = min(len(self), max(0, max_rows))
        badges = [f"{len(self)} regions", f"overlap={self._overlap}"]
        if self._crs:
            badges.append(str(self._crs))
        fields: list[tuple[str, Any]] = []
        if self._source:
            fields.append(("source", self._source))
        fields.append(("overlap", self._overlap))
        if self._crs:
            fields.append(("crs", self._crs))
        rows = [
            (
                (self._numbers[i], True),
                (self._abbrevs[i], True),
                (self._names[i], False),
            )
            for i in range(show_n)
        ]
        return render_html_card(
            "regionmaskx.Regions",
            subtitle=self._name,
            badges=badges,
            fields=fields,
            sections=[
                ("Regions", ("number", "abbrev", "name"), rows, len(self), "regions"),
            ],
        )


# ----------------------------------------------------------------------
# Top-level functional helpers (matching regionmask API)
# ----------------------------------------------------------------------


def from_geopandas(
    geodataframe: Any,
    numbers: str | Sequence[int] | None = None,
    names: str | Sequence[str] | None = None,
    abbrevs: str | Sequence[str] | None = None,
    name: str = "unnamed",
    source: str | None = None,
    overlap: bool | None = None,
    *,
    auto_reproject: bool = False,
    target_crs: str | None = None,
) -> Regions:
    """Create a :class:`Regions` object from a GeoPandas ``GeoDataFrame`` or ``GeoSeries``.

    Supports ``abbrevs="_from_name"`` to auto-generate unique abbreviations from region names
    and defaults ``numbers=None`` to ``geodataframe.index``. For lossless round-trips of
    tables created with :meth:`Regions.to_geodataframe`, use :meth:`Regions.from_geodataframe`.
    """
    raw_attrs = getattr(geodataframe, "attrs", None)
    if isinstance(raw_attrs, Mapping) and any(k in raw_attrs for k in ("name", "source", "overlap")):
        warnings.warn(
            "Detected 'name', 'source', or 'overlap' in geodataframe.attrs. "
            "Use `Regions.from_geodataframe()` for lossless round-trips of "
            "GeoDataFrames created with `Regions.to_geodataframe()`.",
            UserWarning,
            stacklevel=2,
        )
    return Regions._from_geopandas_impl(
        geodataframe,
        numbers=numbers,
        names=names,
        abbrevs=abbrevs,
        name=name,
        source=source,
        overlap=overlap,
        auto_reproject=auto_reproject,
        target_crs=target_crs,
        stacklevel=3,
    )


def mask_geopandas(
    geodataframe: Any,
    lon_or_obj: Any,
    lat: Any = None,
    numbers: str | Sequence[int] | None = None,
    names: str | Sequence[str] | None = None,
    abbrevs: str | Sequence[str] | None = None,
    *,
    method: str | None = None,
    wrap_lon: bool | int | None = None,
    flag: str | None = "abbrevs",
    use_cf: bool | None = None,
    **mask_kwargs: Any,
) -> Any:
    """Create a 2D region mask directly from a GeoPandas ``GeoDataFrame`` or ``GeoSeries``.

    Supports ``abbrevs="_from_name"`` and defaults ``numbers=None`` to ``geodataframe.index``.
    """
    return from_geopandas(geodataframe, numbers=numbers, names=names, abbrevs=abbrevs).mask(
        lon_or_obj,
        lat,
        method=method,
        wrap_lon=wrap_lon,
        flag=flag,
        use_cf=use_cf,
        **mask_kwargs,
    )


def mask_3D_geopandas(
    geodataframe: Any,
    lon_or_obj: Any,
    lat: Any = None,
    numbers: str | Sequence[int] | None = None,
    names: str | Sequence[str] | None = None,
    abbrevs: str | Sequence[str] | None = None,
    *,
    drop: bool = True,
    method: str | None = None,
    wrap_lon: bool | int | None = None,
    use_cf: bool | None = None,
    **mask_kwargs: Any,
) -> Any:
    """Create a 3D boolean region mask directly from a GeoPandas ``GeoDataFrame`` or ``GeoSeries``.

    Supports ``abbrevs="_from_name"`` and defaults ``numbers=None`` to ``geodataframe.index``.
    """
    return from_geopandas(geodataframe, numbers=numbers, names=names, abbrevs=abbrevs).mask_3D(
        lon_or_obj,
        lat,
        drop=drop,
        method=method,
        wrap_lon=wrap_lon,
        use_cf=use_cf,
        **mask_kwargs,
    )


def _flatten_3d_block(
    blk: np.ndarray,
    *,
    region_axis: int,
    reg_vals: NDArray[Any],
    out_dtype: Any,
    fill_val: Any,
) -> NDArray[Any]:
    """Flatten one ``(..., region, ...)`` boolean block and validate non-overlapping regions."""
    blk_bool = np.asarray(blk, dtype=bool)
    if region_axis != 0:
        blk_bool = np.moveaxis(blk_bool, region_axis, 0)
    if blk_bool.shape[0] > 1 and bool(np.any(np.count_nonzero(blk_bool, axis=0) > 1)):
        raise ValueError("Cannot flatten overlapping 3D mask where cells belong to multiple regions")
    out = np.full(blk_bool.shape[1:], fill_val, dtype=out_dtype)
    for i, val in enumerate(reg_vals):
        out[blk_bool[i]] = val
    return out


def _resolve_flatten_spec(
    reg_numbers: list[int],
    abbrevs: list[str] | None,
    names: list[str] | None,
    *,
    dtype: Any,
    fill_value: int,
    flag: str | None,
) -> tuple[str, int, bool, NDArray[Any], Any, Any]:
    """Resolve output dtype, region fill values, and sentinel for ``flatten_3D_mask``."""
    req_dtype, eff_fill = _normalize_mask_dtype(dtype, reg_numbers, fill_value)
    is_str_dtype = req_dtype == "str"

    if flag is not None and flag not in ("abbrevs", "names"):
        raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")

    if is_str_dtype:
        if flag == "names" and names is not None:
            str_labels = names
        elif flag in ("abbrevs", None) and abbrevs is not None:
            str_labels = abbrevs
        elif names is not None:
            str_labels = names
        else:
            str_labels = [str(n) for n in reg_numbers]
        reg_vals: NDArray[Any] = np.asarray(str_labels, dtype=np.str_)
        out_dtype: Any = reg_vals.dtype if reg_vals.size > 0 else np.dtype("<U1")
        fill_val: Any = ""
    elif req_dtype == "float64":
        reg_vals = np.asarray(reg_numbers, dtype=np.float64)
        out_dtype = np.float64
        fill_val = np.nan
    else:
        out_dtype = np.int32 if req_dtype == "int32" else np.int16
        reg_vals = np.asarray(reg_numbers, dtype=out_dtype)
        fill_val = out_dtype(eff_fill)

    return req_dtype, eff_fill, is_str_dtype, reg_vals, out_dtype, fill_val


def _flatten_compact_3d_mask(
    mask_3D: BitpackedMask3D | SparseMask3D | _rs.SparseMask3D,
    *,
    dtype: Any,
    fill_value: int,
    flag: str | None,
    name: str | None,
) -> Any:
    """Memory-efficiently flatten a ``BitpackedMask3D``, ``SparseMask3D``, or raw ``PySparseMask3D``."""
    if isinstance(mask_3D, (SparseMask3D, _rs.SparseMask3D)):
        if mask_3D.is_fractional:
            raise ValueError(
                "Cannot flatten a fractional SparseMask3D; flatten_3D_mask requires a boolean 3D mask"
            )
        if isinstance(mask_3D, SparseMask3D):
            reg_numbers = list(mask_3D._numbers)
            abbrevs: list[str] | None = list(mask_3D._abbrevs)
            names: list[str] | None = list(mask_3D._names)
            grid = mask_3D._grid
            want_xr = bool(mask_3D._is_xarray and grid is not None)
        else:
            reg_numbers = list(range(int(mask_3D.n_regions)))
            abbrevs = None
            names = None
            grid = None
            want_xr = False

        req_dtype, eff_fill, is_str_dtype, reg_vals, out_dtype, fill_val = _resolve_flatten_spec(
            reg_numbers, abbrevs, names, dtype=dtype, fill_value=fill_value, flag=flag
        )
        n_lat = int(mask_3D.n_lat)
        n_lon = int(mask_3D.n_lon)
        n_cells = n_lat * n_lon
        n_reg = int(mask_3D.n_regions)
        indptr = mask_3D.indptr
        cells = mask_3D.cell_indices

        out_flat = np.full(n_cells, fill_val, dtype=out_dtype)
        if n_reg > 0 and cells.size > 0:
            if n_reg > 1:
                seen = np.zeros(n_cells, dtype=np.bool_)
                for i in range(n_reg):
                    s, e = int(indptr[i]), int(indptr[i + 1])
                    if s < e:
                        idx = cells[s:e]
                        if bool(np.any(seen[idx])):
                            raise ValueError(
                                "Cannot flatten overlapping 3D mask where cells belong to multiple regions"
                            )
                        seen[idx] = True
                        out_flat[idx] = reg_vals[i]
            else:
                s, e = int(indptr[0]), int(indptr[1])
                if s < e:
                    out_flat[cells[s:e]] = reg_vals[0]
        out: NDArray[Any] = out_flat.reshape((n_lat, n_lon))
    else:
        reg_numbers = list(mask_3D._numbers)
        abbrevs = list(mask_3D._abbrevs)
        names = list(mask_3D._names)
        grid = mask_3D._grid
        want_xr = bool(mask_3D._is_xarray and grid is not None)

        req_dtype, eff_fill, is_str_dtype, reg_vals, out_dtype, fill_val = _resolve_flatten_spec(
            reg_numbers, abbrevs, names, dtype=dtype, fill_value=fill_value, flag=flag
        )
        n_reg = mask_3D._n_regions
        if n_reg > 1:
            counts = _rs.bitmask_count(mask_3D._data, n_reg)
            if bool(np.any(counts > 1)):
                raise ValueError("Cannot flatten overlapping 3D mask where cells belong to multiple regions")
        if n_reg == 0:
            out = np.full(mask_3D.spatial_shape, fill_val, dtype=out_dtype)
        elif req_dtype == "int32":
            out = _rs.bitmask_to_2d_i32(mask_3D._data, reg_numbers, fill_value=int(eff_fill))
        elif req_dtype == "int16":
            out = _rs.bitmask_to_2d_i32(mask_3D._data, reg_numbers, fill_value=int(eff_fill)).astype(
                np.int16, copy=False
            )
        else:
            pos_2d = _rs.bitmask_to_2d_i32(mask_3D._data, list(range(n_reg)), fill_value=-1)
            out = np.full(mask_3D.spatial_shape, fill_val, dtype=out_dtype)
            hit = pos_2d >= 0
            if bool(np.any(hit)):
                out[hit] = reg_vals[pos_2d[hit]]

    if want_xr and grid is not None:
        xr = _require_xarray()
        eff_flag: str | None = None
        if flag == "abbrevs" and abbrevs is not None:
            eff_flag = "abbrevs"
        elif flag == "names" and names is not None:
            eff_flag = "names"
        eff_name = get_options()["mask_2d_name"] if name is None else name
        return _wrap_2d_mask_xarray(
            xr,
            out,
            grid,
            numbers=reg_numbers,
            abbrevs=abbrevs or [],
            names=names or [],
            flag=eff_flag,
            name=eff_name,
            fill_value=None if req_dtype in ("float64", "str") else eff_fill,
        )
    return out


def flatten_3D_mask(
    mask_3D: Any,
    *,
    dtype: Any = None,
    fill_value: int = -1,
    flag: str | None = "abbrevs",
    name: str | None = None,
) -> Any:
    """Flatten a 3D ``(..., region, ...)`` boolean mask into a 2D integer/float/str mask."""
    if isinstance(mask_3D, (BitpackedMask3D, SparseMask3D, _rs.SparseMask3D)):
        return _flatten_compact_3d_mask(
            mask_3D,
            dtype=dtype,
            fill_value=fill_value,
            flag=flag,
            name=name,
        )

    is_xr = is_xarray_object(mask_3D)
    is_lazy = is_dask_collection(mask_3D)
    raw_data = mask_3D.data if is_xr else mask_3D

    if is_xr:
        ndim = int(mask_3D.ndim)
        shape = tuple(int(s) for s in mask_3D.shape)
        region_axis = mask_3D.dims.index("region") if "region" in mask_3D.dims else 0
    elif is_lazy:
        ndim = int(raw_data.ndim)
        shape = tuple(int(s) for s in raw_data.shape)
        region_axis = 0
    else:
        raw_data = np.asarray(raw_data, dtype=bool)
        ndim = int(raw_data.ndim)
        shape = tuple(int(s) for s in raw_data.shape)
        region_axis = 0

    if ndim < 2:
        raise ValueError(f"Expected mask_3D with >= 2 dimensions, got shape {shape}")

    if is_xr and "region" in mask_3D.coords:
        reg_nums_arr = np.asarray(mask_3D.coords["region"].values)
    else:
        reg_nums_arr = np.arange(shape[region_axis], dtype=np.int64)
    reg_numbers = [int(n) for n in reg_nums_arr]

    abbrevs: list[str] | None = (
        [str(x) for x in np.asarray(mask_3D.coords["abbrevs"].values)]
        if (is_xr and "abbrevs" in mask_3D.coords)
        else None
    )
    names: list[str] | None = (
        [str(x) for x in np.asarray(mask_3D.coords["names"].values)]
        if (is_xr and "names" in mask_3D.coords)
        else None
    )

    req_dtype, eff_fill, is_str_dtype, reg_vals, out_dtype, fill_val = _resolve_flatten_spec(
        reg_numbers, abbrevs, names, dtype=dtype, fill_value=fill_value, flag=flag
    )

    if is_lazy:
        da = import_optional_dependency("dask.array", feature="lazy Dask flatten_3D_mask")

        lazy_arr = raw_data
        if len(lazy_arr.chunks[region_axis]) > 1:
            lazy_arr = lazy_arr.rechunk({region_axis: -1})
        out: Any = da.map_blocks(
            _flatten_3d_block,
            lazy_arr,
            region_axis=region_axis,
            reg_vals=reg_vals,
            out_dtype=out_dtype,
            fill_val=fill_val,
            drop_axis=region_axis,
            dtype=out_dtype,
            meta=np.empty((0,) * (ndim - 1), dtype=out_dtype),
        )
    else:
        out = _flatten_3d_block(
            raw_data,
            region_axis=region_axis,
            reg_vals=reg_vals,
            out_dtype=out_dtype,
            fill_val=fill_val,
        )

    if is_xr:
        xr = _require_xarray()
        region_dim = mask_3D.dims[region_axis]
        spatial_dims = tuple(d for i, d in enumerate(mask_3D.dims) if i != region_axis)
        spatial_coords = {k: v for k, v in mask_3D.coords.items() if region_dim not in v.dims}
        eff_flag: str | None = None
        if flag == "abbrevs" and abbrevs is not None:
            eff_flag = "abbrevs"
        elif flag == "names" and names is not None:
            eff_flag = "names"
        mask_attrs = _build_2d_mask_attrs(
            numbers=reg_numbers,
            abbrevs=abbrevs or [],
            names=names or [],
            flag=eff_flag,
            is_str=is_str_dtype,
            is_integer=(not is_str_dtype and req_dtype in ("int16", "int32")),
            fill_value=None if req_dtype in ("float64", "str") else eff_fill,
        )
        eff_name = get_options()["mask_2d_name"] if name is None else name
        return xr.DataArray(
            out,
            dims=spatial_dims,
            coords=spatial_coords,
            name=eff_name,
            attrs=mask_attrs,
        )
    return out


def compare_regions(
    left: Regions,
    right: Regions,
    lon_or_obj: Any,
    lat: Any = None,
    *,
    wrap_lon: bool | int | None = None,
    use_cf: bool | None = None,
) -> dict[str, Any]:
    """Compare two :class:`Regions` collections on a target grid (upstream ``regionmask#356``)."""
    m_left = np.asarray(
        left.mask_3D(lon_or_obj, lat, drop=False, wrap_lon=wrap_lon, use_cf=use_cf, as_numpy=True),
        dtype=bool,
    )
    m_right = np.asarray(
        right.mask_3D(lon_or_obj, lat, drop=False, wrap_lon=wrap_lon, use_cf=use_cf, as_numpy=True),
        dtype=bool,
    )

    left_abbrevs_uniq = len(set(left._abbrevs)) == len(left)
    right_abbrevs_uniq = len(set(right._abbrevs)) == len(right)
    left_names_uniq = len(set(left._names)) == len(left)
    right_names_uniq = len(set(right._names)) == len(right)

    if (
        left_abbrevs_uniq
        and right_abbrevs_uniq
        and (
            bool(set(left._abbrevs) & set(right._abbrevs))
            or not bool(set(left._numbers) & set(right._numbers))
        )
    ):
        left_keys: list[Any] = list(left._abbrevs)
        right_keys: list[Any] = list(right._abbrevs)
    elif left_names_uniq and right_names_uniq and bool(set(left._names) & set(right._names)):
        left_keys = list(left._names)
        right_keys = list(right._names)
    else:
        left_keys = list(left._numbers)
        right_keys = list(right._numbers)

    left_map = {k: i for i, k in enumerate(left_keys)}
    right_map = {k: j for j, k in enumerate(right_keys)}

    only_in_left = [k for k in left_keys if k not in right_map]
    only_in_right = [k for k in right_keys if k not in left_map]
    common_keys = [k for k in left_keys if k in right_map]

    spatial_shape = m_left.shape[1:]
    diff_union = np.zeros(spatial_shape, dtype=bool)
    per_region_iou: dict[Any, float] = {}
    per_region_diff_cells: dict[Any, int] = {}

    for k in common_keys:
        a = m_left[left_map[k]]
        b = m_right[right_map[k]]
        diff_mask = a ^ b
        diff_cnt = int(np.count_nonzero(diff_mask))
        inter = int(np.count_nonzero(a & b))
        union = int(np.count_nonzero(a | b))
        per_region_iou[k] = 1.0 if union == 0 else inter / union
        per_region_diff_cells[k] = diff_cnt
        diff_union |= diff_mask

    for k in only_in_left:
        diff_union |= m_left[left_map[k]]
    for k in only_in_right:
        diff_union |= m_right[right_map[k]]

    return {
        "only_in_left": only_in_left,
        "only_in_right": only_in_right,
        "common_keys": common_keys,
        "changed_cells": int(np.count_nonzero(diff_union)),
        "per_region_iou": per_region_iou,
        "per_region_diff_cells": per_region_diff_cells,
    }


def healpix_centers(
    nside: int,
    nest: bool = True,
    cell_ids: Any = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(lon_deg, lat_deg)`` HEALPix pixel centers in pure Rust (zero ``healpy`` deps)."""
    ids_np = (
        None
        if cell_ids is None
        else np.ascontiguousarray(np.asarray(_unwrap_array_data(cell_ids)), dtype=np.uint64)
    )
    return _rs.healpix_centers(int(nside), nest=bool(nest), cell_ids=ids_np)


class CompactMask3D(ABC):
    """Shared base class for memory-compact 3D region masks (bitpacked and CSR sparse).

    Standardizes region key lookup (``__getitem__``, ``sel``, ``unpack_region``),
    spatial overlap diagnostics (``any``, ``count``), memory reporting (``nbytes``,
    ``compression_ratio``), dense conversions (``to_dense``, ``to_2d``), reducer
    compilation (``compile_reducer``), and direct reduction (``reduce``).
    """

    __slots__ = (
        "_numbers",
        "_abbrevs",
        "_names",
        "_grid",
        "_is_xarray",
        "_key_index",
        "_ambiguous_keys",
    )

    _numbers: list[int]
    _abbrevs: list[str]
    _names: list[str]
    _grid: GridCoords | None
    _is_xarray: bool
    _key_index: dict[Any, int]
    _ambiguous_keys: dict[str, list[int]]

    def _init_compact_metadata(
        self,
        n_regions: int,
        *,
        numbers: Sequence[int] | None = None,
        abbrevs: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        grid: GridCoords | None = None,
        is_xarray: bool = False,
    ) -> None:
        self._numbers = list(range(n_regions)) if numbers is None else [int(v) for v in numbers]
        self._abbrevs = [f"r{n}" for n in self._numbers] if abbrevs is None else [str(v) for v in abbrevs]
        self._names = [f"Region{n}" for n in self._numbers] if names is None else [str(v) for v in names]
        if (
            len(self._numbers) != n_regions
            or len(self._abbrevs) != n_regions
            or len(self._names) != n_regions
        ):
            raise ValueError("numbers, abbrevs, and names must match n_regions")
        self._grid = grid
        self._is_xarray = bool(is_xarray)
        self._key_index, self._ambiguous_keys = _build_key_indices(
            self._numbers, self._names, self._abbrevs, [None] * n_regions
        )

    @property
    def n_regions(self) -> int:
        return len(self._numbers)

    @property
    @abstractmethod
    def spatial_shape(self) -> tuple[int, ...]:
        """Spatial grid shape excluding the leading region axis."""

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.n_regions, *self.spatial_shape)

    @property
    def numbers(self) -> list[int]:
        return list(self._numbers)

    @property
    def abbrevs(self) -> list[str]:
        return list(self._abbrevs)

    @property
    def names(self) -> list[str]:
        return list(self._names)

    @property
    @abstractmethod
    def nbytes(self) -> int:
        """Total memory footprint in bytes of the compact mask buffers."""

    @property
    def _dense_itemsize(self) -> int:
        return 1

    @property
    def compression_ratio(self) -> float:
        dense_bytes = self.n_regions * int(np.prod(self.spatial_shape)) * self._dense_itemsize
        nbytes = self.nbytes
        if nbytes == 0:
            return 1.0
        return float(dense_bytes) / float(nbytes)

    def __len__(self) -> int:
        return self.n_regions

    def _want_xarray(self, as_xarray: bool | None) -> bool:
        return self._is_xarray if as_xarray is None else bool(as_xarray)

    def _wrap_spatial(
        self, arr: NDArray[Any], *, name: str = "mask", attrs: dict[str, Any] | None = None
    ) -> Any:
        if self._grid is None:
            return arr
        xr = _try_import_xarray()
        if xr is None:
            return arr
        coords, dims = _resolve_2d_coords_for_xarray(None, self._grid)
        return xr.DataArray(arr, dims=dims, coords=coords, name=name, attrs=attrs or {})

    def _resolve_pos(self, key: Any) -> int:
        if isinstance(key, slice):
            raise TypeError("expected single region key")
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            idx = self._key_index.get(int(key))
            if idx is not None:
                return idx
        elif isinstance(key, str):
            if key in self._ambiguous_keys:
                raise KeyError(f"Ambiguous region key {key!r}")
            idx = self._key_index.get(key)
            if idx is not None:
                return idx
        raise KeyError(f"Unknown region key {key!r}")

    @abstractmethod
    def _unpack_region_array(self, pos: int) -> NDArray[Any]:
        """Materialize a single region plane at index ``pos`` without expanding all regions."""

    def _empty_region_dtype(self) -> Any:
        return bool

    def unpack_region(
        self,
        key: Any,
        *,
        as_xarray: bool | None = None,
    ) -> Any:
        """Unpack a single region by number, abbrev, or name without expanding others."""
        pos = self._resolve_pos(key)
        arr = self._unpack_region_array(pos)
        if self._want_xarray(as_xarray):
            return self._wrap_spatial(
                arr,
                name="mask",
                attrs={
                    "region": self._numbers[pos],
                    "abbrev": self._abbrevs[pos],
                    "long_name": self._names[pos],
                },
            )
        return arr

    def sel(
        self,
        key: Any,
        *,
        as_xarray: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Select and unpack one or multiple regions by key, slice, or sequence."""
        if isinstance(key, slice):
            positions = list(range(self.n_regions))[key]
        elif isinstance(key, (int, np.integer, str)) and not isinstance(key, bool):
            return self.unpack_region(key, as_xarray=as_xarray)
        else:
            positions = [self._resolve_pos(k) for k in key]
        planes = [self._unpack_region_array(p) for p in positions]
        if planes:
            arr = np.stack(planes, axis=0)
        else:
            arr = np.zeros((0, *self.spatial_shape), dtype=self._empty_region_dtype())
        if self._want_xarray(as_xarray) and self._grid is not None:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_3d_mask_xarray(
                    xr,
                    arr,
                    self._grid,
                    numbers=[self._numbers[p] for p in positions],
                    abbrevs=[self._abbrevs[p] for p in positions],
                    names=[self._names[p] for p in positions],
                    index_coords=index_coords,
                )
        return arr

    def __getitem__(self, key: Any) -> Any:
        return self.sel(key)

    @abstractmethod
    def count(self, *, as_xarray: bool | None = None) -> Any:
        """Count overlapping regions hitting each grid cell."""

    @abstractmethod
    def any(self, *, as_xarray: bool | None = None) -> Any:
        """Compute spatial logical-OR union across all active regions."""

    @abstractmethod
    def to_dense(
        self,
        *,
        as_xarray: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Materialize a dense 3D mask (NumPy or ``xarray.DataArray``)."""

    @abstractmethod
    def to_2d(
        self,
        fill_value: int = -1,
        *,
        as_xarray: bool | None = None,
    ) -> Any:
        """Flatten to a 2D/spatial ``int32`` region-number mask."""

    @abstractmethod
    def compile_reducer(
        self,
        *,
        weights: Any = None,
        cos_lat: bool | None = None,
        lat: Any = None,
    ) -> ReductionPlan:
        """Compile a reusable :class:`ReductionPlan` directly from this compact mask."""

    @abstractmethod
    def reduce(
        self,
        data: Any,
        weights: Any = None,
        kind: str = "mean",
        ddof: int = 0,
        q: float | None = None,
        parallel: bool = True,
        *,
        index_coords: bool = False,
    ) -> Any:
        """Reduce NumPy, ``xarray.DataArray``, or ``xarray.Dataset`` data over this mask."""


class BitpackedMask3D(CompactMask3D):
    """Memory-compact 1-bit bitpacked 3D/N-D overlapping region mask (``regionmask#418``).

    Stores ``(ceil(n_regions / 8), *spatial_shape)`` ``uint8`` LSB-first bitplanes in contiguous
    memory (~8x smaller than ``bool`` and ~64x smaller than ``float64``) and exposes lazy
    single-region unpacking, ``uint64`` 2.5D conversion, population counts, and union views.
    """

    __slots__ = (
        "_data",
        "_n_regions",
    )

    def __init__(
        self,
        data: NDArray[np.uint8],
        n_regions: int,
        *,
        numbers: Sequence[int] | None = None,
        abbrevs: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        grid: GridCoords | None = None,
        is_xarray: bool = False,
    ) -> None:
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.uint8))
        n_reg = int(n_regions)
        if n_reg < 0:
            raise ValueError(f"n_regions must be non-negative, got {n_reg}")
        expected_bytes = (n_reg + 7) // 8
        if arr.ndim < 2 or arr.shape[0] != expected_bytes:
            raise ValueError(
                f"bitpacked data shape {arr.shape} incompatible with n_regions={n_reg} "
                f"(expected first axis {expected_bytes})"
            )
        self._data = arr
        self._n_regions = n_reg
        self._init_compact_metadata(
            n_reg,
            numbers=numbers,
            abbrevs=abbrevs,
            names=names,
            grid=grid,
            is_xarray=is_xarray,
        )

    @property
    def data(self) -> NDArray[np.uint8]:
        return self._data

    @property
    def n_regions(self) -> int:
        return self._n_regions

    @property
    def spatial_shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape[1:])

    @property
    def packed_shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def dtype(self) -> np.dtype[np.uint8]:
        return self._data.dtype

    @property
    def nbytes(self) -> int:
        return int(self._data.nbytes)

    def _unpack_region_array(self, pos: int) -> NDArray[np.bool_]:
        return _rs.unpack_bitmask_region(self._data, self._n_regions, pos)

    def unpack(
        self,
        *,
        as_xarray: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Unpack all bitplanes into a dense ``(n_regions, *spatial_shape)`` boolean mask."""
        arr = _rs.unpack_bitmask_3d(self._data, self._n_regions)
        if self._want_xarray(as_xarray) and self._grid is not None:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_3d_mask_xarray(
                    xr,
                    arr,
                    self._grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    index_coords=index_coords,
                )
        return arr

    def to_dense(
        self,
        *,
        as_xarray: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Alias for :meth:`unpack`."""
        return self.unpack(as_xarray=as_xarray, index_coords=index_coords)

    def to_uint64(self, *, as_xarray: bool | None = None) -> Any:
        """Pack up to 64 region bits into a single ``uint64`` spatial ('2.5D') bitmask."""
        try:
            arr = _rs.bitmask_to_u64(self._data, self._n_regions)
        except Exception as exc:
            if self._n_regions > 64:
                raise ValueError(str(exc)) from exc
            raise
        if self._want_xarray(as_xarray):
            return self._wrap_spatial(
                arr,
                name="mask_uint64",
                attrs={
                    "n_regions": self._n_regions,
                    "region_numbers": list(self._numbers),
                    "region_abbrevs": list(self._abbrevs),
                    "region_names": list(self._names),
                    "bit_order": "lsb",
                },
            )
        return arr

    def count(self, *, as_xarray: bool | None = None) -> Any:
        """Count overlapping regions hitting each grid cell using hardware popcount."""
        arr = _rs.bitmask_count(self._data, self._n_regions)
        if self._want_xarray(as_xarray):
            return self._wrap_spatial(arr, name="region_count")
        return arr

    def any(self, *, as_xarray: bool | None = None) -> Any:
        """Compute spatial logical-OR union across all packed regions."""
        arr = _rs.bitmask_any(self._data, self._n_regions)
        if self._want_xarray(as_xarray):
            return self._wrap_spatial(arr, name="mask_any")
        return arr

    def to_2d(
        self,
        fill_value: int = -1,
        *,
        as_xarray: bool | None = None,
    ) -> Any:
        """Flatten bitplanes to a 2D/spatial ``int32`` region-number mask."""
        arr = _rs.bitmask_to_2d_i32(self._data, self._numbers, fill_value=int(fill_value))
        if self._want_xarray(as_xarray) and self._grid is not None:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_2d_mask_xarray(
                    xr,
                    arr,
                    self._grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    flag="abbrevs",
                    name=str(get_options().get("mask_2d_name", "mask")),
                    fill_value=int(fill_value),
                )
        return arr

    def to_xarray(self, name: str = "mask_bitpacked") -> Any:
        """Wrap raw ``uint8`` bitplanes as a NetCDF/Zarr-friendly ``xarray.DataArray``."""
        xr = import_optional_dependency("xarray", feature="BitpackedMask3D.to_xarray()")
        if self._grid is not None:
            coords, sdims = _resolve_2d_coords_for_xarray(None, self._grid)
            dims = ("bit_plane", *sdims)
        else:
            coords = {}
            dims = ("bit_plane", *(f"dim_{i}" for i in range(len(self.spatial_shape))))
        return xr.DataArray(
            self._data,
            dims=dims,
            coords=coords,
            name=name,
            attrs={
                "n_regions": self._n_regions,
                "region_numbers": list(self._numbers),
                "region_abbrevs": list(self._abbrevs),
                "region_names": list(self._names),
                "bit_order": "lsb",
            },
        )

    @classmethod
    def from_bool_mask(
        cls,
        mask: Any,
        *,
        numbers: Sequence[int] | None = None,
        abbrevs: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
    ) -> BitpackedMask3D:
        """Pack an existing ``(n_regions, *spatial_shape)`` boolean/uint8 array or DataArray."""
        is_xr = is_xarray_object(mask)
        if is_xr:
            coords = getattr(mask, "coords", {})
            if numbers is None and "region" in coords:
                numbers = [int(v) for v in np.asarray(coords["region"].values)]
            if abbrevs is None and "abbrevs" in coords:
                abbrevs = [str(v) for v in np.asarray(coords["abbrevs"].values)]
            if names is None and "names" in coords:
                names = [str(v) for v in np.asarray(coords["names"].values)]
            raw = np.asarray(mask.values)
            grid = None
            if mask.ndim >= 2:
                sdims = tuple(mask.dims[1:])
                scoords = {k: v for k, v in coords.items() if all(d in sdims for d in getattr(v, "dims", ()))}
                grid = GridCoords(
                    kind="nd",
                    lon=np.empty(0, dtype=np.float64),
                    lat=np.empty(0, dtype=np.float64),
                    dims=sdims,
                    coords=scoords,
                    is_xarray=True,
                    is_dask=False,
                    spatial_shape=tuple(raw.shape[1:]),
                )
        else:
            raw = np.asarray(mask)
            grid = None
        if raw.ndim < 2:
            raise ValueError(f"mask must have at least 2 dimensions (n_regions, *spatial), got {raw.shape}")
        if raw.dtype != np.bool_ and raw.dtype != np.uint8:
            raw = raw.astype(bool)
        packed = _rs.pack_bitmask_3d(np.ascontiguousarray(raw))
        return cls(
            packed,
            int(raw.shape[0]),
            numbers=numbers,
            abbrevs=abbrevs,
            names=names,
            grid=grid,
            is_xarray=is_xr,
        )

    def compile_reducer(
        self,
        *,
        weights: Any = None,
        cos_lat: bool | None = None,
        lat: Any = None,
    ) -> ReductionPlan:
        """Compile a :class:`ReductionPlan` directly from these bitplanes without unpacking."""
        eff_cos_lat = (
            bool(cos_lat)
            if cos_lat is not None
            else (isinstance(weights, str) and weights.lower() in ("cos_lat", "area"))
        )
        return ReductionPlan.from_bitpacked_mask(
            self,
            lat=lat,
            weights=weights,
            cos_lat=eff_cos_lat,
        )

    def reduce(
        self,
        data: Any,
        weights: Any = None,
        kind: str = "mean",
        ddof: int = 0,
        q: float | None = None,
        parallel: bool = True,
        *,
        index_coords: bool = False,
    ) -> Any:
        """Reduce NumPy, ``xarray.DataArray``, or ``xarray.Dataset`` data over these bitplanes."""
        plan = self.compile_reducer(weights=weights)
        return plan._reduce(
            data,
            kind=kind,
            drop=False,
            ddof=ddof,
            q=q,
            index_coords=index_coords,
            parallel=parallel,
        )

    def __repr__(self) -> str:
        return (
            f"<regionmaskx.BitpackedMask3D regions={self._n_regions} "
            f"spatial_shape={self.spatial_shape} packed_shape={self.packed_shape} "
            f"ratio={self.compression_ratio:.2f}x>"
        )


class SparseMask3D(CompactMask3D):
    """Metadata-aware CSR sparse 3D ``(region, lat, lon)`` mask wrapper.

    Wraps the Rust ``PySparseMask3D`` CSR buffer with region ``numbers``, ``abbrevs``,
    ``names``, spatial ``grid`` coordinates, ``drop=True`` active-row filtering,
    and full interoperability with ``xarray.DataArray``/``xarray.Dataset`` reductions,
    ``sel()``, ``any()``, ``count()``, ``compile_reducer()``, ``to_dense()``,
    ``to_2d()``, ``flatten_3D_mask()``, and ``plot_3D_mask()``.
    """

    __slots__ = (
        "_inner",
        "_active_rows",
    )

    def __init__(
        self,
        inner: _rs.SparseMask3D,
        *,
        active_rows: Sequence[int] | None = None,
        numbers: Sequence[int] | None = None,
        abbrevs: Sequence[str] | None = None,
        names: Sequence[str] | None = None,
        grid: GridCoords | None = None,
        is_xarray: bool = False,
    ) -> None:
        raw_n = int(inner.n_regions)
        if active_rows is not None:
            rows = [int(r) for r in active_rows]
            for r in rows:
                if r < 0 or r >= raw_n:
                    raise ValueError(f"active row index {r} out of range for inner n_regions={raw_n}")
            if len(rows) == raw_n and rows == list(range(raw_n)):
                self._active_rows: list[int] | None = None
            else:
                kept = set(rows)
                raw_indptr = inner.indptr
                for r in range(raw_n):
                    if r not in kept and int(raw_indptr[r]) != int(raw_indptr[r + 1]):
                        raise ValueError(
                            f"Cannot drop non-empty CSR row {r} without re-indexing sparse buffers"
                        )
                self._active_rows = rows
            n_reg = len(rows)
        else:
            self._active_rows = None
            n_reg = raw_n

        self._inner = inner
        self._init_compact_metadata(
            n_reg,
            numbers=numbers,
            abbrevs=abbrevs,
            names=names,
            grid=grid,
            is_xarray=is_xarray,
        )

    @property
    def n_lat(self) -> int:
        return int(self._inner.n_lat)

    @property
    def n_lon(self) -> int:
        return int(self._inner.n_lon)

    @property
    def nnz(self) -> int:
        return int(self._inner.nnz)

    @property
    def is_fractional(self) -> bool:
        return bool(self._inner.is_fractional)

    @property
    def indptr(self) -> NDArray[np.uintp]:
        raw_indptr = self._inner.indptr
        if self._active_rows is None:
            return raw_indptr
        out = np.empty(len(self._active_rows) + 1, dtype=raw_indptr.dtype)
        out[0] = 0
        for i, r in enumerate(self._active_rows):
            out[i + 1] = raw_indptr[r + 1]
        return out

    @property
    def cell_indices(self) -> NDArray[np.uint32]:
        return self._inner.cell_indices

    @property
    def weights(self) -> NDArray[np.float32] | None:
        return self._inner.weights

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return (self.n_lat, self.n_lon)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n_regions, self.n_lat, self.n_lon)

    @property
    def _dense_itemsize(self) -> int:
        return 4 if self.is_fractional else 1

    @property
    def nbytes(self) -> int:
        indptr_bytes = (self.n_regions + 1) * np.dtype(np.uintp).itemsize
        idx_bytes = self.nnz * np.dtype(np.uint32).itemsize
        wt_bytes = self.nnz * np.dtype(np.float32).itemsize if self.is_fractional else 0
        return int(indptr_bytes + idx_bytes + wt_bytes)

    def _empty_region_dtype(self) -> Any:
        return np.float32 if self.is_fractional else bool

    def _unpack_region_array(self, pos: int) -> NDArray[Any]:
        raw_r = self._active_rows[pos] if self._active_rows is not None else pos
        raw_indptr = self._inner.indptr
        s, e = int(raw_indptr[raw_r]), int(raw_indptr[raw_r + 1])
        n_lat = self.n_lat
        n_lon = self.n_lon
        if self.is_fractional:
            out_f = np.zeros(n_lat * n_lon, dtype=np.float32)
            if s < e:
                cells = self._inner.cell_indices[s:e]
                wts = self._inner.weights
                out_f[cells] = wts[s:e] if wts is not None else 1.0
            return out_f.reshape((n_lat, n_lon))
        out_b = np.zeros(n_lat * n_lon, dtype=np.bool_)
        if s < e:
            out_b[self._inner.cell_indices[s:e]] = True
        return out_b.reshape((n_lat, n_lon))

    def _active_cells(self) -> NDArray[np.uint32]:
        cells = self._inner.cell_indices
        if self.is_fractional:
            wts = self._inner.weights
            if wts is not None:
                cells = cells[wts > 0.0]
        return cells

    def count(self, *, as_xarray: bool | None = None) -> Any:
        """Count overlapping regions hitting each grid cell directly from CSR indices."""
        n_lat = self.n_lat
        n_lon = self.n_lon
        n_cells = n_lat * n_lon
        arr: NDArray[np.uint16]
        if self.nnz == 0 or n_cells == 0:
            arr = np.zeros((n_lat, n_lon), dtype=np.uint16)
        else:
            cells = self._active_cells()
            arr = np.bincount(cells, minlength=n_cells).astype(np.uint16, copy=False).reshape((n_lat, n_lon))
        if self._want_xarray(as_xarray):
            return self._wrap_spatial(arr, name="region_count")
        return arr

    def any(self, *, as_xarray: bool | None = None) -> Any:
        """Compute spatial logical-OR union across all active regions directly from CSR indices."""
        n_lat = self.n_lat
        n_lon = self.n_lon
        out = np.zeros(n_lat * n_lon, dtype=np.bool_)
        if self.nnz > 0:
            out[self._active_cells()] = True
        arr = out.reshape((n_lat, n_lon))
        if self._want_xarray(as_xarray):
            return self._wrap_spatial(arr, name="mask_any")
        return arr

    def to_dense_bool(self) -> NDArray[np.bool_]:
        """Materialize a dense ``(n_regions, n_lat, n_lon)`` ``bool`` NumPy array."""
        if self._active_rows is None:
            return self._inner.to_dense_bool()
        n_reg = self.n_regions
        n_lat = self.n_lat
        n_lon = self.n_lon
        out = np.zeros((n_reg, n_lat * n_lon), dtype=np.bool_)
        indptr = self.indptr
        cells = self._inner.cell_indices
        for i in range(n_reg):
            s, e = int(indptr[i]), int(indptr[i + 1])
            if s < e:
                out[i, cells[s:e]] = True
        return out.reshape((n_reg, n_lat, n_lon))

    def to_dense_frac(self) -> NDArray[np.float32]:
        """Materialize a dense ``(n_regions, n_lat, n_lon)`` ``float32`` NumPy array."""
        if self._active_rows is None:
            return self._inner.to_dense_frac()
        n_reg = self.n_regions
        n_lat = self.n_lat
        n_lon = self.n_lon
        out = np.zeros((n_reg, n_lat * n_lon), dtype=np.float32)
        indptr = self.indptr
        cells = self._inner.cell_indices
        wts = self._inner.weights
        for i in range(n_reg):
            s, e = int(indptr[i]), int(indptr[i + 1])
            if s < e:
                out[i, cells[s:e]] = wts[s:e] if wts is not None else 1.0
        return out.reshape((n_reg, n_lat, n_lon))

    def to_dense(
        self,
        as_xarray: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Materialize a dense 3D boolean or fractional mask (NumPy or ``xarray.DataArray``)."""
        arr: NDArray[Any] = self.to_dense_frac() if self.is_fractional else self.to_dense_bool()
        if self._want_xarray(as_xarray) and self._grid is not None:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_3d_mask_xarray(
                    xr,
                    arr,
                    self._grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    index_coords=index_coords,
                )
        return arr

    def to_2d(
        self,
        fill_value: int = -1,
        as_xarray: bool | None = None,
    ) -> Any:
        """Flatten a boolean sparse mask to a 2D ``int32`` region-number mask."""
        if self.is_fractional:
            raise ValueError(
                "Cannot convert a fractional SparseMask3D to a 2D integer region mask; "
                "use a boolean SparseMask3D instead"
            )
        n_lat = self.n_lat
        n_lon = self.n_lon
        arr = np.full(n_lat * n_lon, int(fill_value), dtype=np.int32)
        indptr = self.indptr
        cells = self._inner.cell_indices
        for i, num in enumerate(self._numbers):
            s, e = int(indptr[i]), int(indptr[i + 1])
            if s < e:
                arr[cells[s:e]] = num
        arr2d = arr.reshape((n_lat, n_lon))
        if self._want_xarray(as_xarray) and self._grid is not None:
            xr = _try_import_xarray()
            if xr is not None:
                return _wrap_2d_mask_xarray(
                    xr,
                    arr2d,
                    self._grid,
                    numbers=self._numbers,
                    abbrevs=self._abbrevs,
                    names=self._names,
                    flag="abbrevs",
                    name=str(get_options().get("mask_2d_name", "mask")),
                    fill_value=int(fill_value),
                )
        return arr2d

    def compile_reducer(
        self,
        *,
        weights: Any = None,
        cos_lat: bool | None = None,
        lat: Any = None,
    ) -> ReductionPlan:
        """Compile a :class:`ReductionPlan` directly from this CSR sparse mask."""
        eff_cos_lat = (
            bool(cos_lat)
            if cos_lat is not None
            else (isinstance(weights, str) and weights.lower() in ("cos_lat", "area"))
        )
        return ReductionPlan.from_sparse_mask(
            self,
            lat=lat,
            weights=weights,
            cos_lat=eff_cos_lat,
        )

    def _reduce_single_da(
        self,
        da: Any,
        *,
        weights_arr: Any,
        kind: str,
        ddof: int,
        q: float | None,
        parallel: bool,
        index_coords: bool,
    ) -> Any:
        if self._grid is not None and all(d in da.dims for d in self._grid.dims):
            da_ordered, lead_dims = _order_xarray_for_grid(da, self._grid)
        elif da.ndim >= 2 and tuple(da.shape[-2:]) == (self.n_lat, self.n_lon):
            da_ordered = da
            lead_dims = tuple(str(d) for d in da.dims[:-2])
        elif self._grid is not None:
            da_ordered, lead_dims = _order_xarray_for_grid(da, self._grid)
        else:
            raise ValueError(
                f"data shape {tuple(int(s) for s in da.shape)} must end with {(self.n_lat, self.n_lon)}"
            )
        arr_np = _coerce_reduction_array(da_ordered.values)
        out = self._inner.reduce(
            arr_np,
            weights=weights_arr,
            kind=kind,
            ddof=ddof,
            q=q,
            parallel=parallel,
        )
        if self._active_rows is not None:
            out = np.ascontiguousarray(out[..., self._active_rows])
        xr = _require_xarray()
        lead_coords = {
            cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
        }
        lead_coords["region"] = ("region", np.asarray(self._numbers, dtype=np.int64))
        lead_coords["abbrevs"] = ("region", np.asarray(self._abbrevs))
        lead_coords["names"] = ("region", np.asarray(self._names))
        da_out = xr.DataArray(
            out,
            dims=(*lead_dims, "region"),
            coords=lead_coords,
            name=getattr(da, "name", None),
            attrs=dict(getattr(da, "attrs", {})),
        )
        return set_region_indexes(da_out) if index_coords else da_out

    def reduce(
        self,
        data: Any,
        weights: Any = None,
        kind: str = "mean",
        ddof: int = 0,
        q: float | None = None,
        parallel: bool = True,
        *,
        index_coords: bool = False,
    ) -> Any:
        """Reduce NumPy, ``xarray.DataArray``, or ``xarray.Dataset`` data over sparse CSR cells."""
        if isinstance(weights, str):
            plan = self.compile_reducer(weights=weights)
            return plan._reduce(
                data,
                kind=kind,
                drop=False,
                ddof=ddof,
                q=q,
                index_coords=index_coords,
                parallel=parallel,
            )

        weights_np: Any = weights
        if weights is not None and is_xarray_object(weights):
            if self._grid is not None and all(d in weights.dims for d in self._grid.dims):
                w_ordered, _ = _order_xarray_for_grid(weights, self._grid)
                weights_np = _coerce_reduction_array(w_ordered.values)
            else:
                weights_np = _coerce_reduction_array(weights.values)

        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _require_xarray()
                out_vars: dict[Any, Any] = {}
                reduced_any = False
                spatial_shape = self.spatial_shape
                sdim = len(spatial_shape)
                for vname, da in data.data_vars.items():
                    matches_dims = self._grid is not None and all(d in da.dims for d in self._grid.dims)
                    matches_tail = (
                        (self._grid is None or not self._grid.is_xarray)
                        and da.ndim >= sdim
                        and tuple(da.shape[-sdim:]) == spatial_shape
                    )
                    if matches_dims or matches_tail:
                        out_vars[vname] = self._reduce_single_da(
                            da,
                            weights_arr=weights_np,
                            kind=kind,
                            ddof=ddof,
                            q=q,
                            parallel=parallel,
                            index_coords=False,
                        )
                        reduced_any = True
                    else:
                        out_vars[vname] = da
                if not reduced_any and len(data.data_vars) > 0:
                    if self._grid is not None:
                        raise ValueError(
                            f"No variables in Dataset contain mask spatial dims {self._grid.dims}"
                        )
                    raise ValueError(f"No variables in Dataset match mask spatial shape {spatial_shape}")
                ds_out = xr.Dataset(out_vars, attrs=dict(data.attrs))
                return set_region_indexes(ds_out) if index_coords else ds_out

            return self._reduce_single_da(
                data,
                weights_arr=weights_np,
                kind=kind,
                ddof=ddof,
                q=q,
                parallel=parallel,
                index_coords=index_coords,
            )

        out = self._inner.reduce(
            data,
            weights=weights_np,
            kind=kind,
            ddof=ddof,
            q=q,
            parallel=parallel,
        )
        if self._active_rows is not None:
            out = np.ascontiguousarray(out[..., self._active_rows])
        return out

    def __repr__(self) -> str:
        kind = "fractional" if self.is_fractional else "bool"
        return (
            f"<regionmaskx.SparseMask3D regions={self.n_regions} "
            f"spatial_shape={self.spatial_shape} nnz={self.nnz} kind={kind}>"
        )


def pack_bitpacked_mask(
    mask: Any,
    *,
    numbers: Sequence[int] | None = None,
    abbrevs: Sequence[str] | None = None,
    names: Sequence[str] | None = None,
) -> BitpackedMask3D:
    """Pack a dense boolean ``(region, *spatial_shape)`` mask into :class:`BitpackedMask3D`."""
    return BitpackedMask3D.from_bool_mask(mask, numbers=numbers, abbrevs=abbrevs, names=names)


def unpack_bitpacked_mask(
    packed: Any,
    n_regions: int | None = None,
    *,
    region: Any = None,
) -> Any:
    """Unpack a :class:`BitpackedMask3D`, raw ``uint8`` bitplane array, or ``uint64`` bitmask."""
    if isinstance(packed, BitpackedMask3D):
        return packed.unpack() if region is None else packed.sel(region)

    is_xr = is_xarray_object(packed)
    attrs = dict(getattr(packed, "attrs", {})) if is_xr else {}
    n_reg = int(attrs["n_regions"]) if (n_regions is None and "n_regions" in attrs) else n_regions
    arr = np.asarray(packed.values if is_xr else packed)

    if arr.dtype == np.uint64:
        if n_reg is None:
            raise ValueError(
                "unpack_bitpacked_mask requires n_regions when unpacking a uint64 bitmask without attrs['n_regions']"
            )
        if n_reg < 0 or n_reg > 64:
            raise ValueError(f"uint64 bitmask supports 0..=64 regions, got {n_reg}")
        if region is not None:
            pos = int(region)
            if pos < 0 or pos >= n_reg:
                raise IndexError(f"region bit {pos} out of range for n_regions={n_reg}")
            out = ((arr >> np.uint64(pos)) & np.uint64(1)) != 0
            return out
        if n_reg == 0:
            out = np.zeros((0, *arr.shape), dtype=bool)
        else:
            shifts = np.arange(n_reg, dtype=np.uint64)
            out = np.moveaxis(((arr[..., None] >> shifts) & np.uint64(1)) != 0, -1, 0)
    else:
        if n_reg is None:
            raise ValueError("unpack_bitpacked_mask requires n_regions when unpacking a raw uint8 array")
        u8_arr = np.ascontiguousarray(arr, dtype=np.uint8)
        if region is not None:
            out = _rs.unpack_bitmask_region(u8_arr, int(n_reg), int(region))
        else:
            out = _rs.unpack_bitmask_3d(u8_arr, int(n_reg))

    if is_xr:
        xr = _try_import_xarray()
        if xr is not None:
            coords = dict(getattr(packed, "coords", {}))
            sdims = tuple(packed.dims[1:]) if arr.dtype != np.uint64 else tuple(packed.dims)
            scoords = {k: v for k, v in coords.items() if all(d in sdims for d in getattr(v, "dims", ()))}
            if region is not None:
                return xr.DataArray(out, dims=sdims, coords=scoords, name="mask")
            if "region_numbers" in attrs:
                scoords["region"] = ("region", np.asarray(attrs["region_numbers"], dtype=np.int64))
            if "region_abbrevs" in attrs:
                scoords["abbrevs"] = ("region", np.asarray(attrs["region_abbrevs"]))
            if "region_names" in attrs:
                scoords["names"] = ("region", np.asarray(attrs["region_names"]))
            return xr.DataArray(out, dims=("region", *sdims), coords=scoords, name="mask")
    return out
