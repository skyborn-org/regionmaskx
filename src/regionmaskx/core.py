"""Core `Regions` and `_OneRegion` classes and functional masking/reduction helpers."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import _regionmaskx_rs as _rs
from .coords import (
    _LAT_CANDIDATES,
    GridCoords,
    _as_f64_contiguous,
    _find_cf_coord,
    _maybe_convert_radians,
    dask_mask_healpix,
    dask_mask_rectilinear,
    dask_mask_unstructured,
    dask_reduce,
    detect_coord_pair,
    detect_healpix_grid,
    extract_grid_coords,
    is_dask_collection,
    is_xarray_object,
    validate_bounds_and_crs,
)
from .options import get_options


def _try_import_xarray() -> Any | None:
    try:
        import xarray as xr

        return xr
    except ImportError:
        return None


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
        lines.append(
            f"  {idx:>3} | {numbers[idx]:>6} | {abbrevs[idx]:<6} | {iso:<6} | {names[idx]}"
        )
    if len(indices) > 20:
        lines.append(f"  ... ({len(indices) - 20} more matches)")
    return "\n".join(lines)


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
    attrs: dict[str, Any] = {}
    is_str = arr.dtype.kind in ("U", "S", "T")
    if flag == "abbrevs":
        if not is_str:
            attrs["flag_values"] = np.asarray(numbers)
            attrs["flag_meanings"] = " ".join(a.replace(" ", "_") for a in abbrevs)
    elif flag == "names":
        if not is_str:
            attrs["flag_values"] = np.asarray(numbers)
            attrs["flag_meanings"] = " ".join(n.replace(" ", "_") for n in names)
    elif flag is not None:
        raise ValueError(f"flag must be 'abbrevs', 'names', or None; got {flag!r}")

    if fill_value is not None and np.issubdtype(arr.dtype, np.integer):
        attrs["_FillValue"] = int(fill_value)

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
            raise ValueError(
                f"DataArray dims {da.dims} do not contain expected spatial dims {grid.dims}"
            )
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
        raise ValueError(
            f"Unknown weights preset {weights!r}; expected 'cos_lat', 'area', array, or None"
        )
    if weights is not None:
        if is_xarray_object(weights) and grid.kind in ("rectilinear", "curvilinear") and weights.ndim == 2:
            if tuple(weights.dims) == (grid.dims[1], grid.dims[0]):
                weights = weights.transpose(*grid.dims)
            elif tuple(weights.dims) != grid.dims:
                raise ValueError(
                    f"weights dims {weights.dims} incompatible with grid dims {grid.dims}"
                )
        elif is_xarray_object(weights) and grid.kind == "nd" and tuple(weights.dims) != grid.dims:
            if set(weights.dims) == set(grid.dims):
                weights = weights.transpose(*grid.dims)
            else:
                raise ValueError(
                    f"weights dims {weights.dims} incompatible with N-D grid dims {grid.dims}"
                )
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
) -> Any:
    keep_indices = list(range(len(meta._numbers)))
    if drop:
        if kind == "count":
            keep_mask = np.any(out > 0, axis=tuple(range(out.ndim - 1)))
        else:
            keep_mask = np.any(np.isfinite(out), axis=tuple(range(out.ndim - 1)))
        keep_indices = [i for i, k in enumerate(keep_mask) if k]
        out = out[..., keep_indices]

    if is_xr:
        xr = _try_import_xarray()
        lead_coords = {
            cname: cval
            for cname, cval in da_ordered.coords.items()
            if all(d in lead_dims for d in cval.dims)
        }
        lead_coords["region"] = (
            "region",
            np.asarray([meta._numbers[i] for i in keep_indices], dtype=np.int64),
        )
        lead_coords["abbrevs"] = ("region", np.asarray([meta._abbrevs[i] for i in keep_indices]))
        lead_coords["names"] = ("region", np.asarray([meta._names[i] for i in keep_indices]))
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
        "_rs_plan",
        "_grid",
        "_weights_np",
        "_cos_lat",
        "_fractional",
        "_area_mode",
        "_edge_rule",
        "_wrap_lon",
        "_use_overlap_resolution",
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
        weights_np: NDArray[Any] | None = None,
        cos_lat: bool = False,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        use_overlap_resolution: bool = True,
    ) -> None:
        self._regions = regions
        if regions is not None:
            self._numbers = list(regions._numbers)
            self._names = list(regions._names)
            self._abbrevs = list(regions._abbrevs)
        else:
            n_reg = rs_plan.n_regions
            self._numbers = list(range(n_reg)) if numbers is None else [int(x) for x in numbers]
            self._names = (
                [f"Region{n}" for n in self._numbers]
                if names is None
                else [str(x) for x in names]
            )
            self._abbrevs = (
                [f"r{n}" for n in self._numbers]
                if abbrevs is None
                else [str(x) for x in abbrevs]
            )
        self._rs_plan = rs_plan
        self._grid = grid
        self._weights_np = weights_np
        self._cos_lat = cos_lat
        self._fractional = fractional
        self._area_mode = area_mode
        self._edge_rule = edge_rule
        self._wrap_lon = wrap_lon
        self._use_overlap_resolution = use_overlap_resolution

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
                    else (("y", "x") if len(spatial_shape) == 2 else tuple(f"dim_{i}" for i in range(len(spatial_shape))))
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
                else (("y", "x") if len(spatial_shape) == 2 else tuple(f"dim_{i}" for i in range(len(spatial_shape))))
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
                    else (("cell",) if len(spatial_shape) == 1 else tuple(f"dim_{i}" for i in range(len(spatial_shape))))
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
            w_raw = getattr(w_obj, "data", w_obj)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_np = np.ascontiguousarray(np.asarray(w_raw), dtype=np.float64)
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
            lat_raw = _as_f64_contiguous(getattr(lat_obj, "data", lat_obj), "lat")
            lat_deg = _maybe_convert_radians(
                lat_raw, lat_obj, getattr(lat_obj, "name", "lat") or "lat"
            )
            lat_np = np.ascontiguousarray(lat_deg.ravel(), dtype=np.float64)

        if is_3d_mask:
            n_reg = int(arr.shape[0])
            num_list = list(range(n_reg)) if inferred_nums is None else [int(x) for x in inferred_nums]
            if len(num_list) != n_reg:
                raise ValueError(
                    f"region_numbers length ({len(num_list)}) != mask first dimension ({n_reg})"
                )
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
            [f"Region{n}" for n in num_list]
            if inferred_names is None
            else [str(x) for x in inferred_names]
        )
        abbrev_list = (
            [f"r{n}" for n in num_list]
            if inferred_abbrevs is None
            else [str(x) for x in inferred_abbrevs]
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
        index_coords: bool = False,
    ) -> Any:
        parallel = bool(get_options()["parallel"])
        if is_dask_collection(da_ordered):
            if drop:
                raise ValueError(
                    "drop=True is not supported for lazy Dask reductions because active non-NaN "
                    "regions depend on deferred data values; pass drop=False or call .compute() first."
                )
            if self._regions is None and _is_multi_spatial_chunk(da_ordered, self._grid) and self._grid.kind not in ("rectilinear", "curvilinear"):
                raise ValueError(
                    "Multi-spatial-chunk Dask reductions on 1D/ND raw-mask ReductionPlans require "
                    "a single spatial chunk or explicit .compute()."
                )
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
                parallel=parallel,
                ddof=ddof,
                q=q,
                region_coords={
                    "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                    "abbrevs": ("region", np.asarray(self._abbrevs)),
                    "names": ("region", np.asarray(self._names)),
                },
                rs_plan=self._rs_plan,
            )
            return set_region_indexes(res) if index_coords else res

        arr_np = np.asarray(da_ordered.data)
        if arr_np.dtype not in (np.float32, np.float64):
            arr_np = arr_np.astype(np.float64, copy=False)
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], self._rs_plan.n_cells))
        out = self._rs_plan.reduce(arr_np, kind=kind, ddof=ddof, q=q, parallel=parallel)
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
        )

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
        index_coords: bool = False,
    ) -> Any:
        if is_xarray_object(data):
            if hasattr(data, "data_vars"):
                xr = _try_import_xarray()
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
                            index_coords=False,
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

            da_ordered, lead_dims = self._order_xarray_for_plan(data)
            return self._reduce_ordered_da(
                da_ordered,
                lead_dims,
                orig_da=data,
                kind=kind,
                drop=drop,
                ddof=ddof,
                q=q,
                index_coords=index_coords,
            )

        if is_dask_collection(data):
            raise TypeError(
                "Pass an xarray.DataArray wrapping the Dask array (with matching dims) to reduce lazily"
            )
        arr_np = np.asarray(data)
        if arr_np.dtype not in (np.float32, np.float64):
            arr_np = arr_np.astype(np.float64, copy=False)
        if self._grid.kind == "nd" and self._grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(self._grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], self._rs_plan.n_cells))
        parallel = bool(get_options()["parallel"])
        out = self._rs_plan.reduce(arr_np, kind=kind, ddof=ddof, q=q, parallel=parallel)
        return _finalize_drop_and_wrap(
            self, out, kind=kind, drop=drop, is_xr=False
        )

    def mean(self, data: Any, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Compute NaN-safe weighted regional mean using this pre-compiled plan."""
        return self._reduce(data, kind="mean", drop=drop, index_coords=index_coords)

    def sum(self, data: Any, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Compute NaN-safe weighted regional sum using this pre-compiled plan."""
        return self._reduce(data, kind="sum", drop=drop, index_coords=index_coords)

    def count(self, data: Any, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Count valid (non-NaN) grid cells per region using this pre-compiled plan."""
        return self._reduce(data, kind="count", drop=drop, index_coords=index_coords)

    def std(self, data: Any, ddof: int = 0, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Compute NaN-safe weighted/unweighted regional standard deviation."""
        return self._reduce(data, kind="std", ddof=ddof, drop=drop, index_coords=index_coords)

    def var(self, data: Any, ddof: int = 0, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Compute NaN-safe weighted/unweighted regional variance."""
        return self._reduce(data, kind="var", ddof=ddof, drop=drop, index_coords=index_coords)

    def min(self, data: Any, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Compute NaN-safe regional minimum."""
        return self._reduce(data, kind="min", drop=drop, index_coords=index_coords)

    def max(self, data: Any, drop: bool = False, *, index_coords: bool = False) -> Any:
        """Compute NaN-safe regional maximum."""
        return self._reduce(data, kind="max", drop=drop, index_coords=index_coords)

    def quantile(
        self, data: Any, q: float = 0.5, drop: bool = False, *, index_coords: bool = False
    ) -> Any:
        """Compute NaN-safe weighted/unweighted regional quantile in ``[0.0, 1.0]``."""
        return self._reduce(data, kind="quantile", q=float(q), drop=drop, index_coords=index_coords)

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

    def mask(self, lon_or_obj: Any, lat: Any = None, **kwargs: Any) -> Any:
        """Create a 2D mask for this single region."""
        return self.to_regions().mask(lon_or_obj, lat, **kwargs)

    def mask_3D(self, lon_or_obj: Any, lat: Any = None, **kwargs: Any) -> Any:
        """Create a 3D ``(region, ...)`` boolean mask for this single region."""
        return self.to_regions().mask_3D(lon_or_obj, lat, **kwargs)

    def mask_3D_frac(self, lon_or_obj: Any = None, lat: Any = None, **kwargs: Any) -> Any:
        """Compute analytical cell-polygon fractional overlap for this single region."""
        return self.to_regions().mask_3D_frac(lon_or_obj, lat, **kwargs)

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

    def plot(self, **kwargs: Any) -> Any:
        """Plot this single region on a Cartopy GeoAxes."""
        return self.to_regions().plot(**kwargs)

    def plot_regions(self, **kwargs: Any) -> Any:
        """Plot this single region on a standard Matplotlib Axes."""
        return self.to_regions().plot_regions(**kwargs)

    def __add__(self, other: Regions | _OneRegion) -> Regions:
        rhs = other.to_regions() if isinstance(other, _OneRegion) else other
        return self.to_regions().union(rhs)

    def __repr__(self) -> str:
        return (
            f"<regionmaskx._OneRegion {self.number}: "
            f"{self.name} ({self.abbrev}) bounds={self.bounds}>"
        )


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
            name_list = (
                [f"Region{n}" for n in num_list]
                if names is None
                else [str(x) for x in names]
            )
            abbrev_list = (
                [f"r{n}" for n in num_list]
                if abbrevs is None
                else [str(x) for x in abbrevs]
            )
            iso_list = [None] * n_reg if iso_a3s is None else list(iso_a3s)

            if len(num_list) != n_reg or len(name_list) != n_reg or len(abbrev_list) != n_reg:
                raise ValueError(
                    "outlines, numbers, names, and abbrevs must have the same length"
                )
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
    def iso_a3s(self) -> list[str | None]:
        return list(self._iso_a3s)

    @property
    def name(self) -> str:
        return self._name

    @property
    def source(self) -> str | None:
        return self._source

    @property
    def overlap(self) -> bool | None:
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
            from shapely.geometry import MultiPolygon, Polygon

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
        return [self[i].coords for i in self._numbers]

    def __len__(self) -> int:
        return len(self._numbers)

    def __iter__(self) -> Iterator[_OneRegion]:
        for idx in range(len(self)):
            yield _OneRegion(self, idx)

    def __contains__(self, key: Any) -> bool:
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
            raise KeyError(f"Region number {int(key)!r} not found in {self._name!r}")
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
            raise KeyError(f"Region key {key!r} not found in {self._name!r}")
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
            col: [vals[i] for i in indices]
            for col, vals in self._metadata.items()
            if len(vals) == len(self)
        }
        return Regions(
            sub_prep,
            numbers=[self._numbers[i] for i in indices],
            names=[self._names[i] for i in indices],
            abbrevs=[self._abbrevs[i] for i in indices],
            name=self._name,
            source=self._source,
            overlap=self._overlap,
            crs=self._crs,
            iso_a3s=[self._iso_a3s[i] for i in indices],
            metadata=sub_meta,
        )

    def subset(self, keys: Iterable[int | str]) -> Regions:
        """Return a new :class:`Regions` containing only the selected keys."""
        indices = [self._resolve_single_key(k) for k in keys]
        return self._subset_by_indices(indices)

    def __getitem__(
        self, key: int | np.integer | str | slice | Iterable[int | str]
    ) -> _OneRegion | Regions:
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
                    raise IndexError(
                        f"Boolean mask length {len(items)} != region count {len(self)}"
                    )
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
            overlap=True if (self._overlap or rhs._overlap) else self._overlap,
            crs=self._crs or rhs._crs,
            iso_a3s=self._iso_a3s + rhs._iso_a3s,
            metadata=merged_meta,
        )

    def __add__(self, other: Regions | _OneRegion) -> Regions:
        return self.union(other)

    # ------------------------------------------------------------------
    # Constructors & Converters
    # ------------------------------------------------------------------

    @classmethod
    def from_geodataframe(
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
    ) -> Regions:
        """Create :class:`Regions` from a ``geopandas.GeoDataFrame`` preserving metadata columns."""
        n_rows = len(geodataframe)
        if n_rows == 0:
            raise ValueError("GeoDataFrame is empty")

        def _resolve_col(arg: Any, default_vals: list[Any], transform: Any) -> list[Any]:
            if arg is None:
                return default_vals
            if isinstance(arg, str):
                return [transform(v) for v in geodataframe[arg].tolist()]
            return [transform(v) for v in arg]

        num_list = _resolve_col(numbers, list(range(n_rows)), int)
        name_list = _resolve_col(names, [f"Region{n}" for n in num_list], str)
        if abbrevs == "from_names":
            abbrev_list = [s[:6] for s in name_list]
        else:
            abbrev_list = _resolve_col(abbrevs, [f"r{n}" for n in num_list], str)

        iso_list: list[str | None]
        if "iso_a3" in geodataframe.columns:
            iso_list = [None if v is None else str(v) for v in geodataframe["iso_a3"].tolist()]
        elif "ISO_A3" in geodataframe.columns:
            iso_list = [None if v is None else str(v) for v in geodataframe["ISO_A3"].tolist()]
        else:
            iso_list = [None] * n_rows

        geom_col = geodataframe.geometry.name
        metadata: dict[str, list[Any]] = {}
        for col in geodataframe.columns:
            if col != geom_col:
                metadata[str(col)] = geodataframe[col].tolist()

        crs_str = str(geodataframe.crs) if getattr(geodataframe, "crs", None) is not None else "EPSG:4326"
        geoms = geodataframe.geometry.tolist()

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
    ) -> Regions:
        """Pure-Rust reader for ``.shp``, ``.geojson``/``.json``, and ``.rmx.zst`` files (zero GDAL/GeoPandas)."""
        p = Path(path)
        suffix = p.suffix.lower()
        name_val = name or p.stem
        src_val = source or str(p)

        if suffix == ".zst" or str(p).lower().endswith(".rmx.zst"):
            return cls.from_pack(p, dataset_id=dataset_id, name=name_val, source=src_val)

        if suffix in (".geojson", ".json"):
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
                "supported pure-Rust formats: .shp, .geojson, .json, .rmx.zst"
            )

        return cls(
            prep,
            name=name_val,
            source=src_val,
            overlap=overlap,
            crs="EPSG:4326",
            metadata=cols,
        )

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

    def to_dataframe(self) -> Any:
        """Return region metadata as a ``pandas.DataFrame`` (lazy pandas import)."""
        import pandas as pd

        data: dict[str, Any] = {
            "numbers": self._numbers,
            "abbrevs": self._abbrevs,
            "names": self._names,
        }
        if any(x is not None for x in self._iso_a3s):
            data["iso_a3"] = self._iso_a3s
        for col, vals in self._metadata.items():
            if col not in data and len(vals) == len(self):
                data[col] = vals
        return pd.DataFrame(data)

    def to_geoseries(self) -> Any:
        """Return region geometries as a ``geopandas.GeoSeries`` (lazy geopandas import)."""
        import geopandas as gpd

        return gpd.GeoSeries(self.polygons, crs=self._crs or "EPSG:4326")

    def to_geodataframe(self) -> Any:
        """Return regions and preserved metadata as a ``geopandas.GeoDataFrame``."""
        import geopandas as gpd

        df = self.to_dataframe()
        return gpd.GeoDataFrame(df, geometry=self.polygons, crs=self._crs or "EPSG:4326")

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

    def _resolve_wrap_lon(self, wrap_lon: bool | None) -> bool:
        if wrap_lon is not None:
            return bool(wrap_lon)
        return not self._is_projected_crs()

    def to_crs(self, target_crs: Any) -> Regions:
        """Reproject all region polygon rings to *target_crs* (lazy ``pyproj`` import)."""
        try:
            import pyproj
        except ImportError as exc:
            raise ImportError(
                "pyproj is required for Regions.to_crs(); install it with `pip install pyproj`."
            ) from exc

        if self._crs is None:
            raise ValueError("Cannot reproject Regions with crs=None")

        transformer = pyproj.Transformer.from_crs(self._crs, target_crs, always_xy=True)
        new_geoms: list[dict[str, Any]] = []
        for idx in range(len(self)):
            parts = self._prepared.ring_coords(idx)
            poly_coords: list[list[NDArray[np.float64]]] = []
            for part in parts:
                rings_coords: list[NDArray[np.float64]] = []
                for lons, lats in part:
                    tx, ty = transformer.transform(
                        np.asarray(lons, dtype=np.float64),
                        np.asarray(lats, dtype=np.float64),
                    )
                    rings_coords.append(np.column_stack((tx, ty)))
                poly_coords.append(rings_coords)
            if len(poly_coords) == 1:
                new_geoms.append({"type": "Polygon", "coordinates": poly_coords[0]})
            else:
                new_geoms.append({"type": "MultiPolygon", "coordinates": poly_coords})

        return Regions(
            new_geoms,
            numbers=self._numbers,
            names=self._names,
            abbrevs=self._abbrevs,
            name=self._name,
            source=self._source,
            overlap=self._overlap,
            crs=str(target_crs),
            iso_a3s=self._iso_a3s,
            metadata=self._metadata,
        )

    # ------------------------------------------------------------------
    # Masking API
    # ------------------------------------------------------------------

    def _effective_overlap_resolution(self, overlap: bool | None) -> bool:
        use_ov = self._overlap if overlap is None else bool(overlap)
        # In regionmask, overlap=False/None resolves overlaps (keeps last/first cleanly),
        # whereas overlap=True raises on 2D mask() or preserves all in 3D.
        return not bool(use_ov)

    def mask(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        *,
        dtype: Any = None,
        fill_value: int = -1,
        flag: str | None = "abbrevs",
        wrap_lon: bool | None = None,
        edge_rule: str = "regionmask",
        use_cf: bool | None = None,
        overlap: bool | None = None,
        unstructured: bool = False,
        as_numpy: bool | None = None,
        min_frac: float | None = None,
    ) -> Any:
        """Create a 2D integer (``int16``/``int32``, ``-1`` sentinel), ``float64``, or ``str`` region mask."""
        effective_overlap = self._overlap if overlap is None else bool(overlap)
        if effective_overlap:
            raise ValueError(
                "Creating a 2D mask with overlapping regions yields ambiguous results. "
                "Use mask_3D() instead, or pass overlap=False to force overlap resolution."
            )
        mf = _validate_min_frac(min_frac)
        opts = get_options()
        wrap = self._resolve_wrap_lon(wrap_lon)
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
        area_mode_eff = "planar" if (mf is not None and self._is_projected_crs()) else "spherical"

        # Dask spatial chunk fast path when lon_or_obj is a Dask-backed DataArray
        if (
            lat is None
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        ):
            grid = extract_grid_coords(lon_or_obj, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            if mf is not None and grid.kind not in ("rectilinear", "curvilinear"):
                raise NotImplementedError(
                    f"min_frac is supported on 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
                )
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
                    mode="2d",
                    map_numbers=not is_str_dtype,
                    fill_value=eff_fill,
                    dtype=req_dtype,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                    str_labels=str_labels,
                    spatial_chunks=spatial_chunks,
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
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    str_labels=str_labels,
                    cell_chunks=c_chunks,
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
                    edge_rule=edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    str_labels=str_labels,
                    cell_chunks=c_chunks,
                )
        else:
            grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            if mf is not None and grid.kind not in ("rectilinear", "curvilinear"):
                raise NotImplementedError(
                    f"min_frac is supported on 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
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
                edge_rule=edge_rule,
                use_ov_res=use_ov_res,
                parallel=parallel,
            )
        elif grid.kind == "rectilinear":
            if is_str_dtype:
                arr = self._prepared.mask_rectilinear_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=False,
                    fill_value=-1,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            elif req_dtype == "int16":
                arr = self._prepared.mask_rectilinear_i16(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    fill_value=eff_fill,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            elif req_dtype == "int32":
                arr = self._prepared.mask_rectilinear_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    fill_value=eff_fill,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            else:
                arr = self._prepared.mask_rectilinear_f64(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
        elif grid.kind == "curvilinear":
            if is_str_dtype:
                arr = self._prepared.mask_curvilinear_i32(
                    grid.lon,
                    grid.lat,
                    map_numbers=False,
                    fill_value=-1,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                arr = self._prepared.mask_unstructured_f64(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    edge_rule=edge_rule,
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
                    fill_value=None if req_dtype in ("float64", "str") else eff_fill,
                )
        return arr

    def mask_3D(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        *,
        drop: bool = True,
        wrap_lon: bool | None = None,
        edge_rule: str = "regionmask",
        use_cf: bool | None = None,
        overlap: bool | None = None,
        unstructured: bool = False,
        sparse: bool = False,
        as_numpy: bool | None = None,
        min_frac: float | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Create a 3D ``(region, ...)`` boolean mask (or CSR :class:`SparseMask3D` when ``sparse=True``)."""
        mf = _validate_min_frac(min_frac)
        opts = get_options()
        wrap = self._resolve_wrap_lon(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)
        area_mode_eff = "planar" if (mf is not None and self._is_projected_crs()) else "spherical"

        if (
            lat is None
            and not sparse
            and not drop
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        ):
            grid = extract_grid_coords(lon_or_obj, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            if mf is not None and grid.kind not in ("rectilinear", "curvilinear"):
                raise NotImplementedError(
                    f"min_frac is supported on 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
                )
            if grid.kind == "rectilinear":
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lat.size,))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.size,))),
                )
                da_out = dask_mask_rectilinear(
                    self._prepared,
                    grid.lon_source,
                    grid.lat_source,
                    mode="3d_bool",
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                    region_coords={
                        "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                        "abbrevs": ("region", np.asarray(self._abbrevs)),
                        "names": ("region", np.asarray(self._names)),
                    },
                    spatial_chunks=spatial_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
            if grid.kind == "unstructured":
                cell_dim = grid.dims[0]
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                c_chunks = tuple(chunksizes.get(cell_dim, (grid.lon.size,)))
                da_out = dask_mask_unstructured(
                    self._prepared,
                    grid,
                    mode="3d_bool",
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords={
                        "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                        "abbrevs": ("region", np.asarray(self._abbrevs)),
                        "names": ("region", np.asarray(self._names)),
                    },
                    cell_chunks=c_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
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
                da_out = dask_mask_healpix(
                    self._prepared,
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    cell_dim=cell_dim,
                    coords=grid.coords,
                    mode="3d_bool",
                    edge_rule=edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords={
                        "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                        "abbrevs": ("region", np.asarray(self._abbrevs)),
                        "names": ("region", np.asarray(self._names)),
                    },
                    cell_chunks=c_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out
        else:
            grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            if mf is not None and grid.kind not in ("rectilinear", "curvilinear"):
                raise NotImplementedError(
                    f"min_frac is supported on 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
                )

        if sparse:
            if grid.kind != "rectilinear":
                raise NotImplementedError("sparse=True currently supports 1D rectilinear grids")
            return self._prepared.mask_rectilinear_3d_sparse(
                grid.lon,
                grid.lat,
                fractional=False,
                area_mode=area_mode_eff,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
                min_frac=mf,
            )

        keep_indices: list[int]
        if grid.kind == "healpix":
            assert grid.healpix_nside is not None
            if drop:
                keep_indices, arr = self._prepared.mask_healpix_3d_bool_active(
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    edge_rule=edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                keep_indices = list(range(len(self)))
                arr = self._prepared.mask_healpix_3d_bool(
                    grid.healpix_nside,
                    nest=grid.healpix_nest,
                    cell_ids=grid.healpix_cell_ids,
                    edge_rule=edge_rule,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
        elif grid.kind == "rectilinear":
            if drop:
                keep_indices, arr = self._prepared.mask_rectilinear_3d_bool_active(
                    grid.lon,
                    grid.lat,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
            else:
                keep_indices = list(range(len(self)))
                arr = self._prepared.mask_rectilinear_3d_bool(
                    grid.lon,
                    grid.lat,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    min_frac=mf,
                )
        elif grid.kind == "curvilinear":
            if drop:
                keep_indices, arr = self._prepared.mask_curvilinear_3d_bool_active(
                    grid.lon,
                    grid.lat,
                    area_mode=area_mode_eff,
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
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
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
            else:
                keep_indices = list(range(len(self)))
                arr = self._prepared.mask_unstructured_3d_bool(
                    grid.lon,
                    grid.lat,
                    edge_rule=edge_rule,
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
        edge_rule: str = "regionmask",
        overlap: bool | None = None,
        as_numpy: bool | None = None,
        chunks: int | tuple[int, ...] | None = None,
    ) -> Any:
        """Create a 1D HEALPix region mask directly from ``nside`` without allocating ``lon``/``lat``."""
        effective_overlap = self._overlap if overlap is None else bool(overlap)
        if effective_overlap:
            raise ValueError(
                "Creating a 1D/2D mask with overlapping regions yields ambiguous results. "
                "Use mask_3D() instead, or pass overlap=False to force overlap resolution."
            )
        opts = get_options()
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
            else np.ascontiguousarray(np.asarray(getattr(cell_ids, "data", cell_ids)), dtype=np.uint64)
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
        wrap_lon: bool | None = None,
        edge_rule: str = "regionmask",
        use_cf: bool | None = None,
        overlap: bool | None = None,
        dtype: Any = "float32",
        sparse: bool = False,
        as_numpy: bool | None = None,
        index_coords: bool = False,
    ) -> Any:
        """Compute exact analytical cell-polygon fractional overlap in ``[0.0, 1.0]``."""
        opts = get_options()
        wrap = self._resolve_wrap_lon(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)

        is_f64 = dtype in ("float64", np.float64, float)
        if not is_f64 and dtype not in ("float32", np.float32, None):
            raise ValueError(f"Unsupported fractional mask dtype {dtype!r}")

        if (
            lat is None
            and lon_b is None
            and lat_b is None
            and not sparse
            and not drop
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        ):
            grid = extract_grid_coords(lon_or_obj, use_cf=use_cf)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            if grid.kind == "rectilinear":
                lat_dim, lon_dim = grid.dims
                chunksizes = getattr(lon_or_obj, "chunksizes", {})
                spatial_chunks = (
                    tuple(chunksizes.get(lat_dim, (grid.lat.size,))),
                    tuple(chunksizes.get(lon_dim, (grid.lon.size,))),
                )
                da_out = dask_mask_rectilinear(
                    self._prepared,
                    grid.lon_source,
                    grid.lat_source,
                    mode="3d_frac",
                    dtype="float64" if is_f64 else "float32",
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    region_coords={
                        "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                        "abbrevs": ("region", np.asarray(self._abbrevs)),
                        "names": ("region", np.asarray(self._names)),
                    },
                    spatial_chunks=spatial_chunks,
                )
                return set_region_indexes(da_out) if index_coords else da_out

        if lon_or_obj is None and lat is None and lon_b is not None and lat_b is not None:
            lb_arr = np.ascontiguousarray(np.asarray(getattr(lon_b, "data", lon_b)), dtype=np.float64)
            pb_arr = np.ascontiguousarray(np.asarray(getattr(lat_b, "data", lat_b)), dtype=np.float64)
            if lb_arr.ndim != 2 or pb_arr.ndim != 2 or lb_arr.shape != pb_arr.shape:
                raise ValueError("lon_b and lat_b must be 2D arrays with matching shapes")
            cen_lon = 0.25 * (lb_arr[:-1, :-1] + lb_arr[:-1, 1:] + lb_arr[1:, :-1] + lb_arr[1:, 1:])
            cen_lat = 0.25 * (pb_arr[:-1, :-1] + pb_arr[:-1, 1:] + pb_arr[1:, :-1] + pb_arr[1:, 1:])
            grid = extract_grid_coords(cen_lon, cen_lat, use_cf=use_cf)
        else:
            grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf)
            lb_arr = (
                None
                if lon_b is None
                else np.ascontiguousarray(np.asarray(getattr(lon_b, "data", lon_b)), dtype=np.float64)
            )
            pb_arr = (
                None
                if lat_b is None
                else np.ascontiguousarray(np.asarray(getattr(lat_b, "data", lat_b)), dtype=np.float64)
            )

        validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
        if grid.kind not in ("rectilinear", "curvilinear"):
            raise NotImplementedError(
                f"Analytical mask_3D_frac supports 1D rectilinear and 2D curvilinear grids; got {grid.kind!r}"
            )

        if sparse:
            if grid.kind != "rectilinear":
                raise NotImplementedError("sparse=True fractional mask currently supports 1D rectilinear grids")
            return self._prepared.mask_rectilinear_3d_sparse(
                grid.lon,
                grid.lat,
                fractional=True,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )

        if grid.kind == "rectilinear":
            if drop:
                if is_f64:
                    keep_indices, arr = self._prepared.mask_rectilinear_3d_frac_f64_active(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                else:
                    keep_indices, arr = self._prepared.mask_rectilinear_3d_frac_active(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
            else:
                keep_indices = list(range(len(self)))
                if is_f64:
                    arr = self._prepared.mask_rectilinear_3d_frac_f64(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
                else:
                    arr = self._prepared.mask_rectilinear_3d_frac(
                        grid.lon,
                        grid.lat,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                    )
        else:
            if drop:
                if is_f64:
                    keep_indices, arr = self._prepared.mask_curvilinear_3d_frac_f64_active(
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
                    keep_indices, arr = self._prepared.mask_curvilinear_3d_frac_active(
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
                    arr = self._prepared.mask_curvilinear_3d_frac(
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
        *,
        drop: bool = True,
        wrap_lon: bool | None = None,
        use_cf: bool | None = None,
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
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
    ) -> ReductionPlan:
        opts = get_options()
        wrap = self._resolve_wrap_lon(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)
        validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)

        w_norm, cos_lat, eff_frac, eff_area_mode = _normalize_weights_for_grid(
            weights, grid, fractional, area_mode
        )
        w_np: NDArray[Any] | None = None
        if w_norm is not None:
            w_raw = getattr(w_norm, "data", w_norm)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_np = np.asarray(w_raw)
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
                grid.lon,
                grid.lat,
                weights=w_np,
                fractional=eff_frac,
                cos_lat=cos_lat,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        elif grid.kind == "curvilinear":
            if eff_frac:
                rs_plan = self._prepared.compile_curvilinear_frac_plan(
                    grid.lon,
                    grid.lat,
                    weights=w_np,
                    cos_lat=cos_lat,
                    use_cell_area=True,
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
        )

    def compile_reducer(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        *,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
    ) -> ReductionPlan:
        """Compile a reusable :class:`ReductionPlan` for repeated regional reductions on a grid."""
        grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
        return self._compile_reducer_from_grid(
            grid,
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
        )

    def _reduce_dataset(
        self,
        ds: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        kind: str,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool = True,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        ddof: int = 0,
        q: float | None = None,
        index_coords: bool = False,
    ) -> Any:
        xr = _try_import_xarray()
        if not ds.data_vars:
            return xr.Dataset({}, attrs=dict(ds.attrs))

        opts = get_options()
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)

        out_vars: dict[Any, Any] = {}
        # Group variables sharing identical spatial (kind, dims, lon_var_id, lat_var_id)
        # so ONE ReductionPlan is compiled and reused across all variables in the group.
        groups: dict[tuple[Any, ...], dict[str, Any]] = {}

        explicit_grid: GridCoords | None = None
        if lon is not None or lat is not None:
            explicit_grid = extract_grid_coords(
                lon, lat, use_cf=use_cf, unstructured=unstructured
            )
            validate_bounds_and_crs(
                explicit_grid.lon, explicit_grid.lat, self.bounds_global, wrap_lon, self._crs
            )

        for vname, da in ds.data_vars.items():
            if explicit_grid is not None:
                if not all(d in da.dims for d in explicit_grid.dims):
                    out_vars[vname] = da
                    continue
                gkey: tuple[Any, ...] = ("explicit",)
                if gkey not in groups:
                    groups[gkey] = {"grid": explicit_grid, "vars": []}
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
                        groups[gkey] = {"grid": hp_grid, "vars": []}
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
                    grid = extract_grid_coords(
                        lon_obj, lat_obj, use_cf=use_cf, unstructured=unstructured
                    )
                    validate_bounds_and_crs(
                        grid.lon, grid.lat, self.bounds_global, wrap_lon, self._crs
                    )
                    groups[gkey] = {
                        "grid": grid,
                        "refs": (lon_var, lat_var),
                        "vars": [],
                    }
                groups[gkey]["vars"].append((vname, da))

            out_vars[vname] = None  # placeholder to preserve variable order

        if not groups:
            raise ValueError(
                "No variables in Dataset contain matching spatial coordinates and dimensions"
            )

        reg_coords = {
            "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
            "abbrevs": ("region", np.asarray(self._abbrevs)),
            "names": ("region", np.asarray(self._names)),
        }

        for grp in groups.values():
            grid = grp["grid"]
            ordered_items = [
                (vname, da, *_order_xarray_for_grid(da, grid)) for vname, da in grp["vars"]
            ]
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
                        weights=weights,
                        fractional=fractional,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        overlap=overlap,
                    )._rs_plan
                    if (
                        grid.kind in ("rectilinear", "curvilinear")
                        and eff_frac
                        and not w_is_dask
                    )
                    else None
                )
                for vname, _, da_ord, _ in ordered_items:
                    out_vars[vname] = dask_reduce(
                        self._prepared,
                        da_ord,
                        grid,
                        kind=kind,
                        weights=w_norm,
                        cos_lat=cos_lat,
                        fractional=eff_frac,
                        area_mode=eff_area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_ov_res,
                        parallel=parallel,
                        ddof=ddof,
                        q=q,
                        region_coords=reg_coords,
                        rs_plan=shared_rs_plan,
                        chunk_cache=shared_chunk_cache,
                    )
            else:
                plan = self._compile_reducer_from_grid(
                    grid,
                    weights=weights,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    overlap=overlap,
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
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        ddof: int = 0,
        q: float | None = None,
        index_coords: bool = False,
    ) -> Any:
        opts = get_options()
        wrap = self._resolve_wrap_lon(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)

        is_xr = is_xarray_object(data)
        if is_xr:
            if hasattr(data, "data_vars"):
                return self._reduce_dataset(
                    data,
                    lon=lon,
                    lat=lat,
                    kind=kind,
                    weights=weights,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    overlap=overlap,
                    use_cf=use_cf,
                    unstructured=unstructured,
                    drop=drop,
                    ddof=ddof,
                    q=q,
                    index_coords=index_coords,
                )

            grid = extract_grid_coords(
                data if (lon is None and lat is None) else lon,
                lat,
                use_cf=use_cf,
                unstructured=unstructured,
            )
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            da_ordered, lead_dims = _order_xarray_for_grid(data, grid)

            if is_dask_collection(da_ordered):
                if drop:
                    raise ValueError(
                        "drop=True is not supported for lazy Dask reductions because active non-NaN "
                        "regions depend on deferred data values; pass drop=False or call .compute() first."
                    )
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
                    fractional=eff_frac,
                    area_mode=eff_area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    ddof=ddof,
                    q=q,
                    region_coords={
                        "region": ("region", np.asarray(self._numbers, dtype=np.int64)),
                        "abbrevs": ("region", np.asarray(self._abbrevs)),
                        "names": ("region", np.asarray(self._names)),
                    },
                )
                return set_region_indexes(da_res) if index_coords else da_res

            arr_np = np.asarray(da_ordered.data)
        else:
            if lon is None or lat is None:
                raise TypeError("lon and lat are required when reducing a NumPy array")
            grid = extract_grid_coords(lon, lat, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            arr_np = np.asarray(data)
            da_ordered = None
            lead_dims = ()

        if arr_np.dtype not in (np.float32, np.float64):
            arr_np = arr_np.astype(np.float64, copy=False)

        if grid.kind == "nd" and grid.spatial_shape is not None:
            n_lead = arr_np.ndim - len(grid.spatial_shape)
            arr_np = np.reshape(arr_np, (*arr_np.shape[:n_lead], grid.lon.size))

        w_norm, cos_lat, eff_frac, eff_area_mode = _normalize_weights_for_grid(
            weights, grid, fractional, area_mode
        )
        w_arr: NDArray[Any] | None = None
        if w_norm is not None:
            w_raw = getattr(w_norm, "data", w_norm)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_arr = np.asarray(w_raw)
            if grid.kind == "nd" and w_arr.ndim > 1:
                w_arr = np.ascontiguousarray(w_arr.ravel())

        if cos_lat or (grid.kind == "curvilinear" and eff_frac):
            plan = self._compile_reducer_from_grid(
                grid,
                weights=weights,
                fractional=eff_frac,
                area_mode=eff_area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                overlap=overlap,
            )
            if grid.kind == "nd" and grid.spatial_shape is not None:
                n_lead = arr_np.ndim - 1
                out = plan._rs_plan.reduce(arr_np, kind=kind, ddof=ddof, q=q, parallel=parallel)
            else:
                out = plan._rs_plan.reduce(arr_np, kind=kind, ddof=ddof, q=q, parallel=parallel)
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
                parallel=parallel,
            )
        elif grid.kind == "rectilinear":
            out = self._prepared.reduce_rectilinear(
                arr_np,
                grid.lon,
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
        )

    def regional_mean(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Compute fused NaN-safe weighted regional mean without materializing ``.where()`` copies."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="mean",
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            index_coords=index_coords,
        )

    def regional_sum(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Compute fused NaN-safe weighted regional sum without materializing ``.where()`` copies."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="sum",
            weights=weights,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            index_coords=index_coords,
        )

    def regional_count(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Count valid (non-NaN) grid cells per region without materializing ``.where()`` copies."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="count",
            weights=None,
            fractional=False,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            index_coords=index_coords,
        )

    def regional_std(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        ddof: int = 0,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional standard deviation."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="std",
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
            index_coords=index_coords,
        )

    def regional_var(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        ddof: int = 0,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Compute fused NaN-safe weighted/unweighted regional variance."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="var",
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
            index_coords=index_coords,
        )

    def regional_min(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Compute fused NaN-safe regional minimum."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="min",
            weights=None,
            fractional=False,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            index_coords=index_coords,
        )

    def regional_max(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
    ) -> Any:
        """Compute fused NaN-safe regional maximum."""
        return self._reduce(
            data,
            lon=lon,
            lat=lat,
            kind="max",
            weights=None,
            fractional=False,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            overlap=overlap,
            use_cf=use_cf,
            unstructured=unstructured,
            drop=drop,
            index_coords=index_coords,
        )

    def regional_quantile(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        q: float = 0.5,
        weights: Any = None,
        fractional: bool = False,
        area_mode: str = "spherical",
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = None,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        unstructured: bool = False,
        drop: bool = False,
        index_coords: bool = False,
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
            index_coords=index_coords,
        )

    # ------------------------------------------------------------------
    # Lazy Plotting & Representations
    # ------------------------------------------------------------------

    def plot(self, **kwargs: Any) -> Any:
        """Plot regions on a Cartopy GeoAxes (lazy matplotlib/cartopy import)."""
        from .plot import plot_regions_cartopy

        return plot_regions_cartopy(self, **kwargs)

    def plot_regions(self, **kwargs: Any) -> Any:
        """Plot regions on a plain Matplotlib Axes (lazy matplotlib import)."""
        from .plot import plot_regions_axes

        return plot_regions_axes(self, **kwargs)

    def __repr__(self) -> str:
        max_rows = get_options()["display_max_rows"]
        header = f"<regionmaskx.Regions {self._name!r} ({len(self)} regions)>"
        lines = [header]
        if self._source:
            lines.append(f"Source:   {self._source}")
        lines.append("Regions:")
        show_n = min(len(self), max_rows)
        for i in range(show_n):
            lines.append(f"  {self._numbers[i]:>4}  {self._abbrevs[i]:<8}  {self._names[i]}")
        if len(self) > show_n:
            lines.append(f"  ... ({len(self) - show_n} more)")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        max_rows = get_options()["display_max_rows"]
        show_n = min(len(self), max_rows)
        rows = [
            f"<tr><td>{self._numbers[i]}</td><td><code>{self._abbrevs[i]}</code></td>"
            f"<td>{self._names[i]}</td></tr>"
            for i in range(show_n)
        ]
        if len(self) > show_n:
            rows.append(
                f"<tr><td colspan='3'><em>... {len(self) - show_n} more regions</em></td></tr>"
            )
        return (
            f"<div><strong>regionmaskx.Regions</strong> <code>{self._name}</code> "
            f"({len(self)} regions)"
            f"<table><thead><tr><th>number</th><th>abbrev</th><th>name</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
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
) -> Regions:
    """Create a :class:`Regions` object from a GeoPandas GeoDataFrame."""
    return Regions.from_geodataframe(
        geodataframe,
        numbers=numbers,
        names=names,
        abbrevs=abbrevs,
        name=name,
        source=source,
        overlap=overlap,
    )


def mask_geopandas(
    geodataframe: Any,
    lon_or_obj: Any,
    lat: Any = None,
    *,
    numbers: str | Sequence[int] | None = None,
    names: str | Sequence[str] | None = None,
    abbrevs: str | Sequence[str] | None = None,
    **mask_kwargs: Any,
) -> Any:
    """Create a 2D region mask directly from a GeoDataFrame."""
    return from_geopandas(
        geodataframe, numbers=numbers, names=names, abbrevs=abbrevs
    ).mask(lon_or_obj, lat, **mask_kwargs)


def mask_3D_geopandas(
    geodataframe: Any,
    lon_or_obj: Any,
    lat: Any = None,
    *,
    numbers: str | Sequence[int] | None = None,
    names: str | Sequence[str] | None = None,
    abbrevs: str | Sequence[str] | None = None,
    **mask_kwargs: Any,
) -> Any:
    """Create a 3D boolean region mask directly from a GeoDataFrame."""
    return from_geopandas(
        geodataframe, numbers=numbers, names=names, abbrevs=abbrevs
    ).mask_3D(lon_or_obj, lat, **mask_kwargs)


def flatten_3D_mask(mask_3D: Any, *, dtype: Any = "int16", fill_value: int = -1) -> Any:
    """Flatten a 3D ``(region, ...)`` boolean mask into a 2D integer/float mask."""
    is_xr = is_xarray_object(mask_3D)
    arr = np.asarray(mask_3D.values if is_xr else mask_3D, dtype=bool)
    if arr.ndim < 2:
        raise ValueError(f"Expected mask_3D with >= 2 dimensions, got shape {arr.shape}")

    if is_xr and "region" in mask_3D.coords:
        reg_nums = np.asarray(mask_3D.coords["region"].values)
    else:
        reg_nums = np.arange(arr.shape[0], dtype=np.int64)

    overlap_counts = np.sum(arr, axis=0)
    if np.any(overlap_counts > 1):
        raise ValueError("Cannot flatten overlapping 3D mask where cells belong to multiple regions")

    if dtype in ("float64", np.float64, float):
        out = np.full(arr.shape[1:], np.nan, dtype=np.float64)
        for i, num in enumerate(reg_nums):
            out[arr[i]] = float(num)
    else:
        np_dt = np.int32 if dtype in ("int32", np.int32) else np.int16
        out = np.full(arr.shape[1:], fill_value, dtype=np_dt)
        for i, num in enumerate(reg_nums):
            out[arr[i]] = int(num)

    if is_xr:
        xr = _try_import_xarray()
        spatial_dims = tuple(d for d in mask_3D.dims if d != "region")
        spatial_coords = {
            k: v
            for k, v in mask_3D.coords.items()
            if "region" not in v.dims
        }
        return xr.DataArray(out, dims=spatial_dims, coords=spatial_coords, name="mask")
    return out


def compare_regions(
    left: Regions,
    right: Regions,
    lon_or_obj: Any,
    lat: Any = None,
    *,
    wrap_lon: bool | None = None,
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

    if left_abbrevs_uniq and right_abbrevs_uniq and (
        bool(set(left._abbrevs) & set(right._abbrevs))
        or not bool(set(left._numbers) & set(right._numbers))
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
        else np.ascontiguousarray(np.asarray(getattr(cell_ids, "data", cell_ids)), dtype=np.uint64)
    )
    return _rs.healpix_centers(int(nside), nest=bool(nest), cell_ids=ids_np)
