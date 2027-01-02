"""Fast coordinate extraction, CF detection, CRS/bounds diagnostics, and Dask chunk support."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from ._optional import import_optional_dependency, try_import_optional

_LON_CANDIDATES = (
    "lon",
    "longitude",
    "nav_lon",
    "clon",
    "lonCell",
    "face_lon",
    "node_lon",
    "edge_lon",
    "Longitude",
    "LON",
    "x",
)
_LAT_CANDIDATES = (
    "lat",
    "latitude",
    "nav_lat",
    "clat",
    "latCell",
    "face_lat",
    "node_lat",
    "edge_lat",
    "Latitude",
    "LAT",
    "y",
)


def is_xarray_object(obj: Any) -> bool:
    """Return True if *obj* is an xarray DataArray or Dataset without importing xarray."""
    return type(obj).__module__.startswith("xarray")


def _unwrap_array_data(obj: Any) -> Any:
    """Extract `.data` from xarray objects without stripping ``np.ma.MaskedArray`` masks."""
    return obj.data if is_xarray_object(obj) else obj


def _coerce_weights_np(w_raw: Any) -> NDArray[Any]:
    """Convert raw weights (including MaskedArray) to ndarray with masked weights as 0.0."""
    if isinstance(w_raw, np.ma.MaskedArray):
        if np.ma.is_masked(w_raw) and np.any(np.ma.getmaskarray(w_raw)):
            return np.ascontiguousarray(
                np.ma.filled(w_raw.astype(np.float64, copy=False), 0.0), dtype=np.float64
            )
        return np.asarray(np.ma.getdata(w_raw))
    return np.asarray(w_raw)


def is_dask_collection(obj: Any) -> bool:
    """Return True if *obj* (or its underlying data) is Dask-backed without importing dask."""
    if is_xarray_object(obj) and hasattr(obj, "data_vars"):
        variables = getattr(obj, "variables", None)
        if variables is not None:
            return any(
                hasattr(getattr(v, "data", None), "chunks") and hasattr(getattr(v, "data", None), "dask")
                for v in variables.values()
            )
        return any(is_dask_collection(v) for v in obj.data_vars.values())
    data = _unwrap_array_data(obj)
    return hasattr(data, "chunks") and hasattr(data, "dask")


@dataclass(slots=True)
class GridCoords:
    """Normalized coordinate container extracted from NumPy or xarray inputs."""

    kind: str  # "rectilinear" | "curvilinear" | "unstructured" | "nd" | "healpix"
    lon: NDArray[np.float64]
    lat: NDArray[np.float64]
    dims: tuple[str, ...]
    coords: dict[str, Any]
    is_xarray: bool
    is_dask: bool
    lon_source: Any = None
    lat_source: Any = None
    spatial_shape: tuple[int, ...] | None = None
    healpix_nside: int | None = None
    healpix_nest: bool = True
    healpix_cell_ids: NDArray[np.uint64] | None = None
    lon_eval: NDArray[np.float64] | None = None


def _as_f64_contiguous(arr: Any, name: str, *, allow_nonfinite: bool = False) -> NDArray[np.float64]:
    if isinstance(arr, (str, bytes, bytearray, dict, set, frozenset, bool, np.bool_)):
        raise TypeError(f"{name} coordinate array must be numeric array-like, got {type(arr).__name__}")
    if isinstance(arr, np.ma.MaskedArray):
        if np.ma.is_masked(arr) and np.any(np.ma.getmaskarray(arr)):
            if not allow_nonfinite:
                raise ValueError(f"{name} coordinate array contains masked values")
            arr = arr.filled(np.nan)
        else:
            arr = np.ma.getdata(arr)
    raw = np.asarray(arr)
    if raw.dtype.kind in ("b", "S", "U", "c", "M", "m", "V"):
        raise TypeError(f"{name} coordinate array must have a real numeric dtype, got {raw.dtype}")
    if raw.dtype.kind == "O":
        try:
            for item in raw.flat:
                if isinstance(item, (str, bytes, bytearray, dict, set, frozenset, bool, np.bool_)):
                    raise TypeError(
                        f"{name} coordinate array must be numeric, got element of type {type(item).__name__}"
                    )
            out = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{name} coordinate array must contain numeric values, got dtype {raw.dtype}"
            ) from exc
    else:
        out = np.asarray(raw, dtype=np.float64)
    if not out.flags["C_CONTIGUOUS"]:
        out = np.ascontiguousarray(out, dtype=np.float64)
    if out.size == 0:
        raise ValueError(f"{name} coordinate array must not be empty")
    if not allow_nonfinite and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} coordinate array contains NaN or Inf values")
    return out


def _maybe_convert_radians(
    vals: NDArray[np.float64], coord_obj: Any, name: str, *, auto_radians: bool = True
) -> NDArray[np.float64]:
    attrs = getattr(coord_obj, "attrs", None)
    if not attrs:
        return vals
    units = str(attrs.get("units", "")).lower()
    if "radian" in units:
        if auto_radians:
            warnings.warn(
                f"Coordinate '{name}' has units={attrs.get('units')!r}; "
                "automatically converting from radians to degrees.",
                UserWarning,
                stacklevel=3,
            )
            return np.ascontiguousarray(np.rad2deg(vals), dtype=np.float64)
        warnings.warn(
            f"Coordinate '{name}' has units={attrs.get('units')!r}; "
            "regionmaskx expects degrees. Convert radians to degrees first.",
            UserWarning,
            stacklevel=3,
        )
    return vals


_CF_LON_UNITS = frozenset(
    {
        "degrees_east",
        "degree_east",
        "degree_e",
        "degrees_e",
        "degreee",
        "degreese",
    }
)
_CF_LAT_UNITS = frozenset(
    {
        "degrees_north",
        "degree_north",
        "degree_n",
        "degrees_n",
        "degreen",
        "degreesn",
    }
)


def _dedupe_names(names: list[Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in names:
        key = str(item)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _has_coord_key(obj: Any, name: str) -> bool:
    """Return True if *obj* can be indexed directly with *name*."""
    if is_xarray_object(obj):
        if hasattr(obj, "data_vars"):
            return name in obj
        return name in obj.coords
    if isinstance(obj, Mapping):
        return name in obj
    return False


def _lookup_coord_key(obj: Any, name: str) -> Any:
    """Index ``obj[name]`` with an actionable ``KeyError`` if missing."""
    try:
        return obj[name]
    except KeyError as exc:
        if is_xarray_object(obj):
            if hasattr(obj, "data_vars"):
                avail = list(obj.coords) + list(obj.data_vars)
            else:
                avail = list(obj.coords)
            raise KeyError(
                f"Coordinate {name!r} not found in {type(obj).__name__}; available: {avail}"
            ) from exc
        if isinstance(obj, Mapping):
            raise KeyError(
                f"Coordinate {name!r} not found in {type(obj).__name__}; available keys: {list(obj.keys())}"
            ) from exc
        raise


def _collect_cf_candidates_via_accessor(obj: Any, axis: str, std_name: str) -> list[str] | None:
    """Collect CF candidate variable names using ``cf_xarray``, or ``None`` if unavailable."""
    if try_import_optional("cf_xarray") is None:
        return None
    cf_acc = getattr(obj, "cf", None)
    if cf_acc is None:
        return None
    geo_cands = _dedupe_names(
        list(cf_acc.coordinates.get(std_name, ())) + list(cf_acc.standard_names.get(std_name, ()))
    )
    if geo_cands:
        return geo_cands
    proj_std_name = "projection_x_coordinate" if axis == "X" else "projection_y_coordinate"
    return _dedupe_names(list(cf_acc.standard_names.get(proj_std_name, ())) + list(cf_acc.axes.get(axis, ())))


def _collect_cf_candidates_builtin(obj: Any, axis: str, std_name: str) -> list[str]:
    """Strictly collect CF candidate variable names without name heuristics."""
    valid_units = _CF_LON_UNITS if axis == "X" else _CF_LAT_UNITS
    axis_type = "Lon" if axis == "X" else "Lat"
    proj_std_name = "projection_x_coordinate" if axis == "X" else "projection_y_coordinate"
    coords = getattr(obj, "coords", {})
    data_vars = getattr(obj, "data_vars", None)

    geo_cands: list[Any] = []
    for cname, cval in coords.items():
        attrs = getattr(cval, "attrs", {}) or {}
        units = str(attrs.get("units", "")).strip().lower()
        if (
            attrs.get("standard_name") == std_name
            or units in valid_units
            or attrs.get("_CoordinateAxisType") == axis_type
        ):
            geo_cands.append(cname)
    if data_vars is not None:
        for vname, vval in data_vars.items():
            attrs = getattr(vval, "attrs", {}) or {}
            if attrs.get("standard_name") == std_name:
                geo_cands.append(vname)

    deduped_geo = _dedupe_names(geo_cands)
    if deduped_geo:
        return deduped_geo

    proj_cands: list[Any] = []
    for cname, cval in coords.items():
        attrs = getattr(cval, "attrs", {}) or {}
        if attrs.get("standard_name") == proj_std_name or attrs.get("axis") == axis:
            proj_cands.append(cname)
    if data_vars is not None:
        for vname, vval in data_vars.items():
            attrs = getattr(vval, "attrs", {}) or {}
            if attrs.get("standard_name") == proj_std_name or attrs.get("axis") == axis:
                proj_cands.append(vname)
    return _dedupe_names(proj_cands)


def _collect_cf_candidates(obj: Any, axis: str, std_name: str) -> list[str]:
    """Collect all CF candidate names for *std_name*/*axis* on an xarray object."""
    via_acc = _collect_cf_candidates_via_accessor(obj, axis, std_name)
    if via_acc is not None:
        return via_acc
    return _collect_cf_candidates_builtin(obj, axis, std_name)


def _find_name_coord(obj: Any, std_name: str, fallbacks: tuple[str, ...]) -> Any:
    """Resolve a coordinate by common name heuristics when CF metadata is absent."""
    coords = obj.coords
    for name in fallbacks:
        if name in coords:
            return coords[name]
    lower_map = {str(k).lower(): k for k in coords}
    for name in fallbacks:
        key = lower_map.get(name.lower())
        if key is not None:
            return coords[key]

    data_vars = getattr(obj, "data_vars", None)
    if data_vars is not None:
        strict_fallbacks = tuple(n for n in fallbacks if n not in ("x", "y"))
        for name in strict_fallbacks:
            if name in data_vars:
                return data_vars[name]

    raise KeyError(
        f"Could not detect {std_name} coordinate in xarray object; available coords: {list(coords)}"
    )


def _assert_unambiguous_cf_coord(
    obj: Any,
    cands: list[str],
    std_name: str,
    literal_name: str,
    *,
    check_literal_conflict: bool,
) -> str | None:
    if len(cands) > 1:
        raise ValueError(
            f"Ambiguous CF {std_name} coordinates found: {cands}. "
            "Pass explicit lon/lat coordinates or set `use_cf=False`."
        )
    if len(cands) == 1:
        chosen = cands[0]
        if check_literal_conflict and chosen != literal_name and _has_coord_key(obj, literal_name):
            raise ValueError(
                f"Ambiguous {std_name} coordinate: CF metadata identified {chosen!r}, "
                f"which conflicts with literal {literal_name!r}. "
                f"Pass `use_cf=True` to use the CF coordinate or `use_cf=False` to use {literal_name!r}."
            )
        return chosen
    return None


def _find_cf_coord(
    obj: Any,
    axis: str,
    std_name: str,
    unit_hint: str,
    fallbacks: tuple[str, ...],
    *,
    use_cf: bool | None = None,
) -> Any:
    del unit_hint  # Retained for backwards-compatible internal signature.
    literal_name = "lon" if axis == "X" else "lat"
    if use_cf is False:
        return _lookup_coord_key(obj, literal_name)
    cands = _collect_cf_candidates(obj, axis, std_name)
    chosen = _assert_unambiguous_cf_coord(
        obj,
        cands,
        std_name,
        literal_name,
        check_literal_conflict=(use_cf is None),
    )
    if chosen is not None:
        return obj[chosen]
    if use_cf is True:
        raise KeyError(
            f"Could not find CF {std_name} coordinate in {type(obj).__name__}. "
            "Set `use_cf=False` or pass lon and lat explicitly."
        )
    return _find_name_coord(obj, std_name, fallbacks)


def detect_coord_pair(obj: Any, *, use_cf: bool | None = None) -> tuple[Any, Any]:
    """Locate ``(lon, lat)`` coordinate objects on an xarray object or ``Mapping``."""
    if use_cf is not None and not isinstance(use_cf, bool):
        raise ValueError(f"`use_cf` must be True, False, or None; got {use_cf!r}")

    is_xr = is_xarray_object(obj)
    if not is_xr and not isinstance(obj, Mapping):
        raise TypeError(f"Expected an xarray DataArray/Dataset or Mapping, got {type(obj).__name__}")

    if use_cf is False:
        return _lookup_coord_key(obj, "lon"), _lookup_coord_key(obj, "lat")

    if not is_xr:
        if use_cf is True:
            raise TypeError(
                f"Cannot use `use_cf=True` with {type(obj).__name__}; CF metadata lookup requires an "
                "xarray DataArray or Dataset. Pass `use_cf=False` or `use_cf=None` for Mapping inputs."
            )
        return _lookup_coord_key(obj, "lon"), _lookup_coord_key(obj, "lat")

    lon_cands = _collect_cf_candidates(obj, "X", "longitude")
    lat_cands = _collect_cf_candidates(obj, "Y", "latitude")

    lon_cf = _assert_unambiguous_cf_coord(
        obj,
        lon_cands,
        "longitude",
        "lon",
        check_literal_conflict=(use_cf is None),
    )
    lat_cf = _assert_unambiguous_cf_coord(
        obj,
        lat_cands,
        "latitude",
        "lat",
        check_literal_conflict=(use_cf is None),
    )

    if use_cf is True:
        if lon_cf is None or lat_cf is None:
            raise KeyError(
                f"Could not find CF longitude/latitude coordinates in {type(obj).__name__} "
                f"(found longitude={lon_cands}, latitude={lat_cands}). "
                "Set `use_cf=False` or pass lon and lat explicitly."
            )
        return obj[lon_cf], obj[lat_cf]

    lon_obj = obj[lon_cf] if lon_cf is not None else _find_name_coord(obj, "longitude", _LON_CANDIDATES)
    lat_obj = obj[lat_cf] if lat_cf is not None else _find_name_coord(obj, "latitude", _LAT_CANDIDATES)
    return lon_obj, lat_obj


def normalize_1d_bounds(
    bounds: Any,
    n_cells: int,
    name: str,
    *,
    auto_radians: bool = True,
) -> NDArray[np.float64]:
    """Validate and normalize 1D cell bounds of shape ``(n+1,)`` or ``(n, 2)`` into float64."""
    raw = _as_f64_contiguous(_unwrap_array_data(bounds), name, allow_nonfinite=False)
    vals = _maybe_convert_radians(
        raw, bounds, getattr(bounds, "name", name) or name, auto_radians=auto_radians
    )
    if n_cells == 0:
        valid = vals.size in (0, 1) or vals.shape == (0, 2)
    else:
        valid = (vals.ndim == 1 and vals.shape[0] in (n_cells + 1, n_cells * 2)) or (
            vals.ndim == 2 and vals.shape == (n_cells, 2)
        )
    if not valid:
        raise ValueError(
            f"{name} shape {vals.shape} incompatible with {n_cells} cells; "
            f"expected ({n_cells + 1},) or ({n_cells}, 2)"
        )
    return vals


def _lookup_cf_1d_bounds_var(obj: Any, coord_obj: Any, expected_len: int) -> Any | None:
    if coord_obj is None or not is_xarray_object(coord_obj):
        return None
    bname = getattr(coord_obj, "attrs", {}).get("bounds")
    if not isinstance(bname, str) or not bname:
        return None
    containers = (
        getattr(obj, "coords", None),
        getattr(obj, "data_vars", None),
        getattr(coord_obj, "coords", None),
    )
    for container in containers:
        if container is None or bname not in container:
            continue
        cand = container[bname]
        ndim = getattr(cand, "ndim", None)
        shape: tuple[int, ...] = tuple(getattr(cand, "shape", ()))
        if (ndim == 1 and len(shape) == 1 and shape[0] in (expected_len + 1, expected_len * 2)) or (
            ndim == 2 and shape == (expected_len, 2)
        ):
            return cand
    return None


def detect_cf_1d_bounds(
    obj: Any,
    lon_obj: Any,
    lat_obj: Any,
) -> tuple[Any | None, Any | None]:
    """Auto-detect CF ``attrs['bounds']`` 1D boundary variables on an xarray Dataset/DataArray."""
    if not is_xarray_object(obj) and not is_xarray_object(lon_obj):
        return None, None
    n_lon = int(getattr(lon_obj, "size", 0)) if getattr(lon_obj, "ndim", None) == 1 else 0
    n_lat = int(getattr(lat_obj, "size", 0)) if getattr(lat_obj, "ndim", None) == 1 else 0
    lb = _lookup_cf_1d_bounds_var(obj, lon_obj, n_lon) if n_lon > 0 else None
    pb = _lookup_cf_1d_bounds_var(obj, lat_obj, n_lat) if n_lat > 0 else None
    return lb, pb


def _parse_healpix_order(raw_order: Any, raw_nest: Any = None) -> bool:
    if raw_nest is not None:
        if isinstance(raw_nest, (bool, np.bool_)):
            return bool(raw_nest)
        s_nest = str(raw_nest).strip().lower()
        if s_nest in ("nest", "nested", "true", "1"):
            return True
        if s_nest in ("ring", "false", "0"):
            return False
        raise ValueError(f"Unsupported HEALPix nest flag {raw_nest!r}")
    if raw_order is None:
        raise ValueError(
            "HEALPix ordering metadata is missing "
            "(expected 'indexing_scheme', 'healpix_order', 'GRIB_orderingConvention', "
            "'order'/'ordering', or 'nest'/'nested'); set ordering metadata explicitly "
            "or pass nest=True/False to HEALPix APIs."
        )
    s = str(raw_order).strip().lower()
    if s in ("nest", "nested", "true", "1"):
        return True
    if s in ("ring", "false", "0"):
        return False
    raise ValueError(f"Unsupported HEALPix indexing scheme/order {raw_order!r}")


def _resolve_grid_mapping_names(obj: Any) -> list[str]:
    """Collect candidate CF grid-mapping coordinate names starting with ``attrs['grid_mapping']``."""
    names: list[str] = []
    obj_attrs = getattr(obj, "attrs", None) or {}
    gm_raw = obj_attrs.get("grid_mapping")
    if isinstance(gm_raw, str) and gm_raw.strip():
        gm_name = gm_raw.strip()
        names.append(gm_name)
        first_token = gm_name.split()[0].rstrip(":")
        if first_token and first_token != gm_name:
            names.append(first_token)
    data_vars = getattr(obj, "data_vars", None)
    if data_vars is not None:
        for vval in data_vars.values():
            vgm = (getattr(vval, "attrs", None) or {}).get("grid_mapping")
            if isinstance(vgm, str) and vgm.strip():
                vgm_name = vgm.strip()
                names.append(vgm_name)
                first_token = vgm_name.split()[0].rstrip(":")
                if first_token and first_token != vgm_name:
                    names.append(first_token)
    names.extend(("crs", "healpix", "grid_mapping", "spatial_ref"))
    return _dedupe_names(names)


def detect_healpix_grid(obj: Any) -> GridCoords | None:
    """Detect pure-index HEALPix metadata (CF ``grid_mapping``, ``GRIB_*``, or ``xdggs`` ``cell_ids``) on an xarray object."""
    coords = getattr(obj, "coords", {})
    data_vars = getattr(obj, "data_vars", None)
    attrs_sources: list[dict[str, Any]] = []
    resolved_crs_name: str | None = None

    for cname in _resolve_grid_mapping_names(obj):
        if cname in coords:
            if resolved_crs_name is None:
                resolved_crs_name = cname
            cattrs = getattr(coords[cname], "attrs", None)
            if cattrs:
                attrs_sources.append(dict(cattrs))
        elif data_vars is not None and cname in data_vars:
            vattrs = getattr(data_vars[cname], "attrs", None)
            if vattrs:
                attrs_sources.append(dict(vattrs))

    cell_coord: Any = None
    for cname in ("cell_ids", "cell_id", "ipix", "healpix_index"):
        if cname in coords:
            cell_coord = coords[cname]
            cattrs = getattr(cell_coord, "attrs", None)
            if cattrs:
                attrs_sources.append(dict(cattrs))
            break

    obj_attrs = getattr(obj, "attrs", None)
    if obj_attrs:
        attrs_sources.append(dict(obj_attrs))

    if data_vars is not None:
        for vval in data_vars.values():
            vattrs = getattr(vval, "attrs", None)
            if vattrs:
                attrs_sources.append(dict(vattrs))

    nside: int | None = None
    nest: bool | None = None
    is_hp = False

    for src in attrs_sources:
        gm = str(src.get("grid_mapping_name", "")).strip().lower()
        grib_gt = str(src.get("GRIB_gridType", "")).strip().lower()
        if (
            gm == "healpix"
            or grib_gt == "healpix"
            or "healpix_nside" in src
            or "healpix_order" in src
            or "GRIB_Nside" in src
            or "GRIB_orderingConvention" in src
        ):
            is_hp = True
        if nside is None:
            raw_nside = None
            for nkey in ("healpix_nside", "nside", "GRIB_Nside"):
                if nkey in src and src[nkey] is not None:
                    raw_nside = src[nkey]
                    break
            if raw_nside is not None:
                nside = int(raw_nside)
                is_hp = True
            elif "refinement_level" in src or "healpix_level" in src or "level" in src:
                lvl = src.get("refinement_level", src.get("healpix_level", src.get("level")))
                if lvl is not None and (gm == "healpix" or cell_coord is not None):
                    nside = 1 << int(lvl)
                    is_hp = True
        if nest is None:
            raw_order = None
            for okey in ("healpix_order", "indexing_scheme", "GRIB_orderingConvention", "ordering", "order"):
                if okey in src and src[okey] is not None:
                    raw_order = src[okey]
                    break
            raw_nest = None
            for bkey in ("nest", "nested", "healpix_nest"):
                if bkey in src and src[bkey] is not None:
                    raw_nest = src[bkey]
                    break
            if raw_order is not None or raw_nest is not None:
                nest = _parse_healpix_order(raw_order, raw_nest)

    if cell_coord is not None:
        is_hp = True
        cell_dim = str(cell_coord.dims[0])
        cell_arr = np.asarray(getattr(cell_coord, "data", cell_coord))
        if cell_arr.ndim != 1:
            raise ValueError(f"HEALPix cell_ids coordinate must be 1D, got shape {cell_arr.shape}")
        if np.any(cell_arr < 0):
            raise ValueError("HEALPix cell_ids must be non-negative integers")
        cell_ids_arr = np.ascontiguousarray(cell_arr, dtype=np.uint64)
        if nside is None:
            n_full = int(cell_ids_arr.size)
            cand = round((n_full / 12.0) ** 0.5)
            if 12 * cand * cand == n_full and cand >= 1 and (cand & (cand - 1)) == 0:
                nside = cand
            else:
                raise ValueError(
                    "HEALPix cell_ids detected without 'nside' or 'healpix_nside' attribute "
                    "and length is not 12 * nside^2"
                )
        if nest is None:
            raise ValueError(
                "HEALPix grid detected without ordering metadata "
                "(expected 'indexing_scheme', 'healpix_order', 'GRIB_orderingConvention', "
                "'order'/'ordering', or 'nest'/'nested'); set ordering metadata explicitly "
                "or pass nest=True/False to HEALPix APIs."
            )
        cell_ids: NDArray[np.uint64] | None = (
            None
            if (
                cell_ids_arr.size == 12 * nside * nside
                and np.array_equal(cell_ids_arr, np.arange(cell_ids_arr.size, dtype=np.uint64))
            )
            else cell_ids_arr
        )
        out_coords: dict[str, Any] = {cell_dim: cell_coord}
        if resolved_crs_name is not None and resolved_crs_name in coords:
            out_coords[resolved_crs_name] = coords[resolved_crs_name]
        elif "crs" in coords:
            out_coords["crs"] = coords["crs"]
        return GridCoords(
            kind="healpix",
            lon=np.empty(0, dtype=np.float64),
            lat=np.empty(0, dtype=np.float64),
            dims=(cell_dim,),
            coords=out_coords,
            is_xarray=True,
            is_dask=is_dask_collection(obj),
            lon_source=cell_coord,
            lat_source=None,
            spatial_shape=(int(cell_arr.size),),
            healpix_nside=nside,
            healpix_nest=nest,
            healpix_cell_ids=cell_ids,
        )

    if not is_hp or nside is None:
        return None

    if nest is None:
        raise ValueError(
            "HEALPix grid detected without ordering metadata "
            "(expected 'indexing_scheme', 'healpix_order', 'GRIB_orderingConvention', "
            "'order'/'ordering', or 'nest'/'nested'); set ordering metadata explicitly "
            "or pass nest=True/False to HEALPix APIs."
        )

    # Pure full-sky HEALPix without explicit cell_ids coordinate: find cell dimension
    n_expected = 12 * nside * nside
    sizes = getattr(obj, "sizes", {})
    full_cell_dim: str | None = None
    for cand_dim in ("cell", "cells", "ncells", "cell_ids", "ipix", "values"):
        if sizes.get(cand_dim) == n_expected:
            full_cell_dim = cand_dim
            break
    if full_cell_dim is None:
        for d, sz in sizes.items():
            if sz == n_expected:
                full_cell_dim = str(d)
                break
    if full_cell_dim is None:
        raise ValueError(
            f"HEALPix nside={nside} requires a dimension of length {n_expected}, got sizes {dict(sizes)}"
        )

    out_coords = {}
    if full_cell_dim in coords:
        out_coords[full_cell_dim] = coords[full_cell_dim]
    if resolved_crs_name is not None and resolved_crs_name in coords:
        out_coords[resolved_crs_name] = coords[resolved_crs_name]
    elif "crs" in coords:
        out_coords["crs"] = coords["crs"]
    return GridCoords(
        kind="healpix",
        lon=np.empty(0, dtype=np.float64),
        lat=np.empty(0, dtype=np.float64),
        dims=(full_cell_dim,),
        coords=out_coords,
        is_xarray=True,
        is_dask=is_dask_collection(obj),
        spatial_shape=(n_expected,),
        healpix_nside=nside,
        healpix_nest=nest,
        healpix_cell_ids=None,
    )


def extract_grid_coords(
    lon_or_obj: Any,
    lat: Any = None,
    *,
    use_cf: bool | None = None,
    unstructured: bool = False,
    auto_radians: bool = True,
) -> GridCoords:
    """Extract contiguous ``float64`` coordinate arrays and metadata from NumPy or xarray."""
    from_xr = is_xarray_object(lon_or_obj) or (lat is not None and is_xarray_object(lat))

    if lat is None:
        if is_xarray_object(lon_or_obj):
            try:
                lon_obj, lat_obj = detect_coord_pair(lon_or_obj, use_cf=use_cf)
            except KeyError:
                hp_grid = detect_healpix_grid(lon_or_obj)
                if hp_grid is not None:
                    return hp_grid
                raise
        elif isinstance(lon_or_obj, Mapping):
            lon_obj, lat_obj = detect_coord_pair(lon_or_obj, use_cf=use_cf)
        else:
            if isinstance(lon_or_obj, (str, bytes, bytearray, set, frozenset, bool, np.bool_)):
                raise TypeError(
                    "lon must be an xarray DataArray/Dataset, Mapping, or numeric coordinate array, "
                    f"got {type(lon_or_obj).__name__}"
                )
            raise TypeError(
                "When passing NumPy arrays, both 'lon' and 'lat' must be provided; "
                "pass an xarray DataArray/Dataset or Mapping for single-argument coordinate detection."
            )
    else:
        lon_obj = lon_or_obj
        lat_obj = lat

    from_xr = is_xarray_object(lon_or_obj) or is_xarray_object(lon_obj) or is_xarray_object(lat_obj)

    if (
        is_xarray_object(lon_obj)
        and is_xarray_object(lat_obj)
        and getattr(lon_obj, "ndim", None) == 2
        and getattr(lat_obj, "ndim", None) == 2
        and tuple(lon_obj.dims) != tuple(lat_obj.dims)
    ):
        if set(lon_obj.dims) == set(lat_obj.dims):
            lon_obj = lon_obj.transpose(*lat_obj.dims)
        else:
            raise ValueError(f"Curvilinear lon dims {lon_obj.dims} do not match lat dims {lat_obj.dims}")

    dask_backed = is_dask_collection(lon_obj) or is_dask_collection(lat_obj)

    lon_raw = _as_f64_contiguous(_unwrap_array_data(lon_obj), "lon", allow_nonfinite=True)
    lat_raw = _as_f64_contiguous(_unwrap_array_data(lat_obj), "lat", allow_nonfinite=True)

    lon_vals = _maybe_convert_radians(
        lon_raw, lon_obj, getattr(lon_obj, "name", "lon") or "lon", auto_radians=auto_radians
    )
    lat_vals = _maybe_convert_radians(
        lat_raw, lat_obj, getattr(lat_obj, "name", "lat") or "lat", auto_radians=auto_radians
    )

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
                spatial_shape=lon_vals.shape,
            )

        if np.any(np.isinf(lon_vals)):
            raise ValueError("lon coordinate array contains Inf values")
        if np.any(np.isinf(lat_vals)):
            raise ValueError("lat coordinate array contains Inf values")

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
            spatial_shape=(lat_vals.size, lon_vals.size),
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
            spatial_shape=lon_vals.shape,
        )

    if lon_vals.ndim >= 3 and lon_vals.shape == lat_vals.shape:
        spatial_shape = lon_vals.shape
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
            dims = tuple(f"dim_{i}" for i in range(lon_vals.ndim))
            coords = {}
        return GridCoords(
            kind="nd",
            lon=np.ascontiguousarray(lon_vals.ravel(), dtype=np.float64),
            lat=np.ascontiguousarray(lat_vals.ravel(), dtype=np.float64),
            dims=dims,
            coords=coords,
            is_xarray=from_xr,
            is_dask=dask_backed,
            lon_source=lon_obj,
            lat_source=lat_obj,
            spatial_shape=spatial_shape,
        )

    raise ValueError(
        f"Unsupported coordinate dimensions: lon.shape={lon_vals.shape}, lat.shape={lat_vals.shape} "
        "(expected matching shapes or 1D rectilinear axes)"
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
    if not wrap_lon or not region_bboxes or grid_lon.size == 0 or grid_lat.size == 0:
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        g_lon_min = float(np.nanmin(grid_lon))
        g_lon_max = float(np.nanmax(grid_lon))
        g_lat_min = float(np.nanmin(grid_lat))
        g_lat_max = float(np.nanmax(grid_lat))

    if np.isinf(g_lon_min) or np.isinf(g_lon_max):
        fin_lon = grid_lon[np.isfinite(grid_lon)]
        if fin_lon.size == 0:
            return
        g_lon_min = float(np.min(fin_lon))
        g_lon_max = float(np.max(fin_lon))
    if np.isinf(g_lat_min) or np.isinf(g_lat_max):
        fin_lat = grid_lat[np.isfinite(grid_lat)]
        if fin_lat.size == 0:
            return
        g_lat_min = float(np.min(fin_lat))
        g_lat_max = float(np.max(fin_lat))

    if not (
        np.isfinite(g_lon_min)
        and np.isfinite(g_lon_max)
        and np.isfinite(g_lat_min)
        and np.isfinite(g_lat_max)
    ):
        return

    if isinstance(region_bboxes, tuple):
        r_lon_min, r_lat_min, r_lon_max, r_lat_max = region_bboxes
    else:
        r_lon_min = min(b[0] for b in region_bboxes)
        r_lat_min = min(b[1] for b in region_bboxes)
        r_lon_max = max(b[2] for b in region_bboxes)
        r_lat_max = max(b[3] for b in region_bboxes)

    grid_is_geographic = (
        g_lon_min >= -360.001 and g_lon_max <= 360.001 and g_lat_min >= -90.001 and g_lat_max <= 90.001
    )
    regions_are_projected = (
        r_lon_min < -360.001 or r_lon_max > 360.001 or r_lat_min < -90.001 or r_lat_max > 90.001
    )

    if grid_is_geographic and regions_are_projected:
        raise ValueError(
            f"Cannot apply wrap_lon=True: region polygon bounds "
            f"(lon=[{r_lon_min:.2f}, {r_lon_max:.2f}], lat=[{r_lat_min:.2f}, {r_lat_max:.2f}], "
            f"crs={regions_crs!r}) appear to be in a projected coordinate system outside geographic "
            f"degrees [-180, 360] x [-90, 90], while the grid is in degrees "
            f"(lon=[{g_lon_min:.2f}, {g_lon_max:.2f}], lat=[{g_lat_min:.2f}, {g_lat_max:.2f}]). "
            f"Reproject regions with Regions.to_crs('EPSG:4326'), pass grid_crs=... to reproject "
            f"the grid, or pass wrap_lon=False if both share the same CRS."
        )

    if not grid_is_geographic and not regions_are_projected:
        raise ValueError(
            f"Cannot apply wrap_lon=True: grid coordinates "
            f"(lon=[{g_lon_min:.2f}, {g_lon_max:.2f}], lat=[{g_lat_min:.2f}, {g_lat_max:.2f}]) "
            f"exceed geographic degree bounds [-360, 360] x [-90, 90] while region polygons are in "
            f"geographic degrees (crs={regions_crs!r}). Pass grid_crs=... to reproject the grid, "
            f"reproject regions with Regions.to_crs(...), or pass wrap_lon=False."
        )


def _finite_1d_scatter_2d(
    lat_blk: np.ndarray,
    lon_blk: np.ndarray,
    fn: Any,
    *,
    sentinel: Any,
    out_dtype: Any,
) -> np.ndarray:
    lat_fin = np.isfinite(lat_blk)
    lon_fin = np.isfinite(lon_blk)
    if bool(np.all(lat_fin)) and bool(np.all(lon_fin)):
        return fn(lon_blk, lat_blk)
    out = np.full((lat_blk.size, lon_blk.size), sentinel, dtype=out_dtype)
    if not bool(np.any(lat_fin)) or not bool(np.any(lon_fin)):
        return out
    sub = fn(
        np.ascontiguousarray(lon_blk[lon_fin], dtype=np.float64),
        np.ascontiguousarray(lat_blk[lat_fin], dtype=np.float64),
    )
    out[np.ix_(lat_fin, lon_fin)] = sub
    return out


def _finite_1d_scatter_3d(
    lat_blk: np.ndarray,
    lon_blk: np.ndarray,
    n_reg: int,
    fn: Any,
    *,
    out_dtype: Any,
) -> np.ndarray:
    lat_fin = np.isfinite(lat_blk)
    lon_fin = np.isfinite(lon_blk)
    if bool(np.all(lat_fin)) and bool(np.all(lon_fin)):
        return fn(lon_blk, lat_blk)
    out = np.zeros((n_reg, lat_blk.size, lon_blk.size), dtype=out_dtype)
    if not bool(np.any(lat_fin)) or not bool(np.any(lon_fin)):
        return out
    sub = fn(
        np.ascontiguousarray(lon_blk[lon_fin], dtype=np.float64),
        np.ascontiguousarray(lat_blk[lat_fin], dtype=np.float64),
    )
    ri = np.flatnonzero(lat_fin)
    ci = np.flatnonzero(lon_fin)
    out[:, ri[:, None], ci[None, :]] = sub
    return out


def _infer_global_1d_bounds_pairs(vals: NDArray[np.float64], *, is_lat: bool) -> NDArray[np.float64] | None:
    """Infer global ``(n, 2)`` cell bounds over finite monotonic 1D centers matching Rust edge inference."""
    fin = np.isfinite(vals)
    coords = vals[fin]
    n = int(coords.size)
    if n == 0:
        return None
    if n >= 2:
        diffs = np.diff(coords)
        if not (bool(np.all(diffs > 0.0)) or bool(np.all(diffs < 0.0))):
            return None
        b0 = np.empty(n, dtype=np.float64)
        b1 = np.empty(n, dtype=np.float64)
        b0[0] = coords[0] - 0.5 * (coords[1] - coords[0])
        b0[1:] = 0.5 * (coords[:-1] + coords[1:])
        b1[:-1] = b0[1:]
        b1[-1] = coords[-1] + 0.5 * (coords[-1] - coords[-2])
        lo = np.minimum(b0, b1)
        hi = np.maximum(b0, b1)
    else:
        lo = np.array([coords[0] - 0.5], dtype=np.float64)
        hi = np.array([coords[0] + 0.5], dtype=np.float64)
    if is_lat and bool(np.all((coords >= -90.0) & (coords <= 90.0))):
        lo = np.clip(lo, -90.0, 90.0)
        hi = np.clip(hi, -90.0, 90.0)
    pairs = np.full((vals.size, 2), np.nan, dtype=np.float64)
    pairs[fin, 0] = lo
    pairs[fin, 1] = hi
    return pairs


def dask_mask_rectilinear(
    prepared: Any,
    lon_da: Any,
    lat_da: Any,
    *,
    lon_values: NDArray[np.float64] | None = None,
    mode: str,
    map_numbers: bool = True,
    fill_value: int = -1,
    dtype: str = "int16",
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    min_frac: float | None = None,
    str_labels: tuple[str, ...] | None = None,
    region_coords: dict[str, Any] | None = None,
    spatial_chunks: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    attrs: dict[str, Any] | None = None,
    name: str = "mask",
) -> Any:
    """Lazily compute a 2D or 3D mask across Dask spatial chunks via ``dask.array.blockwise``."""
    da = import_optional_dependency("dask.array", feature="lazy Dask masking")
    xr = import_optional_dependency("xarray", feature="lazy Dask masking")

    if spatial_chunks is not None:
        lat_c, lon_c = spatial_chunks
    else:
        lat_chunks = getattr(getattr(lat_da, "data", None), "chunks", None) or (lat_da.size,)
        lon_chunks = getattr(getattr(lon_da, "data", None), "chunks", None) or (lon_da.size,)
        lat_c = lat_chunks[0]
        lon_c = lon_chunks[0]

    lat_vals = np.ascontiguousarray(lat_da.values, dtype=np.float64)
    lon_vals = (
        np.ascontiguousarray(lon_da.values, dtype=np.float64)
        if lon_values is None
        else np.ascontiguousarray(lon_values, dtype=np.float64)
    )

    lat_dask = da.from_array(lat_vals, chunks=(lat_c,))
    lon_dask = da.from_array(lon_vals, chunks=(lon_c,))

    lat_dim = str(lat_da.dims[0])
    lon_dim = str(lon_da.dims[0])

    if mode == "2d":
        if dtype == "str":
            lut = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
            np_dtype: Any = lut.dtype

            def _chunk_2d_str(lat_blk: np.ndarray, lon_blk: np.ndarray) -> np.ndarray:
                def _run(lo: np.ndarray, la: np.ndarray) -> np.ndarray:
                    idx = prepared.mask_rectilinear_i32(
                        lo,
                        la,
                        map_numbers=False,
                        fill_value=-1,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        min_frac=min_frac,
                    )
                    return lut[idx]

                return _finite_1d_scatter_2d(lat_blk, lon_blk, _run, sentinel="", out_dtype=np_dtype)

            _chunk_fn = _chunk_2d_str
        else:
            np_dtype = {"int16": np.int16, "int32": np.int32, "float64": np.float64}[dtype]
            sentinel_val: Any = np.nan if np_dtype is np.float64 else fill_value

            def _chunk_2d(lat_blk: np.ndarray, lon_blk: np.ndarray) -> np.ndarray:
                def _run(lo: np.ndarray, la: np.ndarray) -> np.ndarray:
                    if dtype == "int16":
                        return prepared.mask_rectilinear_i16(
                            lo,
                            la,
                            map_numbers=map_numbers,
                            fill_value=fill_value,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap_lon,
                            use_overlap_resolution=use_overlap_resolution,
                            parallel=parallel,
                            min_frac=min_frac,
                        )
                    if dtype == "int32":
                        return prepared.mask_rectilinear_i32(
                            lo,
                            la,
                            map_numbers=map_numbers,
                            fill_value=fill_value,
                            area_mode=area_mode,
                            edge_rule=edge_rule,
                            wrap_lon=wrap_lon,
                            use_overlap_resolution=use_overlap_resolution,
                            parallel=parallel,
                            min_frac=min_frac,
                        )
                    return prepared.mask_rectilinear_f64(
                        lo,
                        la,
                        map_numbers=map_numbers,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        min_frac=min_frac,
                    )

                return _finite_1d_scatter_2d(
                    lat_blk, lon_blk, _run, sentinel=sentinel_val, out_dtype=np_dtype
                )

            _chunk_fn = _chunk_2d

        out_da = da.blockwise(
            _chunk_fn,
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
            name=name,
            attrs=dict(attrs or {}),
        )

    n_reg = 0 if prepared is None else len(prepared)
    if mode == "3d_bool":
        out_dtype: Any = np.bool_
    elif dtype in ("float64", np.float64, float):
        out_dtype = np.float64
    else:
        out_dtype = np.float32

    if n_reg == 0:
        out_da = da.zeros((0, lat_vals.size, lon_vals.size), chunks=((0,), lat_c, lon_c), dtype=out_dtype)
    elif mode == "3d_frac":
        lat_b_global = _infer_global_1d_bounds_pairs(lat_vals, is_lat=True)
        lon_b_global = _infer_global_1d_bounds_pairs(lon_vals, is_lat=False)
        idx_lat = da.from_array(np.arange(lat_vals.size, dtype=np.intp), chunks=(lat_c,))
        idx_lon = da.from_array(np.arange(lon_vals.size, dtype=np.intp), chunks=(lon_c,))

        def _chunk_3d_frac(r_idx: np.ndarray, c_idx: np.ndarray) -> np.ndarray:
            lat_blk = lat_vals[r_idx]
            lon_blk = lon_vals[c_idx]
            lat_fin = np.isfinite(lat_blk)
            lon_fin = np.isfinite(lon_blk)
            all_fin = bool(np.all(lat_fin)) and bool(np.all(lon_fin))
            if not all_fin and (not bool(np.any(lat_fin)) or not bool(np.any(lon_fin))):
                return np.zeros((n_reg, lat_blk.size, lon_blk.size), dtype=out_dtype)
            lo = np.ascontiguousarray(lon_blk if all_fin else lon_blk[lon_fin], dtype=np.float64)
            la = np.ascontiguousarray(lat_blk if all_fin else lat_blk[lat_fin], dtype=np.float64)
            lb = (
                None
                if lon_b_global is None
                else np.ascontiguousarray(
                    lon_b_global[c_idx if all_fin else c_idx[lon_fin]], dtype=np.float64
                )
            )
            pb = (
                None
                if lat_b_global is None
                else np.ascontiguousarray(
                    lat_b_global[r_idx if all_fin else r_idx[lat_fin]], dtype=np.float64
                )
            )
            fn = (
                prepared.mask_rectilinear_3d_frac_f64
                if out_dtype is np.float64
                else prepared.mask_rectilinear_3d_frac
            )
            sub = fn(
                lo,
                la,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
                lon_b=lb,
                lat_b=pb,
            )
            if all_fin:
                return sub
            out = np.zeros((n_reg, lat_blk.size, lon_blk.size), dtype=out_dtype)
            ri = np.flatnonzero(lat_fin)
            ci = np.flatnonzero(lon_fin)
            out[:, ri[:, None], ci[None, :]] = sub
            return out

        out_da = da.blockwise(
            _chunk_3d_frac,
            "kij",
            idx_lat,
            "i",
            idx_lon,
            "j",
            new_axes={"k": n_reg},
            dtype=out_dtype,
            meta=np.empty((0, 0, 0), dtype=out_dtype),
        )
    else:

        def _chunk_3d(lat_blk: np.ndarray, lon_blk: np.ndarray) -> np.ndarray:
            def _run(lo: np.ndarray, la: np.ndarray) -> np.ndarray:
                return prepared.mask_rectilinear_3d_bool(
                    lo,
                    la,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                    min_frac=min_frac,
                )

            return _finite_1d_scatter_3d(lat_blk, lon_blk, n_reg, _run, out_dtype=out_dtype)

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


def dask_mask_curvilinear(
    prepared: Any,
    grid: GridCoords,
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
    min_frac: float | None = None,
    str_labels: tuple[str, ...] | None = None,
    region_coords: dict[str, Any] | None = None,
    spatial_chunks: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    attrs: dict[str, Any] | None = None,
    name: str = "mask",
) -> Any:
    """Lazily compute a 2D or 3D mask across Dask curvilinear ``(y, x)`` chunks."""
    da = import_optional_dependency("dask.array", feature="lazy Dask curvilinear masking")
    xr = import_optional_dependency("xarray", feature="lazy Dask curvilinear masking")

    n_lat, n_lon = grid.lon.shape
    if spatial_chunks is not None:
        lat_c, lon_c = spatial_chunks
    else:
        lat_c = (n_lat,)
        lon_c = (n_lon,)

    idx_r = da.from_array(np.arange(n_lat, dtype=np.int64), chunks=(lat_c,))
    idx_c = da.from_array(np.arange(n_lon, dtype=np.int64), chunks=(lon_c,))
    lat_dim, lon_dim = grid.dims

    def _slice_coords(r_blk: np.ndarray, c_blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, slice, slice]:
        r0 = int(r_blk[0])
        r1 = r0 + int(r_blk.size)
        c0 = int(c_blk[0])
        c1 = c0 + int(c_blk.size)
        if min_frac is None and mode != "3d_frac":
            lo = np.ascontiguousarray(grid.lon[r0:r1, c0:c1], dtype=np.float64)
            la = np.ascontiguousarray(grid.lat[r0:r1, c0:c1], dtype=np.float64)
            return lo, la, slice(None), slice(None)
        r0_p = max(0, r0 - 1)
        r1_p = min(n_lat, r1 + 1)
        c0_p = max(0, c0 - 1)
        c1_p = min(n_lon, c1 + 1)
        lo = np.ascontiguousarray(grid.lon[r0_p:r1_p, c0_p:c1_p], dtype=np.float64)
        la = np.ascontiguousarray(grid.lat[r0_p:r1_p, c0_p:c1_p], dtype=np.float64)
        return lo, la, slice(r0 - r0_p, r1 - r0_p), slice(c0 - c0_p, c1 - c0_p)

    if mode == "2d":
        if dtype == "str":
            lut = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
            np_dtype: Any = lut.dtype

            def _curv_2d_str(r_blk: np.ndarray, c_blk: np.ndarray) -> np.ndarray:
                lo, la, rs, cs = _slice_coords(r_blk, c_blk)
                idx = prepared.mask_curvilinear_i32(
                    lo,
                    la,
                    map_numbers=False,
                    fill_value=-1,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                    min_frac=min_frac,
                )
                return lut[idx[rs, cs]]

            _chunk_fn = _curv_2d_str
        else:
            np_dtype = {"int16": np.int16, "int32": np.int32, "float64": np.float64}[dtype]

            def _curv_2d(r_blk: np.ndarray, c_blk: np.ndarray) -> np.ndarray:
                lo, la, rs, cs = _slice_coords(r_blk, c_blk)
                if dtype == "int16":
                    res = prepared.mask_curvilinear_i16(
                        lo,
                        la,
                        map_numbers=map_numbers,
                        fill_value=fill_value,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        min_frac=min_frac,
                    )
                elif dtype == "int32":
                    res = prepared.mask_curvilinear_i32(
                        lo,
                        la,
                        map_numbers=map_numbers,
                        fill_value=fill_value,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        min_frac=min_frac,
                    )
                else:
                    res = prepared.mask_curvilinear_f64(
                        lo,
                        la,
                        map_numbers=map_numbers,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        min_frac=min_frac,
                    )
                return res[rs, cs]

            _chunk_fn = _curv_2d

        out_da = da.blockwise(
            _chunk_fn,
            "ij",
            idx_r,
            "i",
            idx_c,
            "j",
            dtype=np_dtype,
            meta=np.empty((0, 0), dtype=np_dtype),
        )
        return xr.DataArray(
            out_da,
            dims=(lat_dim, lon_dim),
            coords=dict(grid.coords),
            name=name,
            attrs=dict(attrs or {}),
        )

    n_reg = 0 if prepared is None else len(prepared)
    if mode == "3d_bool":
        out_dtype: Any = np.bool_
    elif dtype in ("float64", np.float64, float):
        out_dtype = np.float64
    else:
        out_dtype = np.float32

    if n_reg == 0:
        out_da = da.zeros((0, n_lat, n_lon), chunks=((0,), lat_c, lon_c), dtype=out_dtype)
    else:

        def _curv_3d(r_blk: np.ndarray, c_blk: np.ndarray) -> np.ndarray:
            lo, la, rs, cs = _slice_coords(r_blk, c_blk)
            if mode == "3d_bool":
                res = prepared.mask_curvilinear_3d_bool(
                    lo,
                    la,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                    min_frac=min_frac,
                )
            elif out_dtype is np.float64:
                res = prepared.mask_curvilinear_3d_frac_f64(
                    lo,
                    la,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )
            else:
                res = prepared.mask_curvilinear_3d_frac(
                    lo,
                    la,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )
            return res[:, rs, cs]

        out_da = da.blockwise(
            _curv_3d,
            "kij",
            idx_r,
            "i",
            idx_c,
            "j",
            new_axes={"k": n_reg},
            dtype=out_dtype,
            meta=np.empty((0, 0, 0), dtype=out_dtype),
        )
    coords = dict(grid.coords)
    if region_coords:
        coords.update(region_coords)
    return xr.DataArray(
        out_da,
        dims=("region", lat_dim, lon_dim),
        coords=coords,
        name="mask",
    )


def dask_mask_unstructured(
    prepared: Any,
    grid: GridCoords,
    *,
    mode: str,
    map_numbers: bool = True,
    fill_value: int = -1,
    dtype: str = "int16",
    area_mode: str = "planar",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    str_labels: tuple[str, ...] | None = None,
    region_coords: dict[str, Any] | None = None,
    cell_chunks: tuple[int, ...] | int | None = None,
    name: str = "mask",
) -> Any:
    """Lazily compute a 1D or 2D ``(region, cell)`` mask across Dask unstructured cell chunks."""
    da = import_optional_dependency("dask.array", feature="lazy Dask unstructured masking")
    xr = import_optional_dependency("xarray", feature="lazy Dask unstructured masking")

    cell_dim = grid.dims[0]
    if cell_chunks is None:
        raw_chunks = getattr(getattr(grid.lon_source, "data", None), "chunks", None)
        chunks_1d = raw_chunks[0] if raw_chunks else (grid.lon.size,)
    elif isinstance(cell_chunks, int):
        chunks_1d = cell_chunks
    else:
        chunks_1d = cell_chunks

    lon_dask = da.from_array(grid.lon, chunks=chunks_1d)
    lat_dask = da.from_array(grid.lat, chunks=chunks_1d)

    if mode == "2d":
        if dtype == "str":
            lut = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
            np_dtype: Any = lut.dtype

            def _chunk_1d_str(lon_blk: np.ndarray, lat_blk: np.ndarray) -> np.ndarray:
                idx = prepared.mask_unstructured_i32(
                    lon_blk,
                    lat_blk,
                    map_numbers=False,
                    fill_value=-1,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )
                return lut[idx]

            _chunk_1d_fn = _chunk_1d_str
        else:
            np_dtype = {"int16": np.int16, "int32": np.int32, "float64": np.float64}[dtype]

            def _chunk_1d(lon_blk: np.ndarray, lat_blk: np.ndarray) -> np.ndarray:
                if dtype == "int16":
                    return prepared.mask_unstructured_i16(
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
                    return prepared.mask_unstructured_i32(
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
                return prepared.mask_unstructured_f64(
                    lon_blk,
                    lat_blk,
                    map_numbers=map_numbers,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )

            _chunk_1d_fn = _chunk_1d

        out_da = da.blockwise(
            _chunk_1d_fn,
            "i",
            lon_dask,
            "i",
            lat_dask,
            "i",
            dtype=np_dtype,
            meta=np.empty((0,), dtype=np_dtype),
        )
        return xr.DataArray(
            out_da,
            dims=(cell_dim,),
            coords=dict(grid.coords),
            name=name,
        )

    n_reg = 0 if prepared is None else len(prepared)

    if n_reg == 0:
        out_da = da.zeros((0, grid.lon.size), chunks=((0,), lon_dask.chunks[0]), dtype=np.bool_)
    else:

        def _chunk_3d(lon_blk: np.ndarray, lat_blk: np.ndarray) -> np.ndarray:
            return prepared.mask_unstructured_3d_bool(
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
            "ki",
            lon_dask,
            "i",
            lat_dask,
            "i",
            new_axes={"k": n_reg},
            dtype=np.bool_,
            meta=np.empty((0, 0), dtype=np.bool_),
        )
    coords = dict(grid.coords)
    if region_coords:
        coords.update(region_coords)
    return xr.DataArray(
        out_da,
        dims=("region", cell_dim),
        coords=coords,
        name="mask",
    )


def dask_mask_healpix(
    prepared: Any,
    nside: int,
    *,
    nest: bool = True,
    cell_ids: NDArray[np.uint64] | None = None,
    cell_dim: str = "cell",
    coords: dict[str, Any] | None = None,
    mode: str = "2d",
    map_numbers: bool = True,
    fill_value: int = -1,
    dtype: str = "int16",
    edge_rule: str = "regionmask",
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    str_labels: tuple[str, ...] | None = None,
    region_coords: dict[str, Any] | None = None,
    cell_chunks: tuple[int, ...] | int = 65_536,
    name: str = "mask",
) -> Any:
    """Lazily compute a 1D or 2D ``(region, cell)`` HEALPix mask across Dask cell chunks."""
    da = import_optional_dependency("dask.array", feature="lazy Dask HEALPix masking")
    xr = import_optional_dependency("xarray", feature="lazy Dask HEALPix masking")

    if cell_ids is None:
        n_total = 12 * nside * nside
        ids_dask = da.arange(n_total, chunks=cell_chunks, dtype=np.uint64)
    else:
        ids_dask = da.from_array(np.ascontiguousarray(cell_ids, dtype=np.uint64), chunks=cell_chunks)

    if mode == "2d":
        if dtype == "str":
            lut = np.asarray([*(str_labels or ()), ""], dtype=np.str_)
            np_dtype: Any = lut.dtype

            def _hp_chunk_2d_str(id_blk: np.ndarray) -> np.ndarray:
                id_u64 = np.ascontiguousarray(id_blk, dtype=np.uint64)
                idx = prepared.mask_healpix_i32(
                    nside,
                    nest=nest,
                    cell_ids=id_u64,
                    map_numbers=False,
                    fill_value=-1,
                    edge_rule=edge_rule,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )
                return lut[idx]

            _hp_2d_fn = _hp_chunk_2d_str
        else:
            np_dtype = {"int16": np.int16, "int32": np.int32, "float64": np.float64}[dtype]

            def _hp_chunk_2d(id_blk: np.ndarray) -> np.ndarray:
                id_u64 = np.ascontiguousarray(id_blk, dtype=np.uint64)
                if dtype == "int16":
                    return prepared.mask_healpix_i16(
                        nside,
                        nest=nest,
                        cell_ids=id_u64,
                        map_numbers=map_numbers,
                        fill_value=fill_value,
                        edge_rule=edge_rule,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                    )
                if dtype == "int32":
                    return prepared.mask_healpix_i32(
                        nside,
                        nest=nest,
                        cell_ids=id_u64,
                        map_numbers=map_numbers,
                        fill_value=fill_value,
                        edge_rule=edge_rule,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                    )
                return prepared.mask_healpix_f64(
                    nside,
                    nest=nest,
                    cell_ids=id_u64,
                    map_numbers=map_numbers,
                    edge_rule=edge_rule,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                )

            _hp_2d_fn = _hp_chunk_2d

        out_da = da.blockwise(
            _hp_2d_fn,
            "i",
            ids_dask,
            "i",
            dtype=np_dtype,
            meta=np.empty((0,), dtype=np_dtype),
        )
        return xr.DataArray(
            out_da,
            dims=(cell_dim,),
            coords=dict(coords or {}),
            name=name,
        )

    n_reg = 0 if prepared is None else len(prepared)

    if n_reg == 0:
        out_da = da.zeros((0, ids_dask.size), chunks=((0,), ids_dask.chunks[0]), dtype=np.bool_)
    else:

        def _hp_chunk_3d(id_blk: np.ndarray) -> np.ndarray:
            return prepared.mask_healpix_3d_bool(
                nside,
                nest=nest,
                cell_ids=np.ascontiguousarray(id_blk, dtype=np.uint64),
                edge_rule=edge_rule,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
            )

        out_da = da.blockwise(
            _hp_chunk_3d,
            "ki",
            ids_dask,
            "i",
            new_axes={"k": n_reg},
            dtype=np.bool_,
            meta=np.empty((0, 0), dtype=np.bool_),
        )
    out_coords = dict(coords or {})
    if region_coords:
        out_coords.update(region_coords)
    return xr.DataArray(
        out_da,
        dims=("region", cell_dim),
        coords=out_coords,
        name="mask",
    )


def _finalize_mean_chunk(arr: np.ndarray) -> np.ndarray:
    """Convert stacked ``(..., 2, n_regions)`` ``(weighted_sum, weight_sum)`` into NaN-safe mean."""
    w_val = arr[..., 0, :]
    w_sum = arr[..., 1, :]
    out = np.full(w_val.shape, np.nan, dtype=np.float64)
    np.divide(w_val, w_sum, out=out, where=(w_sum > 0.0))
    return out


def _nanmin_no_warn(arr: np.ndarray, axis: Any = None, keepdims: bool = False) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if keepdims:
            return np.nanmin(arr, axis=axis, keepdims=True)
        return np.nanmin(arr, axis=axis)


def _nanmax_no_warn(arr: np.ndarray, axis: Any = None, keepdims: bool = False) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if keepdims:
            return np.nanmax(arr, axis=axis, keepdims=True)
        return np.nanmax(arr, axis=axis)


def _coerce_block_float(blk: Any) -> np.ndarray:
    """Convert a Dask chunk (including MaskedArray) to float32/float64 with masked entries as NaN."""
    if isinstance(blk, np.ma.MaskedArray):
        dt = np.float32 if blk.dtype == np.float32 else np.float64
        if np.ma.is_masked(blk) and np.any(np.ma.getmaskarray(blk)):
            return np.ascontiguousarray(np.ma.filled(blk.astype(dt, copy=False), np.nan), dtype=dt)
        arr = np.asarray(np.ma.getdata(blk))
        return arr if arr.dtype in (np.float32, np.float64) else arr.astype(np.float64, copy=False)
    arr = np.asarray(blk)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float64, copy=False)
    return arr


def _validate_min_valid_frac(min_valid_frac: float | None) -> float | None:
    if min_valid_frac is None:
        return None
    if isinstance(min_valid_frac, bool) or not isinstance(min_valid_frac, (int, float)):
        raise TypeError("min_valid_frac must be a float in [0.0, 1.0]")
    val = float(min_valid_frac)
    if not np.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError("min_valid_frac must be in [0.0, 1.0]")
    return val


class _DaskLayout(NamedTuple):
    mvf: float | None
    dask_arr: Any
    n_reg: int
    sdim: int
    n_lead: int
    lead_dims: tuple[str, ...]
    lead_axes: tuple[int, ...]
    spatial_chunks: Any
    single_spatial_chunk: bool


def _prepare_dask_layout(
    prepared: Any,
    da_ordered: Any,
    grid: GridCoords,
    *,
    min_valid_frac: float | None,
    rs_plan: Any | None,
) -> _DaskLayout:
    mvf = _validate_min_valid_frac(min_valid_frac)
    dask_arr = da_ordered.data
    if prepared is not None:
        n_reg = len(prepared)
    elif rs_plan is not None:
        n_reg = rs_plan.n_regions
    else:
        raise ValueError("Either prepared or rs_plan must be provided")
    if grid.kind in ("unstructured", "healpix"):
        sdim = 1
    elif grid.kind == "nd" and grid.spatial_shape is not None:
        sdim = len(grid.spatial_shape)
    else:
        sdim = 2
    n_lead = da_ordered.ndim - sdim
    lead_dims = tuple(da_ordered.dims[:n_lead])
    lead_axes = tuple(range(n_lead))
    spatial_chunks = dask_arr.chunks[n_lead:]
    single_spatial_chunk = all(len(c) == 1 for c in spatial_chunks)
    return _DaskLayout(
        mvf=mvf,
        dask_arr=dask_arr,
        n_reg=n_reg,
        sdim=sdim,
        n_lead=n_lead,
        lead_dims=lead_dims,
        lead_axes=lead_axes,
        spatial_chunks=spatial_chunks,
        single_spatial_chunk=single_spatial_chunk,
    )


def _compile_dask_plan(
    prepared: Any,
    grid: GridCoords,
    lon_blk: NDArray[np.float64] | None,
    lat_blk: NDArray[np.float64] | None,
    w_blk: NDArray[Any] | None,
    hp_ids_blk: NDArray[np.uint64] | None = None,
    *,
    cos_lat: bool = False,
    use_cell_area: bool = False,
    fractional: bool = False,
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    lon_b: NDArray[np.float64] | None = None,
    lat_b: NDArray[np.float64] | None = None,
) -> Any:
    if grid.kind == "healpix":
        assert grid.healpix_nside is not None
        return prepared.compile_healpix_plan(
            grid.healpix_nside,
            nest=grid.healpix_nest,
            cell_ids=hp_ids_blk,
            weights=w_blk,
            cos_lat=cos_lat,
            edge_rule=edge_rule,
            use_overlap_resolution=use_overlap_resolution,
            parallel=parallel,
        )
    assert lon_blk is not None and lat_blk is not None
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
            lon_b=lon_b,
            lat_b=lat_b,
        )
    if grid.kind == "curvilinear":
        if fractional:
            return prepared.compile_curvilinear_frac_plan(
                lon_blk,
                lat_blk,
                lon_b=lon_b if (lon_b is not None and lon_b.ndim == 2) else None,
                lat_b=lat_b if (lat_b is not None and lat_b.ndim == 2) else None,
                weights=w_blk,
                cos_lat=cos_lat,
                use_cell_area=use_cell_area,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
            )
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


def _prepare_eager_dask_plan(
    prepared: Any,
    grid: GridCoords,
    weights: Any,
    rs_plan: Any | None,
    *,
    cos_lat: bool = False,
    use_cell_area: bool = False,
    fractional: bool = False,
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    lon_b: NDArray[np.float64] | None = None,
    lat_b: NDArray[np.float64] | None = None,
) -> tuple[Any, bool, Any | None]:
    w_raw = _unwrap_array_data(weights) if weights is not None else None
    w_is_dask = rs_plan is None and w_raw is not None and is_dask_collection(w_raw)
    if rs_plan is None and not w_is_dask:
        w_np: NDArray[Any] | None = None
        if w_raw is not None:
            w_np = _coerce_weights_np(w_raw)
            if grid.kind == "nd" and w_np.ndim > 1:
                w_np = np.ascontiguousarray(w_np.ravel())
        rect_lon = grid.lon_eval if (grid.kind == "rectilinear" and grid.lon_eval is not None) else grid.lon
        rs_plan = _compile_dask_plan(
            prepared,
            grid,
            rect_lon,
            grid.lat,
            w_np,
            grid.healpix_cell_ids,
            cos_lat=cos_lat,
            use_cell_area=use_cell_area,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            use_overlap_resolution=use_overlap_resolution,
            parallel=parallel,
            lon_b=lon_b,
            lat_b=lat_b,
        )
    return w_raw, w_is_dask, rs_plan


def dask_reduce(
    prepared: Any,
    da_ordered: Any,
    grid: GridCoords,
    *,
    kind: str,
    weights: Any = None,
    cos_lat: bool = False,
    use_cell_area: bool = False,
    fractional: bool = False,
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    ddof: int = 0,
    q: float | None = None,
    min_valid_frac: float | None = None,
    region_coords: dict[str, Any] | None = None,
    rs_plan: Any | None = None,
    chunk_cache: dict[tuple[Any, ...], Any] | None = None,
    lon_b: NDArray[np.float64] | None = None,
    lat_b: NDArray[np.float64] | None = None,
) -> Any:
    """Two-stage lazy streaming regional reduction over Dask-backed xarray DataArrays.

    Supports leading chunks (``time``, ``member``, ``level``, etc.) and spatial chunks
    (``lat``, ``lon`` / ``y``, ``x`` / ``cell`` / ``healpix`` / N-D swath) without calling ``.compute()``.
    """
    da = import_optional_dependency("dask.array", feature="lazy Dask regional reductions")
    xr = import_optional_dependency("xarray", feature="lazy Dask regional reductions")

    (
        mvf,
        dask_arr,
        n_reg,
        sdim,
        n_lead,
        lead_dims,
        lead_axes,
        spatial_chunks,
        single_spatial_chunk,
    ) = _prepare_dask_layout(
        prepared,
        da_ordered,
        grid,
        min_valid_frac=min_valid_frac,
        rs_plan=rs_plan,
    )

    # Non-associative global-sample statistics (`var`, `std`, `quantile`) and
    # valid-weight coverage thresholding (`min_valid_frac`) lazily merge spatial
    # chunks into a single spatial chunk while preserving full laziness along leading dims.
    if not single_spatial_chunk and (kind in ("var", "std", "quantile") or mvf is not None):
        dask_arr = dask_arr.rechunk({ax: -1 for ax in range(n_lead, da_ordered.ndim)})
        spatial_chunks = dask_arr.chunks[n_lead:]
        single_spatial_chunk = True

    def _run_plan_reduce(plan: Any, arr: np.ndarray) -> np.ndarray:
        if grid.kind == "nd" and grid.spatial_shape is not None and arr.ndim > n_lead + 1:
            lead_shape = arr.shape[:n_lead]
            arr = arr.reshape(*lead_shape, -1)
        return plan.reduce(
            arr,
            kind=kind,
            ddof=ddof,
            q=q,
            min_valid_frac=mvf,
            parallel=parallel,
        )

    rect_lon = grid.lon_eval if (grid.kind == "rectilinear" and grid.lon_eval is not None) else grid.lon

    if single_spatial_chunk:
        w_raw, w_is_dask, rs_plan = _prepare_eager_dask_plan(
            prepared,
            grid,
            weights,
            rs_plan,
            cos_lat=cos_lat,
            use_cell_area=use_cell_area,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            use_overlap_resolution=use_overlap_resolution,
            parallel=parallel,
            lon_b=lon_b,
            lat_b=lat_b,
        )
        if not w_is_dask:
            reg_ax = n_lead

            def _single_chunk_worker(blk: np.ndarray) -> np.ndarray:
                arr = _coerce_block_float(blk)
                return _run_plan_reduce(rs_plan, arr)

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
        else:
            # Keep Dask-backed weights lazy inside the Dask graph instead of eager compute().
            assert w_raw is not None
            w_single = w_raw.rechunk(-1)
            if w_single.ndim == 1 and (sdim == 1 or grid.kind == "rectilinear"):
                w_ind: tuple[int, ...] = (n_lead,)
            elif w_single.ndim == sdim:
                w_ind = tuple(range(n_lead, n_lead + sdim))
            else:
                w_ind = tuple(range(n_lead + sdim + 1, n_lead + sdim + 1 + w_single.ndim))
            plan_holder: list[Any] = [None]
            plan_lock = threading.Lock()
            reg_ax = n_lead

            def _single_chunk_worker_w(blk: np.ndarray, w_blk: np.ndarray) -> np.ndarray:
                with plan_lock:
                    plan = plan_holder[0]
                if plan is None:
                    w_arr = np.asarray(w_blk)
                    if grid.kind == "nd" and w_arr.ndim > 1:
                        w_arr = np.ascontiguousarray(w_arr.ravel())
                    compiled = _compile_dask_plan(
                        prepared,
                        grid,
                        rect_lon,
                        grid.lat,
                        w_arr,
                        grid.healpix_cell_ids,
                        cos_lat=cos_lat,
                        use_cell_area=use_cell_area,
                        fractional=fractional,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        lon_b=lon_b,
                        lat_b=lat_b,
                    )
                    with plan_lock:
                        if plan_holder[0] is None:
                            plan_holder[0] = compiled
                        plan = plan_holder[0]
                arr = _coerce_block_float(blk)
                return _run_plan_reduce(plan, arr)

            out_da = da.blockwise(
                _single_chunk_worker_w,
                (*lead_axes, reg_ax),
                dask_arr,
                tuple(range(da_ordered.ndim)),
                w_single,
                w_ind,
                new_axes={reg_ax: n_reg},
                concatenate=True,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
    elif (grid.kind in ("rectilinear", "curvilinear") and fractional) or (
        prepared is None and rs_plan is not None and grid.kind in ("rectilinear", "curvilinear")
    ):
        # Exact full-grid cell-edge fractional overlap sliced lazily per (lat, lon) chunk
        # so non-uniform grids and size-1 chunks remain bit-identical to eager reduction.
        w_raw_frac, w_is_dask_frac, rs_plan = _prepare_eager_dask_plan(
            prepared,
            grid,
            weights,
            rs_plan,
            cos_lat=cos_lat,
            use_cell_area=use_cell_area,
            fractional=fractional,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap_lon,
            use_overlap_resolution=use_overlap_resolution,
            parallel=parallel,
            lon_b=lon_b,
            lat_b=lat_b,
        )

        n_lat_len, n_lon_len = (
            grid.lat.shape if grid.kind == "curvilinear" else (grid.lat.size, grid.lon.size)
        )
        lat_ax, lon_ax = n_lead, n_lead + 1
        lat_idx_dask = da.from_array(np.arange(n_lat_len, dtype=np.int64), chunks=(spatial_chunks[0],))
        lon_idx_dask = da.from_array(np.arange(n_lon_len, dtype=np.int64), chunks=(spatial_chunks[1],))
        slice_cache = chunk_cache if chunk_cache is not None else {}
        slice_lock = threading.Lock()
        frac_plan_holder: list[Any] = [rs_plan]
        frac_plan_lock = threading.Lock()

        def _get_frac_slice_plan(r0: int, r1: int, c0: int, c1: int, w_full: np.ndarray | None) -> Any:
            skey = ("2d_frac", grid.kind, r0, r1, c0, c1)
            with slice_lock:
                plan = slice_cache.get(skey)
            if plan is not None:
                return plan
            with frac_plan_lock:
                base_plan = frac_plan_holder[0]
                if base_plan is None:
                    base_plan = _compile_dask_plan(
                        prepared,
                        grid,
                        rect_lon,
                        grid.lat,
                        w_full,
                        cos_lat=cos_lat,
                        use_cell_area=use_cell_area,
                        fractional=fractional,
                        area_mode=area_mode,
                        edge_rule=edge_rule,
                        wrap_lon=wrap_lon,
                        use_overlap_resolution=use_overlap_resolution,
                        parallel=parallel,
                        lon_b=lon_b,
                        lat_b=lat_b,
                    )
                    frac_plan_holder[0] = base_plan
            plan = base_plan.slice_rectilinear(r0, r1, c0, c1)
            with slice_lock:
                if len(slice_cache) < 256:
                    slice_cache[skey] = plan
            return plan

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

        def _finish_frac_block(plan: Any, data_blk: np.ndarray) -> np.ndarray:
            arr = _coerce_block_float(data_blk)
            lead_blk_shape = arr.shape[:n_lead]
            if kind == "mean":
                res = plan.partial_mean(arr, parallel=parallel)
                return res.reshape(*lead_blk_shape, 1, 1, 2, n_reg)
            res = plan.reduce(arr, kind=kind, ddof=ddof, q=q, parallel=parallel)
            return res.reshape(*lead_blk_shape, 1, 1, n_reg)

        if not w_is_dask_frac:

            def _frac_chunk_worker(
                data_blk: np.ndarray,
                lat_idx_blk: np.ndarray,
                lon_idx_blk: np.ndarray,
            ) -> np.ndarray:
                r0 = int(lat_idx_blk[0])
                r1 = r0 + int(lat_idx_blk.size)
                c0 = int(lon_idx_blk[0])
                c1 = c0 + int(lon_idx_blk.size)
                plan = _get_frac_slice_plan(r0, r1, c0, c1, None)
                return _finish_frac_block(plan, data_blk)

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
        else:
            assert w_raw_frac is not None
            w_single_frac = w_raw_frac.rechunk(-1)
            w_dummy_ind = tuple(range(n_lead + 100, n_lead + 100 + w_single_frac.ndim))

            def _frac_chunk_worker_w(
                data_blk: np.ndarray,
                lat_idx_blk: np.ndarray,
                lon_idx_blk: np.ndarray,
                w_blk: np.ndarray,
            ) -> np.ndarray:
                r0 = int(lat_idx_blk[0])
                r1 = r0 + int(lat_idx_blk.size)
                c0 = int(lon_idx_blk[0])
                c1 = c0 + int(lon_idx_blk.size)
                plan = _get_frac_slice_plan(r0, r1, c0, c1, np.asarray(w_blk))
                return _finish_frac_block(plan, data_blk)

            partial = da.blockwise(
                _frac_chunk_worker_w,
                out_ind_frac,
                dask_arr,
                tuple(range(da_ordered.ndim)),
                lat_idx_dask,
                (lat_ax,),
                lon_idx_dask,
                (lon_ax,),
                w_single_frac,
                w_dummy_ind,
                adjust_chunks={lat_ax: 1, lon_ax: 1},
                new_axes=new_axes_frac,
                concatenate=True,
                dtype=np.float64,
                meta=np.empty((0,) * len(out_ind_frac), dtype=np.float64),
            )
        if kind == "min":
            out_da = da.reduction(
                partial,
                chunk=_nanmin_no_warn,
                aggregate=_nanmin_no_warn,
                axis=spatial_sum_axes_frac,
                keepdims=False,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
        elif kind == "max":
            out_da = da.reduction(
                partial,
                chunk=_nanmax_no_warn,
                aggregate=_nanmax_no_warn,
                axis=spatial_sum_axes_frac,
                keepdims=False,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
        else:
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
        # Multi-spatial-chunk streaming with lightweight index/shape tuple cache keys (zero tobytes()).
        local_cache: dict[tuple[Any, ...], Any] = chunk_cache if chunk_cache is not None else {}
        cache_lock = threading.Lock()
        lon_nd_view = (
            grid.lon.reshape(grid.spatial_shape)
            if (grid.kind == "nd" and grid.spatial_shape is not None)
            else None
        )
        lat_nd_view = (
            grid.lat.reshape(grid.spatial_shape)
            if (grid.kind == "nd" and grid.spatial_shape is not None)
            else None
        )

        def _get_chunk_plan(
            key: tuple[int, ...],
            w_blk: np.ndarray | None,
        ) -> Any:
            with cache_lock:
                plan = local_cache.get(key)
            if plan is not None:
                return plan

            lon_c: NDArray[np.float64] | None = None
            lat_c: NDArray[np.float64] | None = None
            w_c: NDArray[Any] | None = w_blk
            hp_ids: NDArray[np.uint64] | None = None
            if grid.kind == "rectilinear":
                r0, r1, c0, c1 = key
                lon_c = np.ascontiguousarray(rect_lon[c0:c1], dtype=np.float64)
                lat_c = np.ascontiguousarray(grid.lat[r0:r1], dtype=np.float64)
            elif grid.kind == "curvilinear":
                r0, r1, c0, c1 = key
                lon_c = np.ascontiguousarray(grid.lon[r0:r1, c0:c1], dtype=np.float64)
                lat_c = np.ascontiguousarray(grid.lat[r0:r1, c0:c1], dtype=np.float64)
            elif grid.kind == "unstructured":
                i0, i1 = key
                lon_c = np.ascontiguousarray(grid.lon[i0:i1], dtype=np.float64)
                lat_c = np.ascontiguousarray(grid.lat[i0:i1], dtype=np.float64)
            elif grid.kind == "nd":
                assert lon_nd_view is not None and lat_nd_view is not None
                sl = tuple(slice(key[2 * d], key[2 * d + 1]) for d in range(sdim))
                lon_c = np.ascontiguousarray(lon_nd_view[sl].ravel(), dtype=np.float64)
                lat_c = np.ascontiguousarray(lat_nd_view[sl].ravel(), dtype=np.float64)
                w_c = np.ascontiguousarray(w_blk.ravel()) if (w_blk is not None and w_blk.ndim > 1) else w_blk
            else:  # healpix
                i0, i1 = key
                if grid.healpix_cell_ids is None:
                    hp_ids = np.arange(i0, i1, dtype=np.uint64)
                else:
                    hp_ids = np.ascontiguousarray(grid.healpix_cell_ids[i0:i1], dtype=np.uint64)
            plan = _compile_dask_plan(
                prepared,
                grid,
                lon_c,
                lat_c,
                w_c,
                hp_ids,
                cos_lat=cos_lat,
                use_cell_area=use_cell_area,
                fractional=fractional,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap_lon,
                use_overlap_resolution=use_overlap_resolution,
                parallel=parallel,
                lon_b=lon_b,
                lat_b=lat_b,
            )

            with cache_lock:
                if len(local_cache) < 256:
                    local_cache[key] = plan
            return plan

        def _make_worker(has_weights: bool) -> Any:
            def _multi_chunk_worker(
                data_blk: np.ndarray,
                *rest: np.ndarray,
            ) -> np.ndarray:
                idx_blks = rest[:sdim]
                w_blk = rest[sdim] if has_weights else None
                if sdim == 2:
                    r0 = int(idx_blks[0][0])
                    r1 = r0 + int(idx_blks[0].size)
                    c0 = int(idx_blks[1][0])
                    c1 = c0 + int(idx_blks[1].size)
                    key: tuple[int, ...] = (r0, r1, c0, c1)
                elif sdim == 1:
                    i0 = int(idx_blks[0][0])
                    i1 = i0 + int(idx_blks[0].size)
                    key = (i0, i1)
                else:
                    bounds: list[int] = []
                    for ib in idx_blks:
                        s0 = int(ib[0])
                        bounds.extend((s0, s0 + int(ib.size)))
                    key = tuple(bounds)

                plan = _get_chunk_plan(key, w_blk)
                arr = _coerce_block_float(data_blk)
                lead_blk_shape = arr.shape[:n_lead]
                if grid.kind == "nd" and arr.ndim > n_lead + 1:
                    arr = arr.reshape(*lead_blk_shape, -1)
                if kind == "mean":
                    res = plan.partial_mean(arr, parallel=parallel)
                    return res.reshape(*lead_blk_shape, *(1,) * sdim, 2, n_reg)
                res = plan.reduce(arr, kind=kind, ddof=ddof, q=q, parallel=parallel)
                return res.reshape(*lead_blk_shape, *(1,) * sdim, n_reg)

            return _multi_chunk_worker

        args: list[Any] = [dask_arr, tuple(range(da_ordered.ndim))]
        spatial_sum_axes = tuple(range(n_lead, n_lead + sdim))
        adjust = {ax: 1 for ax in spatial_sum_axes}
        for ax, ch in zip(spatial_sum_axes, spatial_chunks):
            dim_len = sum(ch)
            idx_dask = da.from_array(np.arange(dim_len, dtype=np.int64), chunks=(ch,))
            args.extend([idx_dask, (ax,)])

        has_weights = weights is not None
        if has_weights:
            w_raw = _unwrap_array_data(weights)
            if is_dask_collection(w_raw):
                if w_raw.ndim == 1:
                    w_dask = w_raw.rechunk((spatial_chunks[0],))
                    w_multi_ind: tuple[int, ...] = (n_lead,)
                else:
                    w_dask = w_raw.rechunk(spatial_chunks)
                    w_multi_ind = spatial_sum_axes
            else:
                w_arr = _coerce_weights_np(w_raw)
                if w_arr.ndim == 1:
                    w_dask = da.from_array(w_arr, chunks=(spatial_chunks[0],))
                    w_multi_ind = (n_lead,)
                else:
                    w_dask = da.from_array(w_arr, chunks=spatial_chunks)
                    w_multi_ind = spatial_sum_axes
            args.extend([w_dask, w_multi_ind])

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
        if kind == "min":
            out_da = da.reduction(
                partial,
                chunk=_nanmin_no_warn,
                aggregate=_nanmin_no_warn,
                axis=spatial_sum_axes,
                keepdims=False,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
        elif kind == "max":
            out_da = da.reduction(
                partial,
                chunk=_nanmax_no_warn,
                aggregate=_nanmax_no_warn,
                axis=spatial_sum_axes,
                keepdims=False,
                dtype=np.float64,
                meta=np.empty((0,) * (n_lead + 1), dtype=np.float64),
            )
        else:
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
        cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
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


def dask_reduce_multi(
    prepared: Any,
    da_ordered: Any,
    grid: GridCoords,
    *,
    kinds: list[str] | tuple[str, ...],
    stat_names: list[str] | tuple[str, ...] | None = None,
    weights: Any = None,
    cos_lat: bool = False,
    use_cell_area: bool = False,
    fractional: bool = False,
    area_mode: str = "spherical",
    edge_rule: str = "regionmask",
    wrap_lon: bool = True,
    use_overlap_resolution: bool = True,
    parallel: bool = True,
    ddof: int = 0,
    min_valid_frac: float | None = None,
    region_coords: dict[str, Any] | None = None,
    rs_plan: Any | None = None,
    lon_b: NDArray[np.float64] | None = None,
    lat_b: NDArray[np.float64] | None = None,
) -> Any:
    """Single-pass lazy multi-statistic regional reduction over Dask-backed DataArrays."""
    da = import_optional_dependency("dask.array", feature="lazy Dask regional_stats")
    xr = import_optional_dependency("xarray", feature="lazy Dask regional_stats")

    kind_list = [str(k) for k in kinds]
    if not kind_list:
        raise ValueError("kinds must contain at least one reduction statistic")
    name_list = [str(s) for s in stat_names] if stat_names is not None else list(kind_list)
    if len(name_list) != len(kind_list):
        raise ValueError("stat_names must match length of kinds")
    (
        mvf,
        dask_arr,
        n_reg,
        sdim,
        n_lead,
        lead_dims,
        lead_axes,
        _spatial_chunks,
        single_spatial_chunk,
    ) = _prepare_dask_layout(
        prepared,
        da_ordered,
        grid,
        min_valid_frac=min_valid_frac,
        rs_plan=rs_plan,
    )
    if not single_spatial_chunk:
        dask_arr = dask_arr.rechunk({ax: -1 for ax in range(n_lead, da_ordered.ndim)})

    def _run_multi(plan: Any, arr: np.ndarray) -> np.ndarray:
        if grid.kind == "nd" and grid.spatial_shape is not None and arr.ndim > n_lead + 1:
            lead_shape = arr.shape[:n_lead]
            arr = arr.reshape(*lead_shape, -1)
        return plan.reduce_multi(
            arr,
            kind_list,
            ddof=ddof,
            min_valid_frac=mvf,
            parallel=parallel,
        )

    stat_ax = n_lead + sdim + 10
    reg_ax = stat_ax + 1
    out_ind = (stat_ax, *lead_axes, reg_ax)
    n_stats = len(kind_list)

    w_raw, w_is_dask, rs_plan = _prepare_eager_dask_plan(
        prepared,
        grid,
        weights,
        rs_plan,
        cos_lat=cos_lat,
        use_cell_area=use_cell_area,
        fractional=fractional,
        area_mode=area_mode,
        edge_rule=edge_rule,
        wrap_lon=wrap_lon,
        use_overlap_resolution=use_overlap_resolution,
        parallel=parallel,
        lon_b=lon_b,
        lat_b=lat_b,
    )
    if not w_is_dask:

        def _multi_worker(blk: np.ndarray) -> np.ndarray:
            return _run_multi(rs_plan, _coerce_block_float(blk))

        out_da = da.blockwise(
            _multi_worker,
            out_ind,
            dask_arr,
            tuple(range(da_ordered.ndim)),
            new_axes={stat_ax: n_stats, reg_ax: n_reg},
            concatenate=True,
            dtype=np.float64,
            meta=np.empty((0,) * len(out_ind), dtype=np.float64),
        )
    else:
        assert w_raw is not None
        w_single = w_raw.rechunk(-1)
        if w_single.ndim == 1 and (sdim == 1 or grid.kind == "rectilinear"):
            w_ind: tuple[int, ...] = (n_lead,)
        elif w_single.ndim == sdim:
            w_ind = tuple(range(n_lead, n_lead + sdim))
        else:
            w_ind = tuple(range(n_lead + sdim + 20, n_lead + sdim + 20 + w_single.ndim))
        plan_holder: list[Any] = [None]
        plan_lock = threading.Lock()

        def _multi_worker_w(blk: np.ndarray, w_blk: np.ndarray) -> np.ndarray:
            with plan_lock:
                plan = plan_holder[0]
            if plan is None:
                w_arr = np.asarray(w_blk)
                if grid.kind == "nd" and w_arr.ndim > 1:
                    w_arr = np.ascontiguousarray(w_arr.ravel())
                rect_lon = (
                    grid.lon_eval if (grid.kind == "rectilinear" and grid.lon_eval is not None) else grid.lon
                )
                compiled = _compile_dask_plan(
                    prepared,
                    grid,
                    rect_lon,
                    grid.lat,
                    w_arr,
                    grid.healpix_cell_ids,
                    cos_lat=cos_lat,
                    use_cell_area=use_cell_area,
                    fractional=fractional,
                    area_mode=area_mode,
                    edge_rule=edge_rule,
                    wrap_lon=wrap_lon,
                    use_overlap_resolution=use_overlap_resolution,
                    parallel=parallel,
                    lon_b=lon_b,
                    lat_b=lat_b,
                )
                with plan_lock:
                    if plan_holder[0] is None:
                        plan_holder[0] = compiled
                    plan = plan_holder[0]
            return _run_multi(plan, _coerce_block_float(blk))

        out_da = da.blockwise(
            _multi_worker_w,
            out_ind,
            dask_arr,
            tuple(range(da_ordered.ndim)),
            w_single,
            w_ind,
            new_axes={stat_ax: n_stats, reg_ax: n_reg},
            concatenate=True,
            dtype=np.float64,
            meta=np.empty((0,) * len(out_ind), dtype=np.float64),
        )

    lead_coords = {
        cname: cval for cname, cval in da_ordered.coords.items() if all(d in lead_dims for d in cval.dims)
    }
    if region_coords:
        lead_coords.update(region_coords)
    dims = (*lead_dims, "region")
    attrs = dict(getattr(da_ordered, "attrs", {}))
    data_vars = {name: (dims, out_da[idx], attrs) for idx, name in enumerate(name_list)}
    return xr.Dataset(data_vars=data_vars, coords=lead_coords)
