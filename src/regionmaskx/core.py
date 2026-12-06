"""Core `Regions` and `_OneRegion` classes and functional masking/reduction helpers."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import _regionmaskx_rs as _rs
from .coords import (
    GridCoords,
    dask_mask_rectilinear,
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


def _normalize_mask_dtype(
    dtype: Any,
    numbers: list[int],
    fill_value: int,
) -> tuple[str, int]:
    if dtype is None:
        dtype = get_options()["mask_dtype"]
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
            f"Unsupported mask dtype {dtype!r}; expected 'int16', 'int32', 'float64', or 'auto'"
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
    if flag == "abbrevs":
        attrs["flag_values"] = np.asarray(numbers)
        attrs["flag_meanings"] = " ".join(a.replace(" ", "_") for a in abbrevs)
    elif flag == "names":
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
) -> Any:
    coords = dict(grid.coords)
    coords["region"] = ("region", np.asarray(numbers, dtype=np.int64))
    coords["abbrevs"] = ("region", np.asarray(abbrevs))
    coords["names"] = ("region", np.asarray(names))
    dims = ("region", *grid.dims)
    return xr.DataArray(arr, dims=dims, coords=coords, name=name)


class _OneRegion:
    """Lightweight view of a single region within a :class:`Regions` collection."""

    __slots__ = ("_parent", "_idx")

    def __init__(self, parent: Regions, idx: int) -> None:
        self._parent = parent
        self._idx = idx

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
        return self._parent._subset_by_indices([self._idx])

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
    ) -> Any:
        """Create a 2D integer (``int16``/``int32``, ``-1`` sentinel) or ``float64`` region mask."""
        opts = get_options()
        wrap = True if wrap_lon is None else bool(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)
        req_dtype, eff_fill = _normalize_mask_dtype(dtype, self._numbers, fill_value)

        # Dask spatial chunk fast path when lon_or_obj is a Dask-backed rectilinear DataArray
        if (
            lat is None
            and is_xarray_object(lon_or_obj)
            and is_dask_collection(lon_or_obj)
            and as_numpy is not True
        ):
            grid = extract_grid_coords(lon_or_obj, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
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
                    map_numbers=True,
                    fill_value=eff_fill,
                    dtype=req_dtype,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                    spatial_chunks=spatial_chunks,
                )
        else:
            grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)

        if grid.kind == "rectilinear":
            if req_dtype == "int16":
                arr = self._prepared.mask_rectilinear_i16(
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
                arr = self._prepared.mask_rectilinear_i32(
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
                arr = self._prepared.mask_rectilinear_f64(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
        elif grid.kind == "curvilinear":
            if req_dtype == "int16":
                arr = self._prepared.mask_curvilinear_i16(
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
                arr = self._prepared.mask_curvilinear_i32(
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
                arr = self._prepared.mask_curvilinear_f64(
                    grid.lon,
                    grid.lat,
                    map_numbers=True,
                    edge_rule=edge_rule,
                    wrap_lon=wrap,
                    use_overlap_resolution=use_ov_res,
                    parallel=parallel,
                )
        else:
            if req_dtype == "int16":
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
                    fill_value=None if req_dtype == "float64" else eff_fill,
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
                    fill_value=None if req_dtype == "float64" else eff_fill,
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
    ) -> Any:
        """Create a 3D ``(region, ...)`` boolean mask (or CSR :class:`SparseMask3D` when ``sparse=True``)."""
        opts = get_options()
        wrap = True if wrap_lon is None else bool(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)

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
                    spatial_chunks=spatial_chunks,
                )
        else:
            grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf, unstructured=unstructured)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)

        if sparse:
            if grid.kind != "rectilinear":
                raise NotImplementedError("sparse=True currently supports 1D rectilinear grids")
            return self._prepared.mask_rectilinear_3d_sparse(
                grid.lon,
                grid.lat,
                fractional=False,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )

        if grid.kind == "rectilinear":
            arr = self._prepared.mask_rectilinear_3d_bool(
                grid.lon,
                grid.lat,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        elif grid.kind == "curvilinear":
            idx2d = self._prepared.mask_curvilinear_i32(
                grid.lon,
                grid.lat,
                map_numbers=False,
                fill_value=-1,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
            arr = np.stack([idx2d == i for i in range(len(self))], axis=0)
        else:
            idx1d = self._prepared.mask_unstructured_i32(
                grid.lon,
                grid.lat,
                map_numbers=False,
                fill_value=-1,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
            arr = np.stack([idx1d == i for i in range(len(self))], axis=0)

        keep_indices = list(range(len(self)))
        if drop:
            spatial_axes = tuple(range(1, arr.ndim))
            keep_mask = np.any(arr, axis=spatial_axes)
            keep_indices = [i for i, k in enumerate(keep_mask) if k]
            arr = arr[keep_indices]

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
                )
        return arr

    def mask_3D_frac(
        self,
        lon_or_obj: Any,
        lat: Any = None,
        *,
        drop: bool = True,
        area_mode: str = "spherical",
        wrap_lon: bool | None = None,
        edge_rule: str = "regionmask",
        use_cf: bool | None = None,
        overlap: bool | None = None,
        dtype: Any = "float32",
        sparse: bool = False,
        as_numpy: bool | None = None,
    ) -> Any:
        """Compute exact analytical cell-polygon fractional overlap in ``[0.0, 1.0]``."""
        opts = get_options()
        wrap = True if wrap_lon is None else bool(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)

        if (
            lat is None
            and not sparse
            and not drop
            and dtype in ("float32", np.float32, None)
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
                return dask_mask_rectilinear(
                    self._prepared,
                    grid.lon_source,
                    grid.lat_source,
                    mode="3d_frac",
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

        grid = extract_grid_coords(lon_or_obj, lat, use_cf=use_cf)
        validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
        if grid.kind != "rectilinear":
            raise NotImplementedError(
                f"Analytical mask_3D_frac requires a 1D rectilinear grid; got {grid.kind!r}"
            )

        if sparse:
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

        arr = self._prepared.mask_rectilinear_3d_frac(
            grid.lon,
            grid.lat,
            area_mode=area_mode,
            edge_rule=edge_rule,
            wrap_lon=wrap,
            use_overlap_resolution=use_ov_res,
            parallel=parallel,
        )
        if dtype in ("float64", np.float64, float):
            arr = arr.astype(np.float64)
        elif dtype not in ("float32", np.float32, None):
            raise ValueError(f"Unsupported fractional mask dtype {dtype!r}")

        keep_indices = list(range(len(self)))
        if drop:
            keep_mask = np.any(arr > 0.0, axis=(1, 2))
            keep_indices = [i for i, k in enumerate(keep_mask) if k]
            arr = arr[keep_indices]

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
        )

    # ------------------------------------------------------------------
    # Fused Regional Reductions (`regional_mean` / `regional_sum` / `regional_count`)
    # ------------------------------------------------------------------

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
        wrap_lon: bool | None = True,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        drop: bool = False,
    ) -> Any:
        opts = get_options()
        wrap = True if wrap_lon is None else bool(wrap_lon)
        parallel = bool(opts["parallel"])
        use_ov_res = self._effective_overlap_resolution(overlap)

        is_xr = is_xarray_object(data)
        if is_xr:
            xr = _try_import_xarray()
            if hasattr(data, "data_vars"):
                # xr.Dataset: reduce each variable containing the spatial dims
                out_vars = {}
                for vname, da in data.data_vars.items():
                    out_vars[vname] = self._reduce(
                        da,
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
                        drop=drop,
                    )
                return xr.Dataset(out_vars, attrs=dict(data.attrs))

            grid = extract_grid_coords(
                data if (lon is None and lat is None) else lon,
                lat,
                use_cf=use_cf,
            )
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)

            if grid.kind == "rectilinear":
                lat_dim, lon_dim = grid.dims
                lead_dims = [d for d in data.dims if d not in (lat_dim, lon_dim)]
                if tuple(data.dims[-2:]) != (lat_dim, lon_dim):
                    da_ordered = data.transpose(*lead_dims, lat_dim, lon_dim)
                else:
                    da_ordered = data
            elif grid.kind == "unstructured":
                cell_dim = grid.dims[0]
                lead_dims = [d for d in data.dims if d != cell_dim]
                if data.dims[-1] != cell_dim:
                    da_ordered = data.transpose(*lead_dims, cell_dim)
                else:
                    da_ordered = data
            else:
                raise NotImplementedError("Fused reduction on 2D curvilinear grids is not yet supported")

            arr_raw = da_ordered.data
            if hasattr(arr_raw, "compute"):
                arr_raw = arr_raw.compute()
            arr_np = np.asarray(arr_raw)
        else:
            if lon is None or lat is None:
                raise TypeError("lon and lat are required when reducing a NumPy array")
            grid = extract_grid_coords(lon, lat, use_cf=use_cf)
            validate_bounds_and_crs(grid.lon, grid.lat, self.bounds_global, wrap, self._crs)
            arr_np = np.asarray(data)
            lead_dims = []

        if arr_np.dtype not in (np.float32, np.float64):
            arr_np = arr_np.astype(np.float64, copy=False)

        # Resolve weights shortcut ("cos_lat" / "area") or user-supplied array
        w_arr: NDArray[Any] | None = None
        if isinstance(weights, str):
            w_key = weights.lower()
            if w_key == "cos_lat":
                w_arr = np.cos(np.deg2rad(grid.lat))
            elif w_key == "area":
                w_arr = np.cos(np.deg2rad(grid.lat))
                fractional = True
                area_mode = "spherical"
            else:
                raise ValueError(
                    f"Unknown weights preset {weights!r}; expected 'cos_lat', 'area', array, or None"
                )
        elif weights is not None:
            w_raw = getattr(weights, "data", weights)
            if hasattr(w_raw, "compute"):
                w_raw = w_raw.compute()
            w_arr = np.asarray(w_raw)

        if grid.kind == "rectilinear":
            out = self._prepared.reduce_rectilinear(
                arr_np,
                grid.lon,
                grid.lat,
                weights=w_arr,
                kind=kind,
                fractional=fractional,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        elif grid.kind == "unstructured":
            out = self._prepared.reduce_unstructured(
                arr_np,
                grid.lon,
                grid.lat,
                weights=w_arr,
                kind=kind,
                area_mode=area_mode,
                edge_rule=edge_rule,
                wrap_lon=wrap,
                use_overlap_resolution=use_ov_res,
                parallel=parallel,
            )
        else:
            raise NotImplementedError("Fused reduction on 2D curvilinear grids is not yet supported")

        keep_indices = list(range(len(self)))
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
            lead_coords["region"] = ("region", np.asarray([self._numbers[i] for i in keep_indices], dtype=np.int64))
            lead_coords["abbrevs"] = ("region", np.asarray([self._abbrevs[i] for i in keep_indices]))
            lead_coords["names"] = ("region", np.asarray([self._names[i] for i in keep_indices]))
            return xr.DataArray(
                out,
                dims=(*lead_dims, "region"),
                coords=lead_coords,
                name=getattr(data, "name", None),
                attrs=dict(getattr(data, "attrs", {})),
            )
        return out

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
        wrap_lon: bool | None = True,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        drop: bool = False,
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
            drop=drop,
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
        wrap_lon: bool | None = True,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        drop: bool = False,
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
            drop=drop,
        )

    def regional_count(
        self,
        data: Any,
        lon: Any = None,
        lat: Any = None,
        *,
        edge_rule: str = "regionmask",
        wrap_lon: bool | None = True,
        overlap: bool | None = None,
        use_cf: bool | None = None,
        drop: bool = False,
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
            drop=drop,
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
