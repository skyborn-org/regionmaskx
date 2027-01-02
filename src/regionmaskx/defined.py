"""Lazy built-in region catalog and plugin provider registry (`regionmaskx.data_providers`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.metadata import entry_points
import os
from pathlib import Path
import threading
from typing import Any, NamedTuple

from . import _regionmaskx_rs as _rs
from .core import Regions
from .options import get_options

_CACHE_LOCK = threading.RLock()
_CUSTOM_PROVIDERS: dict[str, Callable[[], Any]] = {}
_ENTRY_POINTS_LOADED = False
_CACHE: dict[str, Any] = {}
_PACK_SUFFIX = ".rmx.zst"


class _DatasetCacheEntry(NamedTuple):
    regions: Regions
    candidates: tuple[str, ...]
    pack_path: str | None
    mtime_ns: int | None
    size: int | None


def _normalize_path(path: str | Path) -> str:
    expanded = Path(path).expanduser()
    try:
        return str(expanded.resolve(strict=False))
    except OSError:
        return os.path.abspath(str(expanded))


def _normalize_data_dir(data_dir: str | Path | None) -> str | None:
    if not data_dir:
        return None
    return _normalize_path(data_dir)


def _file_fingerprint(path: str | Path) -> tuple[int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _find_direct_pack_file(base: Path, candidates: tuple[str, ...]) -> tuple[Path, str] | None:
    for ds_id in candidates:
        for fname in (f"{ds_id}{_PACK_SUFFIX}", f"{ds_id.replace('.', '_')}{_PACK_SUFFIX}"):
            p = base / fname
            try:
                if p.is_file():
                    return p, ds_id
            except OSError:
                continue
    return None


def _evict_dataset_cache(dataset_id: str, output_path: Path | None = None) -> None:
    normalized_id = dataset_id.replace(".", "_")
    resolved_out = _normalize_path(output_path) if output_path is not None else None
    with _CACHE_LOCK:
        _CACHE.pop(f"ds:{dataset_id}", None)
        keys_to_remove: list[str] = []
        for key, value in _CACHE.items():
            if not isinstance(value, _DatasetCacheEntry):
                continue
            if dataset_id in value.candidates or any(
                c.replace(".", "_") == normalized_id for c in value.candidates
            ):
                keys_to_remove.append(key)
            elif resolved_out is not None and value.pack_path == resolved_out:
                keys_to_remove.append(key)
        for key in keys_to_remove:
            _CACHE.pop(key, None)


def _discover_data_dir_packs(data_dir: str | Path | None = None) -> list[str]:
    if data_dir is None:
        data_dir = get_options().get("data_dir")
    if not data_dir:
        return []
    packs: set[str] = set()
    try:
        with os.scandir(Path(data_dir).expanduser()) as entries:
            for entry in entries:
                name = entry.name
                if not name.endswith(_PACK_SUFFIX) or name == f"overlay{_PACK_SUFFIX}":
                    continue
                stem = name[: -len(_PACK_SUFFIX)]
                if not stem:
                    continue
                try:
                    if entry.is_file():
                        packs.add(stem)
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(packs)


def _discover_entry_points() -> None:
    global _ENTRY_POINTS_LOADED
    with _CACHE_LOCK:
        if _ENTRY_POINTS_LOADED:
            return
        _ENTRY_POINTS_LOADED = True
        try:
            eps = entry_points(group="regionmaskx.data_providers")
        except TypeError:  # pragma: no cover
            all_eps: Any = entry_points()
            eps = all_eps.get("regionmaskx.data_providers", ())
        for ep in eps:
            if ep.name not in _CUSTOM_PROVIDERS:
                _CUSTOM_PROVIDERS[ep.name] = ep.load()


def register_provider(name: str, loader: Callable[[], Any]) -> None:
    """Register an external region pack provider (e.g., China standard boundary packs)."""
    if not callable(loader):
        raise TypeError("provider loader must be callable")
    with _CACHE_LOCK:
        _CUSTOM_PROVIDERS[name] = loader
        _CACHE.pop(f"provider:{name}", None)


def list_providers() -> list[str]:
    """List registered external region pack providers (including ``regionmaskx.data_providers`` entry points)."""
    _discover_entry_points()
    with _CACHE_LOCK:
        return sorted(_CUSTOM_PROVIDERS)


def compile_pack(
    source_path_or_regions: str | Path | Regions,
    output_path: str | Path,
    *,
    dataset_id: str,
    upstream_version: str = "1.0",
    gcj02_to_wgs84: bool = False,
    number_col: str | None = None,
    name_col: str | None = None,
    abbrev_col: str | None = None,
    iso_col: str | None = None,
) -> Path:
    """Compile a Shapefile, GeoJSON, or :class:`Regions` into a pure-Rust RMXR v2 ``.rmx.zst`` pack.

    Supports automatic ``adcode`` detection, duplicate key disambiguation, and
    ``gcj02_to_wgs84`` coordinate conversion without GDAL/GeoPandas.
    """
    out = Path(output_path)
    if isinstance(source_path_or_regions, Regions):
        _rs.compile_rmx_pack_from_prepared(
            source_path_or_regions._prepared,
            str(out),
            dataset_id=dataset_id,
            upstream_version=upstream_version,
            crs=source_path_or_regions.crs or "EPSG:4326",
            gcj02_to_wgs84=gcj02_to_wgs84,
        )
    else:
        src = Path(source_path_or_regions)
        _rs.compile_rmx_pack_from_file(
            str(src),
            str(out),
            dataset_id=dataset_id,
            upstream_version=upstream_version,
            gcj02_to_wgs84=gcj02_to_wgs84,
            number_col=number_col,
            name_col=name_col,
            abbrev_col=abbrev_col,
            iso_col=iso_col,
        )
    _evict_dataset_cache(dataset_id, out)
    return out


def _store_dataset_cache_entry(cache_key: str, entry: _DatasetCacheEntry) -> Regions:
    with _CACHE_LOCK:
        existing = _CACHE.get(cache_key)
        if (
            isinstance(existing, _DatasetCacheEntry)
            and existing.pack_path == entry.pack_path
            and existing.mtime_ns == entry.mtime_ns
            and existing.size == entry.size
        ):
            return existing.regions
        _CACHE[cache_key] = entry
        return entry.regions


def _load_dataset(
    dataset_ids: str | tuple[str, ...],
    *,
    display_name: str,
    overlap: bool | None = None,
    fallback_source: str | None = None,
    allow_builtin: bool = True,
) -> Regions:
    candidates = (dataset_ids,) if isinstance(dataset_ids, str) else dataset_ids
    effective_data_dir = _normalize_data_dir(get_options().get("data_dir"))
    cache_key = f"ds:{effective_data_dir or '<builtin>'}:{candidates[0]}"

    base = Path(effective_data_dir) if effective_data_dir is not None else None
    direct_pack = _find_direct_pack_file(base, candidates) if base is not None else None

    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)

    if isinstance(cached, _DatasetCacheEntry):
        if cached.pack_path is not None:
            if direct_pack is not None and _normalize_path(direct_pack[0]) != cached.pack_path:
                pass
            else:
                fp = _file_fingerprint(cached.pack_path)
                if fp is not None and fp == (cached.mtime_ns, cached.size):
                    return cached.regions
        else:
            if base is None:
                return cached.regions
            overlay_path = base / f"overlay{_PACK_SUFFIX}"
            has_overlay = False
            try:
                has_overlay = overlay_path.is_file()
            except OSError:
                has_overlay = False
            if direct_pack is None and not has_overlay:
                return cached.regions

    if base is not None:
        if direct_pack is not None:
            p, ds_id = direct_pack
            resolved_p = _normalize_path(p)
            fp = _file_fingerprint(p)
            reg = Regions.from_pack(p, dataset_id=ds_id, name=display_name, overlap=overlap)
            entry = _DatasetCacheEntry(
                regions=reg,
                candidates=candidates,
                pack_path=resolved_p,
                mtime_ns=fp[0] if fp is not None else None,
                size=fp[1] if fp is not None else None,
            )
            return _store_dataset_cache_entry(cache_key, entry)

        overlay = base / f"overlay{_PACK_SUFFIX}"
        overlay_is_file = False
        try:
            overlay_is_file = overlay.is_file()
        except OSError:
            overlay_is_file = False
        if overlay_is_file:
            resolved_overlay = _normalize_path(overlay)
            for ds_id in candidates:
                try:
                    fp = _file_fingerprint(overlay)
                    reg = Regions.from_pack(overlay, dataset_id=ds_id, name=display_name, overlap=overlap)
                    entry = _DatasetCacheEntry(
                        regions=reg,
                        candidates=candidates,
                        pack_path=resolved_overlay,
                        mtime_ns=fp[0] if fp is not None else None,
                        size=fp[1] if fp is not None else None,
                    )
                    return _store_dataset_cache_entry(cache_key, entry)
                except KeyError:
                    pass

    if not allow_builtin:
        with _CACHE_LOCK:
            _CACHE.pop(cache_key, None)
        raise KeyError(f"Dataset {candidates[0]!r} was not found in data_dir {effective_data_dir!r}.")

    if isinstance(cached, _DatasetCacheEntry) and cached.pack_path is None:
        return cached.regions

    available = set(_rs.list_builtin_datasets())
    for ds_id in candidates:
        if ds_id in available:
            prep, meta = _rs.load_builtin_dataset(ds_id)
            cols = meta.get("columns", {})
            reg = Regions(
                prep,
                name=display_name,
                source=fallback_source
                or f"regionmaskx built-in ({ds_id} v{meta.get('upstream_version', '?')})",
                overlap=overlap,
                crs=str(meta.get("crs", "EPSG:4326")),
                metadata=cols,
            )
            entry = _DatasetCacheEntry(
                regions=reg,
                candidates=candidates,
                pack_path=None,
                mtime_ns=None,
                size=None,
            )
            return _store_dataset_cache_entry(cache_key, entry)

    with _CACHE_LOCK:
        _CACHE.pop(cache_key, None)
    raise KeyError(
        f"Dataset {candidates[0]!r} is not bundled in the core offline registry "
        f"(available: {sorted(available)}). Install optional data pack or set REGIONMASKX_DATA_DIR."
    )


class _AR6Namespace:
    @property
    def all(self) -> Regions:
        return _load_dataset(
            ("ar6.all", "ar6_v4.all", "ar6"),
            display_name="AR6 reference regions (all)",
            overlap=False,
            fallback_source="IPCC WGI v4 (Iturbide et al., 2020, CC BY 4.0)",
        )

    @property
    def land(self) -> Regions:
        return _load_dataset(
            ("ar6.land", "ar6_v4.land"),
            display_name="AR6 reference regions (land)",
            overlap=False,
            fallback_source="IPCC WGI v4 (Iturbide et al., 2020, CC BY 4.0)",
        )

    @property
    def ocean(self) -> Regions:
        return _load_dataset(
            ("ar6.ocean", "ar6_v4.ocean"),
            display_name="AR6 reference regions (ocean)",
            overlap=False,
            fallback_source="IPCC WGI v4 (Iturbide et al., 2020, CC BY 4.0)",
        )

    def __repr__(self) -> str:
        return "<regionmaskx.defined_regions.ar6 (.all, .land, .ocean)>"


def _load_provider_candidates(
    candidates: tuple[str, ...],
) -> Regions | None:
    """Resolve the first matching custom provider or entry point for candidate keys."""
    _discover_entry_points()
    with _CACHE_LOCK:
        for ds_id in candidates:
            loader = _CUSTOM_PROVIDERS.get(ds_id)
            if loader is not None:
                cache_key = f"provider:{ds_id}"
                if cache_key not in _CACHE:
                    _CACHE[cache_key] = loader()
                return _CACHE[cache_key]
    return None


class _NaturalEarthVersionNamespace:
    __slots__ = ("_version", "_fallback_versions")

    def __init__(
        self,
        version: str,
        fallback_version: str | Sequence[str] | None = None,
    ) -> None:
        self._version = version
        if fallback_version is None:
            self._fallback_versions: tuple[str, ...] = ()
        elif isinstance(fallback_version, str):
            self._fallback_versions = (fallback_version,)
        else:
            self._fallback_versions = tuple(fallback_version)

    def _candidates(self, layer: str) -> tuple[str, ...]:
        out = [
            f"natural_earth_{self._version}.{layer}",
            f"natural_earth.{self._version}.{layer}",
            f"ne_{self._version}.{layer}",
        ]
        for fb in self._fallback_versions:
            out.extend(
                [
                    f"natural_earth_{fb}.{layer}",
                    f"natural_earth.{fb}.{layer}",
                    f"ne_{fb}.{layer}",
                ]
            )
        out.append(layer)
        return tuple(dict.fromkeys(out))

    def _load_10m(self, layer: str, *, display_name: str) -> Regions:
        candidates = self._candidates(layer)
        reg = _load_provider_candidates(candidates)
        if reg is not None:
            return reg
        try:
            return _load_dataset(
                candidates,
                display_name=display_name,
                overlap=False,
            )
        except KeyError as exc:
            raise KeyError(
                f"{display_name} ({candidates[0]!r}) is high-resolution 10m geometry not bundled "
                f"in the offline core registry. Register a provider via "
                f"`regionmaskx.register_provider({candidates[0]!r}, loader)` (or a "
                f"`regionmaskx.data_providers` entry point), or place `{candidates[0]}.rmx.zst` "
                f"in `REGIONMASKX_DATA_DIR`."
            ) from exc

    @property
    def countries_110(self) -> Regions:
        return _load_dataset(
            self._candidates("countries_110"),
            display_name=f"Natural Earth {self._version} countries 110m",
            overlap=False,
        )

    @property
    def land_110(self) -> Regions:
        return _load_dataset(
            self._candidates("land_110"),
            display_name=f"Natural Earth {self._version} land 110m",
            overlap=False,
        )

    @property
    def countries_50(self) -> Regions:
        return _load_dataset(
            self._candidates("countries_50"),
            display_name=f"Natural Earth {self._version} countries 50m",
            overlap=False,
        )

    @property
    def land_50(self) -> Regions:
        return _load_dataset(
            self._candidates("land_50"),
            display_name=f"Natural Earth {self._version} land 50m",
            overlap=False,
        )

    @property
    def ocean_basins_50(self) -> Regions:
        return _load_dataset(
            self._candidates("ocean_basins_50"),
            display_name=f"Natural Earth {self._version} ocean basins 50m",
            overlap=False,
        )

    @property
    def us_states_50(self) -> Regions:
        return _load_dataset(
            self._candidates("us_states_50"),
            display_name=f"Natural Earth {self._version} US states 50m",
            overlap=False,
        )

    @property
    def countries_10(self) -> Regions:
        return self._load_10m(
            "countries_10",
            display_name=f"Natural Earth {self._version} countries 10m",
        )

    @property
    def land_10(self) -> Regions:
        return self._load_10m(
            "land_10",
            display_name=f"Natural Earth {self._version} land 10m",
        )

    @property
    def us_states_10(self) -> Regions:
        return self._load_10m(
            "us_states_10",
            display_name=f"Natural Earth {self._version} US states 10m",
        )

    def __repr__(self) -> str:
        return f"<regionmaskx.defined_regions.natural_earth_{self._version}>"


_BUILTIN_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("giorgi", "dataset", "Giorgi reference regions"),
    ("srex", "dataset", "SREX reference regions"),
    ("prudence", "dataset", "PRUDENCE European regions"),
    ("climate_indices", "dataset", "NOAA/WMO Climate Indices"),
    ("continents", "dataset", "World Continents (Natural Earth 110m)"),
    ("htap", "dataset", "HTAP Tier-1 receptor regions"),
    ("ar6", "namespace", "IPCC AR6 reference regions (all, land, ocean)"),
    ("natural_earth", "namespace", "Natural Earth v5.1.2 (alias)"),
    ("natural_earth_v5_1_2", "namespace", "Natural Earth v5.1.2 datasets"),
    ("natural_earth_v5_0_0", "namespace", "Natural Earth v5.0.0 datasets"),
    ("natural_earth_v4_1_0", "namespace", "Natural Earth v4.1.0 datasets"),
)
_BUILTIN_NAMES: tuple[str, ...] = tuple(entry[0] for entry in _BUILTIN_ENTRIES)


def _format_unknown_defined_region_error(
    name: str,
    providers: Sequence[str],
    *,
    data_dir_packs: Sequence[str] = (),
    max_suggestions: int = 5,
) -> str:
    canonical_by_lower: dict[str, str] = {}
    for cand in (*_BUILTIN_NAMES, *providers, *data_dir_packs):
        low = cand.lower()
        if low not in canonical_by_lower:
            canonical_by_lower[low] = cand

    suggestions: list[str] = []
    if name and canonical_by_lower:
        import difflib

        raw_matches = difflib.get_close_matches(
            name.lower(),
            list(canonical_by_lower),
            n=max_suggestions,
            cutoff=0.6,
        )
        suggestions = [canonical_by_lower[m] for m in raw_matches]

    parts = [f"'defined_regions' has no dataset or provider {name!r}."]
    if suggestions:
        parts.append(f"Did you mean: {', '.join(repr(s) for s in suggestions)}?")
    parts.append(f"Built-in datasets/namespaces: {', '.join(_BUILTIN_NAMES)}.")
    parts.append(f"Registered providers: {list(providers)}.")
    if data_dir_packs:
        parts.append(f"Data dir packs: {list(data_dir_packs)}.")
    return " ".join(parts)


class _DefinedRegions:
    """Offline-first built-in climate/Natural Earth regions and extensible provider registry."""

    def __init__(self) -> None:
        self.ar6 = _AR6Namespace()
        self.natural_earth_v5_1_2 = _NaturalEarthVersionNamespace("v5_1_2")
        self.natural_earth_v5_0_0 = _NaturalEarthVersionNamespace("v5_0_0", fallback_version=("v5_1_2",))
        self.natural_earth_v4_1_0 = _NaturalEarthVersionNamespace(
            "v4_1_0", fallback_version=("v5_0_0", "v5_1_2")
        )
        self.natural_earth = self.natural_earth_v5_1_2

    @property
    def giorgi(self) -> Regions:
        return _load_dataset(
            "giorgi",
            display_name="Giorgi reference regions",
            overlap=False,
            fallback_source="Giorgi & Francisco (2000)",
        )

    @property
    def srex(self) -> Regions:
        return _load_dataset(
            "srex",
            display_name="SREX reference regions",
            overlap=False,
            fallback_source="Seneviratne et al. (2012)",
        )

    @property
    def prudence(self) -> Regions:
        return _load_dataset(
            "prudence",
            display_name="PRUDENCE European regions",
            overlap=True,
            fallback_source="Christensen & Christensen (2007)",
        )

    @property
    def climate_indices(self) -> Regions:
        return _load_dataset(
            ("climate_indices", "climate_oscillations"),
            display_name="NOAA/WMO Climate Indices",
            overlap=True,
            fallback_source="NOAA / WMO Climate Oscillation Indices",
        )

    @property
    def continents(self) -> Regions:
        return _load_dataset(
            "continents",
            display_name="World Continents (Natural Earth 110m)",
            overlap=False,
            fallback_source="Natural Earth v5.1.2 (110m)",
        )

    @property
    def htap(self) -> Regions:
        return _load_dataset(
            ("htap", "htap2"),
            display_name="HTAP Tier-1 receptor regions",
            overlap=False,
            fallback_source="TF HTAP Tier-1 / HTAP2",
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(f"'{type(self).__name__}' object has no attribute {name!r}")
        _discover_entry_points()
        with _CACHE_LOCK:
            loader = _CUSTOM_PROVIDERS.get(name)
            if loader is not None:
                cache_key = f"provider:{name}"
                if cache_key not in _CACHE:
                    res = loader()
                    _CACHE[cache_key] = res
                return _CACHE[cache_key]
        if get_options().get("data_dir"):
            try:
                return _load_dataset(
                    name,
                    display_name=name,
                    overlap=None,
                    allow_builtin=False,
                )
            except KeyError:
                pass
        raise AttributeError(
            _format_unknown_defined_region_error(
                name,
                list_providers(),
                data_dir_packs=_discover_data_dir_packs(),
            )
        )

    def __repr__(self) -> str:
        providers = list_providers()
        data_dir_packs = _discover_data_dir_packs()
        extras: list[str] = []
        if providers:
            extras.append(f"providers={providers}")
        if data_dir_packs:
            extras.append(f"data_dir_packs={data_dir_packs}")
        extra = f", {', '.join(extras)}" if extras else ""
        return f"<regionmaskx.defined_regions: {', '.join(_BUILTIN_NAMES)}{extra}>"

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        builtin_rows = [((name, True), (kind, False), (desc, False)) for name, kind, desc in _BUILTIN_ENTRIES]
        providers = list_providers()
        data_dir_packs = _discover_data_dir_packs()
        badges = [f"{len(builtin_rows)} built-in"]
        sections: list[tuple[str, Sequence[str], Sequence[Sequence[tuple[Any, bool]]], int, str]] = [
            (
                "Built-in Datasets & Namespaces",
                ("name", "kind", "description"),
                builtin_rows,
                len(builtin_rows),
                "entries",
            )
        ]
        max_rows = max(1, int(get_options()["display_max_rows"]))
        if providers:
            badges.append(f"{len(providers)} providers")
            prov_rows = [((p, True), ("provider", False)) for p in providers[:max_rows]]
            sections.append(("Custom Providers", ("name", "kind"), prov_rows, len(providers), "providers"))
        if data_dir_packs:
            badges.append(f"{len(data_dir_packs)} data_dir packs")
            pack_rows = [((p, True), ("pack", False)) for p in data_dir_packs[:max_rows]]
            sections.append(("Data Dir Packs", ("name", "kind"), pack_rows, len(data_dir_packs), "packs"))
        return render_html_card(
            "regionmaskx.defined_regions",
            badges=badges,
            sections=sections,
        )


defined_regions = _DefinedRegions()
