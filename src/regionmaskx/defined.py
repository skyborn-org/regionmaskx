"""Lazy built-in region catalog and plugin provider registry (`regionmaskx.data_providers`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib.metadata import entry_points
from pathlib import Path
import threading
from typing import Any

from . import _regionmaskx_rs as _rs
from .core import Regions
from .options import get_options

_CACHE_LOCK = threading.RLock()
_CUSTOM_PROVIDERS: dict[str, Callable[[], Any]] = {}
_ENTRY_POINTS_LOADED = False
_CACHE: dict[str, Regions] = {}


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
    with _CACHE_LOCK:
        _CACHE.pop(f"ds:{dataset_id}", None)
    return out


def _load_dataset(
    dataset_ids: str | tuple[str, ...],
    *,
    display_name: str,
    overlap: bool,
    fallback_source: str | None = None,
) -> Regions:
    candidates = (dataset_ids,) if isinstance(dataset_ids, str) else dataset_ids
    cache_key = f"ds:{candidates[0]}"
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached is not None:
            return cached

    data_dir = get_options().get("data_dir")
    if data_dir:
        base = Path(data_dir)
        for ds_id in candidates:
            for fname in (f"{ds_id}.rmx.zst", f"{ds_id.replace('.', '_')}.rmx.zst"):
                p = base / fname
                if p.is_file():
                    reg = Regions.from_pack(p, dataset_id=ds_id, name=display_name, overlap=overlap)
                    with _CACHE_LOCK:
                        return _CACHE.setdefault(cache_key, reg)
            overlay = base / "overlay.rmx.zst"
            if overlay.is_file():
                try:
                    reg = Regions.from_pack(overlay, dataset_id=ds_id, name=display_name, overlap=overlap)
                    with _CACHE_LOCK:
                        return _CACHE.setdefault(cache_key, reg)
                except KeyError:
                    pass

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
            with _CACHE_LOCK:
                return _CACHE.setdefault(cache_key, reg)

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
    max_suggestions: int = 5,
) -> str:
    canonical_by_lower: dict[str, str] = {}
    for cand in (*_BUILTIN_NAMES, *providers):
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
        data_dir = get_options().get("data_dir")
        if data_dir:
            base = Path(data_dir)
            for fname in (f"{name}.rmx.zst", f"{name.replace('.', '_')}.rmx.zst"):
                p = base / fname
                if p.is_file():
                    return Regions.from_pack(p, dataset_id=name, name=name)
            overlay = base / "overlay.rmx.zst"
            if overlay.is_file():
                try:
                    return Regions.from_pack(overlay, dataset_id=name, name=name)
                except KeyError:
                    pass
        raise AttributeError(_format_unknown_defined_region_error(name, list_providers()))

    def __repr__(self) -> str:
        providers = list_providers()
        extra = f", providers={providers}" if providers else ""
        return f"<regionmaskx.defined_regions: {', '.join(_BUILTIN_NAMES)}{extra}>"

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        builtin_rows = [((name, True), (kind, False), (desc, False)) for name, kind, desc in _BUILTIN_ENTRIES]
        providers = list_providers()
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
        if providers:
            badges.append(f"{len(providers)} providers")
            max_rows = max(1, int(get_options()["display_max_rows"]))
            prov_rows = [((p, True), ("provider", False)) for p in providers[:max_rows]]
            sections.append(("Custom Providers", ("name", "kind"), prov_rows, len(providers), "providers"))
        return render_html_card(
            "regionmaskx.defined_regions",
            badges=badges,
            sections=sections,
        )


defined_regions = _DefinedRegions()
