"""Optional lazy Matplotlib/Cartopy plotting helpers for regionmaskx.

Fixes upstream ``regionmask#317`` (closed polygon borders), supports ``transform``
(PR ``#530``), and provides clean cartographic China inset / Nine-Dash Line helpers
kept strictly separate from scientific WGS-84 masking.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _build_closed_segments(regions: Any) -> tuple[list[np.ndarray], list[int]]:
    """Return closed ``(N, 2)`` ring arrays (fixing ``regionmask#317``) and owning region indices."""
    segments: list[np.ndarray] = []
    owners: list[int] = []
    for idx in range(len(regions)):
        parts = regions.prepared.ring_coords(idx)
        for part in parts:
            for lons, lats in part:
                if len(lons) < 2:
                    continue
                arr = np.column_stack((lons, lats))
                if not np.allclose(arr[0], arr[-1]):
                    arr = np.vstack((arr, arr[0:1]))
                segments.append(arr)
                owners.append(idx)
    return segments, owners


def _resolve_label_offsets(
    regions: Any,
    label: str,
    label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None,
) -> list[tuple[float, float]]:
    n_reg = len(regions)
    if label_offset is None:
        return [(0.0, 0.0)] * n_reg
    if isinstance(label_offset, dict):
        numbers = regions.numbers
        abbrevs = regions.abbrevs
        names = regions.names
        offsets: list[tuple[float, float]] = []
        for idx in range(n_reg):
            if label == "abbrev":
                keys: tuple[Any, ...] = (abbrevs[idx], numbers[idx], names[idx])
            elif label == "name":
                keys = (names[idx], abbrevs[idx], numbers[idx])
            else:
                keys = (numbers[idx], abbrevs[idx], names[idx])
            off = None
            for k in keys:
                if k in label_offset:
                    off = label_offset[k]
                    break
            if off is None:
                offsets.append((0.0, 0.0))
            else:
                if len(off) != 2:
                    raise ValueError(f"label_offset entry for {k!r} must have length 2, got {off!r}")
                offsets.append((float(off[0]), float(off[1])))
        return offsets
    if isinstance(label_offset, (str, bytes)) or len(label_offset) != 2:
        raise ValueError(
            f"label_offset must be a (dx, dy) pair or dict mapping region keys to (dx, dy); got {label_offset!r}"
        )
    dx, dy = float(label_offset[0]), float(label_offset[1])
    return [(dx, dy)] * n_reg


def _draw_labels(
    ax: Any,
    regions: Any,
    *,
    label: str = "number",
    text_kws: dict[str, Any] | None = None,
    transform: Any = None,
    label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
) -> None:
    if label == "number":
        texts = [str(n) for n in regions.numbers]
    elif label == "abbrev":
        texts = list(regions.abbrevs)
    elif label == "name":
        texts = list(regions.names)
    else:
        raise ValueError(f"label must be 'number', 'abbrev', or 'name'; got {label!r}")

    offsets = _resolve_label_offsets(regions, label, label_offset)
    kws = {"ha": "center", "va": "center", "fontsize": 8}
    if text_kws:
        kws.update(text_kws)
    if transform is not None:
        kws.setdefault("transform", transform)

    for (cx, cy), (dx, dy), txt in zip(regions.centroids, offsets, texts):
        ax.text(cx + dx, cy + dy, txt, **kws)


def plot_regions_axes(
    regions: Any,
    *,
    ax: Any = None,
    add_label: bool = True,
    label: str = "number",
    line_kws: dict[str, Any] | None = None,
    text_kws: dict[str, Any] | None = None,
    transform: Any = None,
    label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
) -> Any:
    """Plot closed region polygons on a standard Matplotlib Axes."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    if ax is None:
        _, ax = plt.subplots()

    segments, _ = _build_closed_segments(regions)
    lk: dict[str, Any] = {"edgecolors": "0.2", "facecolors": "none", "linewidths": 0.9}
    if line_kws:
        kws_copy = dict(line_kws)
        if "color" in kws_copy:
            kws_copy["edgecolors"] = kws_copy.pop("color")
        if "linewidth" in kws_copy:
            kws_copy["linewidths"] = kws_copy.pop("linewidth")
        if "lw" in kws_copy:
            kws_copy["linewidths"] = kws_copy.pop("lw")
        lk.update(kws_copy)
    if transform is not None:
        lk.setdefault("transform", transform)

    pc = PolyCollection(segments, closed=True, **lk)
    ax.add_collection(pc)
    ax.autoscale_view()

    if add_label:
        _draw_labels(
            ax,
            regions,
            label=label,
            text_kws=text_kws,
            transform=transform,
            label_offset=label_offset,
        )
    return ax


def plot_regions_cartopy(
    regions: Any,
    *,
    ax: Any = None,
    proj: Any = None,
    add_label: bool = True,
    label: str = "number",
    add_coastlines: bool = False,
    coastline_kws: dict[str, Any] | None = None,
    line_kws: dict[str, Any] | None = None,
    text_kws: dict[str, Any] | None = None,
    transform: Any = None,
    label_offset: tuple[float, float] | Sequence[float] | dict[Any, tuple[float, float]] | None = None,
) -> Any:
    """Plot closed region polygons on a Cartopy GeoAxes (supporting ``transform``, PR ``#530``)."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    if ax is None:
        projection = proj if proj is not None else ccrs.PlateCarree()
        _, ax = plt.subplots(subplot_kw={"projection": projection})

    data_crs = transform if transform is not None else ccrs.PlateCarree()
    if add_coastlines and hasattr(ax, "coastlines"):
        ax.coastlines(**(coastline_kws or {"linewidth": 0.6, "color": "0.5"}))

    segments, _ = _build_closed_segments(regions)
    lk: dict[str, Any] = {
        "edgecolors": "0.15",
        "facecolors": "none",
        "linewidths": 0.9,
        "transform": data_crs,
    }
    if line_kws:
        kws_copy = dict(line_kws)
        if "color" in kws_copy:
            kws_copy["edgecolors"] = kws_copy.pop("color")
        if "linewidth" in kws_copy:
            kws_copy["linewidths"] = kws_copy.pop("linewidth")
        if "lw" in kws_copy:
            kws_copy["linewidths"] = kws_copy.pop("lw")
        lk.update(kws_copy)
    pc = PolyCollection(segments, closed=True, **lk)
    ax.add_collection(pc)

    if add_label:
        _draw_labels(
            ax,
            regions,
            label=label,
            text_kws=text_kws,
            transform=data_crs,
            label_offset=label_offset,
        )
    return ax


def plot_3D_mask(mask_3D: Any, *, ax: Any = None, **kwargs: Any) -> Any:
    """Flatten and plot a 3D boolean mask."""
    from .core import flatten_3D_mask

    flat = flatten_3D_mask(mask_3D, dtype="float64")
    if hasattr(flat, "plot"):
        return flat.plot(ax=ax, **kwargs)
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    return ax.imshow(flat, origin="lower", **kwargs)


def add_mini_axes(
    ax: Any,
    bounds: tuple[float, float, float, float] = (0.76, 0.03, 0.22, 0.28),
    *,
    extent: tuple[float, float, float, float] = (105.0, 123.0, 2.0, 24.0),
    projection: Any = None,
    frame_lw: float = 0.8,
) -> Any:
    """Add a South China Sea / regional inset axes inside *ax* (plotting-only helper)."""
    fig = ax.figure
    pos = ax.get_position()
    rect = [
        pos.x0 + bounds[0] * pos.width,
        pos.y0 + bounds[1] * pos.height,
        bounds[2] * pos.width,
        bounds[3] * pos.height,
    ]
    if projection is None and hasattr(ax, "projection"):
        projection = ax.projection

    if projection is not None:
        import cartopy.crs as ccrs

        mini = fig.add_axes(rect, projection=projection)
        mini.set_extent(list(extent), crs=ccrs.PlateCarree())
    else:
        mini = fig.add_axes(rect)
        mini.set_xlim(extent[0], extent[1])
        mini.set_ylim(extent[2], extent[3])
    mini.set_xticks([])
    mini.set_yticks([])
    for spine in mini.spines.values():
        spine.set_linewidth(frame_lw)
    return mini


def add_nine_dash_line(
    ax: Any,
    segments: Sequence[Sequence[tuple[float, float]]] | None = None,
    *,
    review_number: str | None = None,
    transform: Any = None,
    **line_kws: Any,
) -> Any:
    """Plot Nine-Dash Line cartographic segments (pure polyline, separate from area masking)."""
    from matplotlib.collections import LineCollection

    # Default schematic 10/9-dash segments if user has not supplied a custom official pack.
    default_segs: list[list[tuple[float, float]]] = [
        [(109.2, 16.5), (108.5, 14.2)],
        [(108.8, 12.2), (109.3, 10.0)],
        [(110.2, 8.2), (111.5, 6.2)],
        [(112.4, 4.5), (114.2, 4.2)],
        [(115.6, 5.2), (117.0, 7.0)],
        [(118.2, 8.8), (119.0, 11.2)],
        [(119.5, 13.0), (119.8, 15.2)],
        [(120.2, 17.2), (120.8, 19.3)],
        [(121.6, 21.0), (122.4, 22.8)],
    ]
    segs = [np.asarray(s, dtype=np.float64) for s in (segments if segments is not None else default_segs)]
    kws: dict[str, Any] = {"color": "0.15", "linewidth": 1.1}
    kws.update(line_kws)
    if transform is not None:
        kws["transform"] = transform
    elif hasattr(ax, "projection"):
        import cartopy.crs as ccrs

        kws["transform"] = ccrs.PlateCarree()

    lc = LineCollection(segs, **kws)
    ax.add_collection(lc)
    if review_number:
        ax.text(
            0.02,
            0.02,
            review_number,
            transform=ax.transAxes,
            fontsize=7,
            color="0.35",
            ha="left",
            va="bottom",
        )
    return lc


def _ring_signed_area_2d(verts: np.ndarray) -> float:
    x = verts[:, 0]
    y = verts[:, 1]
    return 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))


def _build_region_clip_path(region: Any) -> Any:
    """Build (and cache) a closed Matplotlib compound ``Path`` from a ``Regions`` or ``_OneRegion``."""
    from matplotlib.path import Path

    cache_owner = getattr(region, "_parent", region)
    idx_key: int | None = getattr(region, "_idx", None)
    cache = getattr(cache_owner, "_clip_path_cache", None)
    if cache is not None and ("raw", idx_key) in cache:
        return cache[("raw", idx_key)]

    if idx_key is not None and hasattr(cache_owner, "_prepared"):
        indices = [idx_key]
        ring_getter = cache_owner._prepared.ring_coords
    elif hasattr(region, "_prepared"):
        indices = list(range(len(region)))
        ring_getter = region._prepared.ring_coords
    else:
        raise TypeError(
            f"region must be a Regions or _OneRegion instance; got {type(region).__name__}"
        )

    verts_list: list[np.ndarray] = []
    codes_list: list[np.ndarray] = []
    for idx in indices:
        parts = ring_getter(idx)
        for part in parts:
            for ring_i, (lons, lats) in enumerate(part):
                if len(lons) < 3:
                    continue
                arr = np.column_stack((lons, lats)).astype(np.float64, copy=False)
                if not np.allclose(arr[0], arr[-1]):
                    arr = np.vstack((arr, arr[0:1]))
                if len(arr) < 4:
                    continue
                # Enforce CCW exterior / CW hole winding for Matplotlib nonzero clip rule.
                area = _ring_signed_area_2d(arr)
                if (ring_i == 0 and area < 0.0) or (ring_i > 0 and area > 0.0):
                    arr = arr[::-1]
                codes = np.full(len(arr), Path.LINETO, dtype=Path.code_type)
                codes[0] = Path.MOVETO
                codes[-1] = Path.CLOSEPOLY
                verts_list.append(arr)
                codes_list.append(codes)

    if not verts_list:
        path = Path(np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=Path.code_type))
    else:
        path = Path(np.vstack(verts_list), np.concatenate(codes_list))

    if hasattr(cache_owner, "_clip_path_cache"):
        if cache is None:
            cache = {}
            cache_owner._clip_path_cache = cache
        cache[("raw", idx_key)] = path
    return path


def _build_projected_clip_path(region: Any, proj: Any, src_crs: Any) -> Any:
    """Project *region* polygons onto Cartopy *proj* and cache the resulting Matplotlib ``Path``."""
    from matplotlib.path import Path

    try:
        from cartopy.mpl.path import shapely_to_path as _to_path
    except ImportError:  # pragma: no cover
        from cartopy.mpl.patch import geos_to_path as _geos_to_path

        def _to_path(geom: Any) -> Any:
            paths = _geos_to_path(geom)
            return Path.make_compound_path(*paths) if paths else Path(np.zeros((0, 2)), np.zeros(0, dtype=Path.code_type))

    cache_owner = getattr(region, "_parent", region)
    idx_key: int | None = getattr(region, "_idx", None)
    try:
        cache_key: Any = ("proj", idx_key, proj, src_crs)
        hash(cache_key)
    except TypeError:
        cache_key = ("proj", idx_key, id(proj), repr(proj), id(src_crs))

    cache = getattr(cache_owner, "_clip_path_cache", None)
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    if idx_key is not None and hasattr(cache_owner, "polygons"):
        geoms = [cache_owner.polygons[idx_key]]
    elif hasattr(region, "polygons"):
        geoms = list(region.polygons)
    else:
        raise TypeError(
            f"region must be a Regions or _OneRegion instance; got {type(region).__name__}"
        )

    from shapely.geometry import MultiPolygon
    from shapely.ops import unary_union

    combined = geoms[0] if len(geoms) == 1 else unary_union(geoms)
    if isinstance(combined, MultiPolygon) or hasattr(proj, "project_geometry"):
        projected = proj.project_geometry(combined, src_crs)
    else:  # pragma: no cover
        projected = combined

    if projected is None or getattr(projected, "is_empty", False):
        path = Path(np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=Path.code_type))
    else:
        path = _to_path(projected)

    if hasattr(cache_owner, "_clip_path_cache"):
        if cache is None:
            cache = {}
            cache_owner._clip_path_cache = cache
        cache[cache_key] = path
    return path


def _iter_clippable_targets(artist: Any) -> list[Any]:
    if hasattr(artist, "set_clip_path"):
        return [artist]
    if hasattr(artist, "collections"):
        return list(artist.collections)
    if isinstance(artist, Sequence) and not isinstance(artist, (str, bytes)):
        targets: list[Any] = []
        for item in artist:
            targets.extend(_iter_clippable_targets(item))
        return targets
    raise TypeError(
        f"artist {type(artist).__name__} does not support set_clip_path or contain clippable collections"
    )


def clip_by_region(artist: Any, region: Any, *, transform: Any = None) -> Any:
    """Clip a Matplotlib/Cartopy artist (``contourf``, ``pcolormesh``, ``imshow``, ``quiver``, ``scatter``, collections) to *region*.

    Uses lazy imports for Matplotlib/Cartopy and caches constructed ``Path`` geometries.
    """
    targets = _iter_clippable_targets(artist)
    if not targets:
        return artist

    ax = getattr(targets[0], "axes", None)
    if ax is None:
        raise ValueError("artist must be attached to a Matplotlib Axes or Cartopy GeoAxes")

    if hasattr(ax, "projection"):
        import cartopy.crs as ccrs

        if transform is None or isinstance(transform, ccrs.CRS):
            src_crs = transform if transform is not None else ccrs.PlateCarree()
            clip_path = _build_projected_clip_path(region, ax.projection, src_crs)
            clip_transform = ax.transData
        else:
            clip_path = _build_region_clip_path(region)
            clip_transform = transform
    else:
        clip_path = _build_region_clip_path(region)
        clip_transform = transform if transform is not None else ax.transData

    for target in targets:
        if hasattr(target, "set_clip_on"):
            target.set_clip_on(True)
        target.set_clip_path(clip_path, transform=clip_transform)
    return artist
