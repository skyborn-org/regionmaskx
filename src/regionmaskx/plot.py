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


def _draw_labels(
    ax: Any,
    regions: Any,
    *,
    label: str = "number",
    text_kws: dict[str, Any] | None = None,
    transform: Any = None,
) -> None:
    if label == "number":
        texts = [str(n) for n in regions.numbers]
    elif label == "abbrev":
        texts = list(regions.abbrevs)
    elif label == "name":
        texts = list(regions.names)
    else:
        raise ValueError(f"label must be 'number', 'abbrev', or 'name'; got {label!r}")

    kws = {"ha": "center", "va": "center", "fontsize": 8}
    if text_kws:
        kws.update(text_kws)
    if transform is not None:
        kws.setdefault("transform", transform)

    for (cx, cy), txt in zip(regions.centroids, texts):
        ax.text(cx, cy, txt, **kws)


def plot_regions_axes(
    regions: Any,
    *,
    ax: Any = None,
    add_label: bool = True,
    label: str = "number",
    line_kws: dict[str, Any] | None = None,
    text_kws: dict[str, Any] | None = None,
    transform: Any = None,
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
        _draw_labels(ax, regions, label=label, text_kws=text_kws, transform=transform)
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
        _draw_labels(ax, regions, label=label, text_kws=text_kws, transform=data_crs)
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
