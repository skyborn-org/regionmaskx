"""Optional lazy Matplotlib/Cartopy plotting helpers for regionmaskx.

Fixes upstream ``regionmask#317`` (closed polygon borders), supports ``transform``
(PR ``#530``), and provides clean cartographic China inset / Nine-Dash Line helpers
kept strictly separate from scientific WGS-84 masking.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._optional import import_optional_dependency, try_import_optional

_VALID_LABELS: tuple[str, ...] = ("number", "abbrev", "name")
_VALID_RESOLUTIONS: tuple[str, ...] = ("110m", "50m", "10m")
_VALID_LABEL_MULTIPOLYGON: tuple[str, ...] = ("largest", "all")


def _validate_label(label: str) -> None:
    if label not in _VALID_LABELS:
        raise ValueError(f"label must be 'number', 'abbrev', or 'name'; got {label!r}")


def _validate_label_multipolygon(label_multipolygon: str) -> None:
    if label_multipolygon not in _VALID_LABEL_MULTIPOLYGON:
        raise ValueError(f"label_multipolygon must be 'largest' or 'all'; got {label_multipolygon!r}")


def _validate_resolution(resolution: str) -> None:
    if resolution not in _VALID_RESOLUTIONS:
        raise ValueError(f"resolution must be one of {_VALID_RESOLUTIONS}; got {resolution!r}")


def _resolve_tolerance(
    tolerance: str | float | None,
    ax_proj: Any,
    data_crs: Any,
) -> float | None:
    if tolerance is None:
        return None
    if isinstance(tolerance, str):
        if tolerance != "auto":
            raise ValueError(f"tolerance must be 'auto', a positive float, or None; got {tolerance!r}")
        if ax_proj is None or ax_proj == data_crs:
            return None
        return 1.0
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValueError(f"tolerance must be 'auto', a positive float, or None; got {tolerance!r}")
    tol_f = float(tolerance)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tolerance must be 'auto', a positive float, or None; got {tolerance!r}")
    return tol_f


def _densify_closed_ring(arr: np.ndarray, max_deg: float) -> np.ndarray:
    """Subdivide long segments of a closed ``(N, 2)`` ring so edges curve cleanly when projected."""
    if len(arr) < 2:
        return arr
    diffs = np.diff(arr, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    if not np.any(dists > max_deg):
        return arr

    out_x: list[float] = [float(arr[0, 0])]
    out_y: list[float] = [float(arr[0, 1])]
    for i in range(len(arr) - 1):
        x0, y0 = float(arr[i, 0]), float(arr[i, 1])
        x1, y1 = float(arr[i + 1, 0]), float(arr[i + 1, 1])
        dist = float(dists[i])
        if dist > max_deg:
            n_seg = min(int(math.ceil(dist / max_deg)), 512)
            dx = x1 - x0
            dy = y1 - y0
            for s in range(1, n_seg):
                t = s / n_seg
                out_x.append(x0 + t * dx)
                out_y.append(y0 + t * dy)
        out_x.append(x1)
        out_y.append(y1)
    return np.column_stack((out_x, out_y))


def _build_closed_segments(
    regions: Any,
    *,
    max_deg: float | None = None,
) -> tuple[list[np.ndarray], list[int]]:
    """Return closed ``(N, 2)`` ring arrays (fixing ``regionmask#317``) and owning region indices."""
    segments: list[np.ndarray] = []
    owners: list[int] = []
    for idx in range(len(regions)):
        parts = regions.prepared.ring_coords(idx)
        for part in parts:
            for lons, lats in part:
                if len(lons) < 2:
                    continue
                arr = np.column_stack((lons, lats)).astype(np.float64, copy=False)
                if not np.allclose(arr[0], arr[-1]):
                    arr = np.vstack((arr, arr[0:1]))
                if max_deg is not None:
                    arr = _densify_closed_ring(arr, max_deg)
                segments.append(arr)
                owners.append(idx)
    return segments, owners


def _ring_area_and_centroid_2d(verts: np.ndarray) -> tuple[float, float, float]:
    """Return ``(unsigned_area, cx, cy)`` for a closed 2D ring using pure NumPy."""
    signed_area = _ring_signed_area_2d(verts)
    abs_area = abs(signed_area)
    if abs_area > 1e-15:
        x = verts[:, 0]
        y = verts[:, 1]
        cross = x[:-1] * y[1:] - x[1:] * y[:-1]
        factor = 1.0 / (6.0 * signed_area)
        cx = float(np.sum((x[:-1] + x[1:]) * cross) * factor)
        cy = float(np.sum((y[:-1] + y[1:]) * cross) * factor)
        return abs_area, cx, cy
    pts = verts[:-1] if len(verts) > 1 and np.allclose(verts[0], verts[-1]) else verts
    return 0.0, float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))


def _part_area_and_centroid(
    part: Sequence[tuple[Sequence[float], Sequence[float]]],
) -> tuple[float, float, float] | None:
    """Compute net area and centroid of a polygon part (exterior minus interior holes)."""
    if not part:
        return None
    ext_lons, ext_lats = part[0]
    if len(ext_lons) < 2:
        return None
    ext = np.column_stack((ext_lons, ext_lats)).astype(np.float64, copy=False)
    if not np.allclose(ext[0], ext[-1]):
        ext = np.vstack((ext, ext[0:1]))
    ext_area, ext_cx, ext_cy = _ring_area_and_centroid_2d(ext)

    net_area = ext_area
    wx = ext_area * ext_cx
    wy = ext_area * ext_cy
    for hole_lons, hole_lats in part[1:]:
        if len(hole_lons) < 2:
            continue
        hole = np.column_stack((hole_lons, hole_lats)).astype(np.float64, copy=False)
        if not np.allclose(hole[0], hole[-1]):
            hole = np.vstack((hole, hole[0:1]))
        h_area, h_cx, h_cy = _ring_area_and_centroid_2d(hole)
        net_area -= h_area
        wx -= h_area * h_cx
        wy -= h_area * h_cy

    if net_area > 1e-15:
        return net_area, wx / net_area, wy / net_area
    return max(net_area, 0.0), ext_cx, ext_cy


def _region_label_points(
    regions: Any,
    idx: int,
    label_multipolygon: str,
) -> list[tuple[float, float]]:
    """Return ``(lon, lat)`` label anchor points for region *idx* without requiring Shapely."""
    parts = regions.prepared.ring_coords(idx)
    computed: list[tuple[float, float, float]] = []
    for part in parts:
        info = _part_area_and_centroid(part)
        if info is not None:
            computed.append(info)
    if not computed:
        cx, cy = regions.centroids[idx]
        return [(float(cx), float(cy))]
    if label_multipolygon == "all":
        return [(cx, cy) for _, cx, cy in computed]
    _, best_cx, best_cy = max(computed, key=lambda item: item[0])
    return [(best_cx, best_cy)]


def _normalize_line_kws(
    defaults: dict[str, Any],
    line_kws: dict[str, Any] | None,
) -> dict[str, Any]:
    lk = dict(defaults)
    if line_kws:
        kws_copy = dict(line_kws)
        if "color" in kws_copy:
            kws_copy["edgecolors"] = kws_copy.pop("color")
        if "linewidth" in kws_copy:
            kws_copy["linewidths"] = kws_copy.pop("linewidth")
        if "lw" in kws_copy:
            kws_copy["linewidths"] = kws_copy.pop("lw")
        lk.update(kws_copy)
    return lk


def _merge_feature_kws(
    defaults: dict[str, Any],
    user_kws: dict[str, Any] | None,
) -> dict[str, Any]:
    merged = dict(defaults)
    if user_kws:
        if "color" in user_kws:
            merged.pop("facecolor", None)
            merged.pop("edgecolor", None)
        merged.update(user_kws)
    return merged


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
    label_multipolygon: str = "largest",
) -> None:
    _validate_label(label)
    _validate_label_multipolygon(label_multipolygon)

    if label == "number":
        texts = [str(n) for n in regions.numbers]
    elif label == "abbrev":
        texts = list(regions.abbrevs)
    else:
        texts = list(regions.names)

    offsets = _resolve_label_offsets(regions, label, label_offset)
    kws = {"ha": "center", "va": "center", "fontsize": 8}
    if text_kws:
        kws.update(text_kws)
    if transform is not None:
        kws.setdefault("transform", transform)

    for idx, ((dx, dy), txt) in enumerate(zip(offsets, texts)):
        for cx, cy in _region_label_points(regions, idx, label_multipolygon):
            ax.text(cx + dx, cy + dy, txt, **kws)


def _check_unused_kws(
    add: bool,
    kws: dict[str, Any] | None,
    feature_name: str,
    kws_name: str,
) -> None:
    """Warn if keyword arguments are passed for a disabled plotting feature."""
    if kws is not None and not add:
        warnings.warn(
            f"'{kws_name}' are passed but '{feature_name}' is False.",
            RuntimeWarning,
            stacklevel=3,
        )


def _maybe_gca(
    *,
    plt: Any,
    ccrs: Any,
    projection: Any = None,
) -> Any:
    """Return active axes when *projection* is ``None`` and one exists; else create a global ``GeoAxes``."""
    if projection is None and plt.get_fignums():
        fig = plt.gcf()
        if fig.axes:
            return fig.gca()

    proj_crs = projection if projection is not None else ccrs.PlateCarree()
    _, ax = plt.subplots(subplot_kw={"projection": proj_crs})
    ax.set_global()
    return ax


def plot_regions_axes(
    regions: Any,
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
    """Plot closed region polygons on a Matplotlib Axes or Cartopy GeoAxes."""
    _validate_label(label)
    _validate_label_multipolygon(label_multipolygon)
    _resolve_tolerance(tolerance, None, None)
    _check_unused_kws(add_label, text_kws, "add_label", "text_kws")

    plt = import_optional_dependency("matplotlib.pyplot", feature="plot_regions_axes()", extra="plot")
    PolyCollection = import_optional_dependency(
        "matplotlib.collections", feature="plot_regions_axes()", extra="plot"
    ).PolyCollection

    if ax is None:
        ax = plt.gca()

    ax_proj = getattr(ax, "projection", None)
    data_crs = transform
    if data_crs is None and ax_proj is not None:
        ccrs = import_optional_dependency("cartopy.crs", feature="plot_regions_axes()", extra="plot")
        data_crs = ccrs.PlateCarree()

    lk = _normalize_line_kws(
        {"edgecolors": "0.2", "facecolors": "none", "linewidths": 0.9},
        line_kws,
    )
    if data_crs is not None:
        lk.setdefault("transform", data_crs)

    line_crs = lk.get("transform", data_crs)
    max_deg = _resolve_tolerance(tolerance, ax_proj, line_crs)
    segments, _ = _build_closed_segments(regions, max_deg=max_deg)

    pc = PolyCollection(segments, closed=True, **lk)
    ax.add_collection(pc)
    ax.autoscale_view()

    if add_label:
        _draw_labels(
            ax,
            regions,
            label=label,
            text_kws=text_kws,
            transform=line_crs,
            label_offset=label_offset,
            label_multipolygon=label_multipolygon,
        )
    return ax


def plot_regions_cartopy(
    regions: Any,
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
    """Plot closed region polygons on a Cartopy GeoAxes with ``regionmask`` API parity."""
    if projection is not None and proj is not None:
        raise ValueError("Cannot pass both 'projection' and deprecated 'proj' arguments.")
    if proj is not None:
        warnings.warn(
            "'proj' is deprecated and will be removed in a future version; use 'projection' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        projection = proj
    if ax is not None and projection is not None:
        raise ValueError("Cannot pass both 'ax' and 'projection'.")

    _validate_resolution(resolution)
    _validate_label(label)
    _validate_label_multipolygon(label_multipolygon)
    _resolve_tolerance(tolerance, None, None)
    _check_unused_kws(add_label, text_kws, "add_label", "text_kws")
    _check_unused_kws(add_coastlines, coastline_kws, "add_coastlines", "coastline_kws")
    _check_unused_kws(add_ocean, ocean_kws, "add_ocean", "ocean_kws")
    _check_unused_kws(add_land, land_kws, "add_land", "land_kws")

    ccrs = import_optional_dependency("cartopy.crs", feature="plot_regions_cartopy()", extra="plot")
    GeoAxes = import_optional_dependency(
        "cartopy.mpl.geoaxes", feature="plot_regions_cartopy()", extra="plot"
    ).GeoAxes
    plt = import_optional_dependency("matplotlib.pyplot", feature="plot_regions_cartopy()", extra="plot")
    PolyCollection = import_optional_dependency(
        "matplotlib.collections", feature="plot_regions_cartopy()", extra="plot"
    ).PolyCollection

    data_crs = transform if transform is not None else ccrs.PlateCarree()
    if ax is None:
        ax = _maybe_gca(plt=plt, ccrs=ccrs, projection=projection)

    if not isinstance(ax, GeoAxes):
        raise TypeError(
            "ax must be a cartopy GeoAxes; got "
            f"{type(ax).__name__}. Use 'plot_regions()' to plot on a plain matplotlib Axes."
        )

    lk = _normalize_line_kws(
        {
            "edgecolors": "0.15",
            "facecolors": "none",
            "linewidths": 0.9,
            "transform": data_crs,
        },
        line_kws,
    )
    line_crs = lk.get("transform", data_crs)
    max_deg = _resolve_tolerance(tolerance, getattr(ax, "projection", None), line_crs)

    if add_ocean or add_land:
        cfeature = import_optional_dependency(
            "cartopy.feature", feature="plot_regions_cartopy()", extra="plot"
        )

        if add_ocean:
            okws = _merge_feature_kws(
                {"edgecolor": "none", "facecolor": cfeature.COLORS["water"], "zorder": -1},
                ocean_kws,
            )
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "ocean", resolution, **okws))
        if add_land:
            lkws = _merge_feature_kws(
                {"edgecolor": "none", "facecolor": cfeature.COLORS["land"], "zorder": -1},
                land_kws,
            )
            ax.add_feature(cfeature.NaturalEarthFeature("physical", "land", resolution, **lkws))

    if add_coastlines:
        ckws: dict[str, Any] = {"linewidth": 0.6, "color": "0.5"}
        if coastline_kws:
            ckws.update(coastline_kws)
        ckws.setdefault("resolution", resolution)
        ax.coastlines(**ckws)

    segments, _ = _build_closed_segments(regions, max_deg=max_deg)
    pc = PolyCollection(segments, closed=True, **lk)
    ax.add_collection(pc)
    ax.autoscale_view()

    if add_label:
        _draw_labels(
            ax,
            regions,
            label=label,
            text_kws=text_kws,
            transform=line_crs,
            label_offset=label_offset,
            label_multipolygon=label_multipolygon,
        )
    return ax


def plot_3D_mask(mask_3D: Any, *, ax: Any = None, **kwargs: Any) -> Any:
    """Flatten and plot a 3D boolean mask."""
    from .core import flatten_3D_mask

    flat = flatten_3D_mask(mask_3D, dtype="float64")
    if hasattr(flat, "plot"):
        return flat.plot(ax=ax, **kwargs)
    flat_arr = np.asarray(flat)
    if flat_arr.ndim < 2:
        raise ValueError(
            f"plot_3D_mask requires a 2D spatial grid after flattening, got {flat_arr.ndim}D "
            f"array with shape {flat_arr.shape}. 1D unstructured or HEALPix NumPy masks cannot be "
            "plotted with imshow; pass an xarray.DataArray or plot the flattened mask manually."
        )
    plt = import_optional_dependency("matplotlib.pyplot", feature="plot_3D_mask()", extra="plot")

    if ax is None:
        _, ax = plt.subplots()
    return ax.imshow(flat_arr, origin="lower", **kwargs)


def _finite_float(value: Any, name: str) -> float:
    """Convert *value* to a finite float, rejecting booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number, not bool")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return fval


def _validate_four_floats(value: Any, name: str) -> tuple[float, float, float, float]:
    """Validate that *value* is a 4-element sequence of finite non-bool floats."""
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a 4-tuple of finite numbers, got {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.size != 4:
            raise ValueError(f"{name} must be a 4-tuple of finite numbers, got {value!r}")
        items: Sequence[Any] = tuple(value.tolist())
    elif isinstance(value, Sequence):
        if len(value) != 4:
            raise ValueError(f"{name} must be a 4-tuple of finite numbers, got {value!r}")
        items = value
    else:
        raise ValueError(f"{name} must be a 4-tuple of finite numbers, got {value!r}")
    return (
        _finite_float(items[0], f"{name}[0]"),
        _finite_float(items[1], f"{name}[1]"),
        _finite_float(items[2], f"{name}[2]"),
        _finite_float(items[3], f"{name}[3]"),
    )


def _freeze_bbox(bbox: Any) -> Any:
    """Return a frozen snapshot of *bbox* when supported, else *bbox* as-is."""
    frozen = getattr(bbox, "frozen", None)
    return frozen() if callable(frozen) else bbox


def _resolve_parent_position(parent: Any, renderer: Any = None) -> Any:
    """Resolve *parent*'s rendered position after locator and aspect adjustments."""
    locator = parent.get_axes_locator() if hasattr(parent, "get_axes_locator") else None
    pos = locator(parent, renderer) if (locator is not None and renderer is not None) else None
    apply_aspect = getattr(parent, "apply_aspect", None)
    if callable(apply_aspect):
        apply_aspect(pos)
    elif pos is not None:
        return _freeze_bbox(pos)
    try:
        resolved = parent.get_position(original=False)
    except TypeError:
        resolved = parent.get_position()
    return _freeze_bbox(resolved)


class _InsetAxesLocator:
    """Draw-time axes locator anchoring an inset axes inside its parent's rendered box."""

    def __init__(
        self,
        parent: Any,
        bounds: tuple[float, float, float, float],
        initial_bounds: tuple[float, float, float, float],
    ) -> None:
        self._parent = parent
        self._bounds = bounds
        self._initial_bounds = tuple(float(v) for v in initial_bounds)
        self._resolving = False

    def __call__(self, axes: Any, renderer: Any) -> Any:
        original = axes.get_position(original=True)
        if not np.allclose(original.bounds, self._initial_bounds, rtol=0.0, atol=1e-12):
            return original.frozen()
        if self._resolving:
            return axes.get_position(original=False).frozen()
        self._resolving = True
        try:
            from matplotlib.transforms import Bbox

            pos = _resolve_parent_position(self._parent, renderer)
            bx, by, bw, bh = self._bounds
            return Bbox.from_bounds(
                pos.x0 + bx * pos.width,
                pos.y0 + by * pos.height,
                bw * pos.width,
                bh * pos.height,
            )
        finally:
            self._resolving = False


def add_mini_axes(
    ax: Any,
    bounds: tuple[float, float, float, float] = (0.76, 0.03, 0.22, 0.28),
    *,
    extent: tuple[float, float, float, float] = (105.0, 123.0, 2.0, 24.0),
    projection: Any = None,
    frame_lw: float = 0.8,
) -> Any:
    """Add a South China Sea / regional inset axes inside *ax* (plotting-only helper)."""
    if not hasattr(ax, "get_position") or not hasattr(ax, "figure"):
        raise TypeError("ax must be a matplotlib.axes.Axes instance")
    fig = ax.figure
    if fig is None:
        raise ValueError("ax must be attached to a figure")

    bx, by, bw, bh = _validate_four_floats(bounds, "bounds")
    if bw <= 0.0 or bh <= 0.0:
        raise ValueError(f"bounds width and height must be positive, got ({bw!r}, {bh!r})")

    xmin, xmax, ymin, ymax = _validate_four_floats(extent, "extent")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"extent must satisfy xmin < xmax and ymin < ymax, got {(xmin, xmax, ymin, ymax)!r}")

    lw = _finite_float(frame_lw, "frame_lw")
    if lw < 0.0:
        raise ValueError(f"frame_lw must be non-negative, got {frame_lw!r}")

    pos = _resolve_parent_position(ax)
    rect = [
        pos.x0 + bx * pos.width,
        pos.y0 + by * pos.height,
        bw * pos.width,
        bh * pos.height,
    ]
    if projection is None and hasattr(ax, "projection"):
        projection = ax.projection

    if projection is not None:
        ccrs = import_optional_dependency("cartopy.crs", feature="add_mini_axes()", extra="plot")

        mini = fig.add_axes(rect, projection=projection)
        mini.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
    else:
        mini = fig.add_axes(rect)
        mini.set_xlim(xmin, xmax)
        mini.set_ylim(ymin, ymax)

    mini.set_axes_locator(
        _InsetAxesLocator(
            ax,
            (bx, by, bw, bh),
            initial_bounds=mini.get_position(original=True).bounds,
        )
    )
    apply_aspect = getattr(mini, "apply_aspect", None)
    if callable(apply_aspect):
        apply_aspect()

    mini.set_xticks([])
    mini.set_yticks([])
    for spine in mini.spines.values():
        spine.set_linewidth(lw)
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
    LineCollection = import_optional_dependency(
        "matplotlib.collections", feature="add_nine_dash_line()", extra="plot"
    ).LineCollection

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
        ccrs = import_optional_dependency("cartopy.crs", feature="add_nine_dash_line()", extra="plot")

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
    Path = import_optional_dependency("matplotlib.path", feature="clip_by_region()", extra="plot").Path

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
        raise TypeError(f"region must be a Regions or _OneRegion instance; got {type(region).__name__}")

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


def _orient_projected_geometry(geom: Any) -> Any:
    """Ensure Shapely polygons use canonical CCW exterior / CW hole winding."""
    shapely_geom = import_optional_dependency("shapely.geometry", feature="clip_by_region()", extra="plot")
    shapely_poly = import_optional_dependency(
        "shapely.geometry.polygon", feature="clip_by_region()", extra="plot"
    )
    GeometryCollection = shapely_geom.GeometryCollection
    MultiPolygon = shapely_geom.MultiPolygon
    Polygon = shapely_geom.Polygon
    orient = shapely_poly.orient

    if isinstance(geom, Polygon):
        return orient(geom, sign=1.0)
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([orient(poly, sign=1.0) for poly in geom.geoms if not poly.is_empty])
    if isinstance(geom, GeometryCollection):
        return GeometryCollection(
            [_orient_projected_geometry(part) for part in geom.geoms if not part.is_empty]
        )
    return geom


def _build_projected_clip_path(region: Any, proj: Any, src_crs: Any) -> Any:
    """Project *region* polygons onto Cartopy *proj* and cache the resulting Matplotlib ``Path``."""
    Path = import_optional_dependency("matplotlib.path", feature="clip_by_region()", extra="plot").Path

    cartopy_path = try_import_optional("cartopy.mpl.path")
    if cartopy_path is not None and hasattr(cartopy_path, "shapely_to_path"):
        _to_path = cartopy_path.shapely_to_path
    else:  # pragma: no cover
        _geos_to_path = import_optional_dependency(
            "cartopy.mpl.patch", feature="clip_by_region()", extra="plot"
        ).geos_to_path

        def _to_path(geom: Any) -> Any:
            paths = _geos_to_path(geom)
            return (
                Path.make_compound_path(*paths)
                if paths
                else Path(np.zeros((0, 2)), np.zeros(0, dtype=Path.code_type))
            )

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

    MultiPolygon = import_optional_dependency(
        "shapely.geometry", feature="clip_by_region()", extra="plot"
    ).MultiPolygon
    unary_union = import_optional_dependency(
        "shapely.ops", feature="clip_by_region()", extra="plot"
    ).unary_union

    if idx_key is not None and hasattr(cache_owner, "polygons"):
        geoms = [cache_owner.polygons[idx_key]]
    elif hasattr(region, "polygons"):
        geoms = list(region.polygons)
    else:
        raise TypeError(f"region must be a Regions or _OneRegion instance; got {type(region).__name__}")

    combined = geoms[0] if len(geoms) == 1 else unary_union(geoms)
    if isinstance(combined, MultiPolygon) or hasattr(proj, "project_geometry"):
        projected = proj.project_geometry(combined, src_crs)
    else:  # pragma: no cover
        projected = combined

    if projected is None or getattr(projected, "is_empty", False):
        path = Path(np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=Path.code_type))
    else:
        oriented = _orient_projected_geometry(projected)
        if getattr(oriented, "is_empty", False):
            path = Path(np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=Path.code_type))
        else:
            path = _to_path(oriented)

    if hasattr(cache_owner, "_clip_path_cache"):
        if cache is None:
            cache = {}
            cache_owner._clip_path_cache = cache
        cache[cache_key] = path
    return path


def _invert_clip_path(path: Any, outer_bounds: tuple[float, float, float, float]) -> Any:
    """Invert a CCW-exterior / CW-hole compound ``Path`` inside *outer_bounds*.

    Prepends a CCW outer rectangle and appends every closed subpath with its
    vertex ring reversed so Matplotlib's nonzero winding rule clips the region
    interior and keeps the surrounding domain with identical float64 coastlines.
    """
    Path = import_optional_dependency("matplotlib.path", feature="clip_by_region()", extra="plot").Path

    xmin, ymin, xmax, ymax = (float(v) for v in outer_bounds)
    if not (np.isfinite(xmin) and np.isfinite(ymin) and np.isfinite(xmax) and np.isfinite(ymax)):
        raise ValueError(f"outer_bounds must be finite, got {outer_bounds!r}")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"outer_bounds must satisfy xmin < xmax and ymin < ymax, got {outer_bounds!r}")

    outer_verts = np.array(
        [
            [xmin, ymin],
            [xmax, ymin],
            [xmax, ymax],
            [xmin, ymax],
            [xmin, ymin],
        ],
        dtype=np.float64,
    )
    outer_codes = np.array(
        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY],
        dtype=Path.code_type,
    )
    verts_list: list[np.ndarray] = [outer_verts]
    codes_list: list[np.ndarray] = [outer_codes]

    verts = np.asarray(path.vertices, dtype=np.float64)
    codes = path.codes
    if len(verts) > 0:
        if codes is None:
            if len(verts) >= 4 and np.allclose(verts[0], verts[-1]):
                rev_verts = np.ascontiguousarray(verts[::-1], dtype=np.float64)
                rev_codes = np.full(len(rev_verts), Path.LINETO, dtype=Path.code_type)
                rev_codes[0] = Path.MOVETO
                rev_codes[-1] = Path.CLOSEPOLY
                verts_list.append(rev_verts)
                codes_list.append(rev_codes)
        else:
            codes_arr = np.asarray(codes, dtype=Path.code_type)
            moveto_idx = np.flatnonzero(codes_arr == Path.MOVETO)
            for pos, start in enumerate(moveto_idx):
                end = int(moveto_idx[pos + 1]) if pos + 1 < len(moveto_idx) else len(verts)
                sub_verts = verts[int(start) : end]
                sub_codes = codes_arr[int(start) : end]
                while len(sub_codes) > 0 and sub_codes[-1] == Path.STOP:
                    sub_verts = sub_verts[:-1]
                    sub_codes = sub_codes[:-1]
                if len(sub_codes) < 3 or sub_codes[-1] != Path.CLOSEPOLY:
                    continue
                if len(sub_verts) >= 4 and np.array_equal(sub_verts[0], sub_verts[-1]):
                    rev_verts = np.ascontiguousarray(sub_verts[::-1], dtype=np.float64)
                else:
                    ring = sub_verts[:-1]
                    if len(ring) >= 2 and np.allclose(ring[0], ring[-1]):
                        ring = ring[:-1]
                    if len(ring) < 3:
                        continue
                    rev_core = ring[::-1]
                    rev_verts = np.vstack((rev_core, rev_core[0:1])).astype(np.float64, copy=False)
                rev_codes = np.full(len(rev_verts), Path.LINETO, dtype=Path.code_type)
                rev_codes[0] = Path.MOVETO
                rev_codes[-1] = Path.CLOSEPOLY
                verts_list.append(rev_verts)
                codes_list.append(rev_codes)

    return Path(np.vstack(verts_list), np.concatenate(codes_list))


def _expand_bounds(
    xmin: float, ymin: float, xmax: float, ymax: float, frac: float = 0.10
) -> tuple[float, float, float, float]:
    dx = xmax - xmin
    dy = ymax - ymin
    pad_x = frac * dx if dx > 0.0 else 1.0
    pad_y = frac * dy if dy > 0.0 else 1.0
    return (xmin - pad_x, ymin - pad_y, xmax + pad_x, ymax + pad_y)


def _merge_path_extents(
    path: Any,
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> tuple[float, float, float, float]:
    verts = np.asarray(path.vertices, dtype=np.float64)
    if verts.size == 0:
        return (xmin, ymin, xmax, ymax)
    finite_mask = np.all(np.isfinite(verts), axis=1)
    if not np.any(finite_mask):
        return (xmin, ymin, xmax, ymax)
    fv = verts[finite_mask]
    vx0, vy0 = np.min(fv, axis=0)
    vx1, vy1 = np.max(fv, axis=0)
    return (min(xmin, float(vx0)), min(ymin, float(vy0)), max(xmax, float(vx1)), max(ymax, float(vy1)))


def _compute_inverted_outer_bounds(
    ax: Any,
    clip_path: Any,
    *,
    is_geo_projected: bool,
    include_ax_limits: bool,
) -> tuple[float, float, float, float]:
    if is_geo_projected:
        px0, px1 = sorted(float(v) for v in ax.projection.x_limits)
        py0, py1 = sorted(float(v) for v in ax.projection.y_limits)
        if not (np.isfinite(px0) and np.isfinite(px1) and np.isfinite(py0) and np.isfinite(py1)):
            px0, px1, py0, py1 = -1e7, 1e7, -1e7, 1e7
        xmin, ymin, xmax, ymax = _expand_bounds(px0, py0, px1, py1, 0.10)
        if include_ax_limits:
            ax_x0, ax_x1 = sorted(float(v) for v in ax.get_xlim())
            ax_y0, ax_y1 = sorted(float(v) for v in ax.get_ylim())
            if np.isfinite(ax_x0) and np.isfinite(ax_x1):
                xmin = min(xmin, ax_x0)
                xmax = max(xmax, ax_x1)
            if np.isfinite(ax_y0) and np.isfinite(ax_y1):
                ymin = min(ymin, ax_y0)
                ymax = max(ymax, ax_y1)
        mx0, my0, mx1, my1 = _merge_path_extents(clip_path, xmin, ymin, xmax, ymax)
        if mx0 < xmin or mx1 > xmax or my0 < ymin or my1 > ymax:
            return _expand_bounds(mx0, my0, mx1, my1, 0.10)
        return (mx0, my0, mx1, my1)

    xmin, ymin, xmax, ymax = -720.0, -180.0, 720.0, 180.0
    if include_ax_limits:
        ax_x0, ax_x1 = sorted(float(v) for v in ax.get_xlim())
        ax_y0, ax_y1 = sorted(float(v) for v in ax.get_ylim())
        if np.isfinite(ax_x0) and np.isfinite(ax_x1):
            xmin = min(xmin, ax_x0)
            xmax = max(xmax, ax_x1)
        if np.isfinite(ax_y0) and np.isfinite(ax_y1):
            ymin = min(ymin, ax_y0)
            ymax = max(ymax, ax_y1)
    mx0, my0, mx1, my1 = _merge_path_extents(clip_path, xmin, ymin, xmax, ymax)
    return _expand_bounds(mx0, my0, mx1, my1, 0.10)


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


def clip_by_region(
    artist: Any,
    region: Any,
    *,
    transform: Any = None,
    invert: bool = False,
) -> Any:
    """Clip a Matplotlib/Cartopy artist (``contourf``, ``pcolormesh``, ``imshow``, ``quiver``, ``scatter``, collections) to *region*.

    Set ``invert=True`` to clip *outside* *region* (e.g., masking land over ocean
    fields or ocean over land fields) with zero-gap complementary coastlines.
    Uses lazy imports for Matplotlib/Cartopy and caches constructed ``Path`` geometries.
    """
    targets = _iter_clippable_targets(artist)
    if not targets:
        return artist

    ax = getattr(targets[0], "axes", None)
    if ax is None:
        raise ValueError("artist must be attached to a Matplotlib Axes or Cartopy GeoAxes")

    if hasattr(ax, "projection"):
        ccrs = import_optional_dependency("cartopy.crs", feature="clip_by_region()", extra="plot")

        if transform is None or isinstance(transform, ccrs.CRS):
            src_crs = transform if transform is not None else ccrs.PlateCarree()
            clip_path = _build_projected_clip_path(region, ax.projection, src_crs)
            clip_transform = ax.transData
            is_geo_projected = True
            include_ax_limits = True
        else:
            clip_path = _build_region_clip_path(region)
            clip_transform = transform
            is_geo_projected = False
            include_ax_limits = transform is ax.transData
    else:
        clip_path = _build_region_clip_path(region)
        clip_transform = transform if transform is not None else ax.transData
        is_geo_projected = False
        include_ax_limits = transform is None or transform is ax.transData

    if invert:
        outer_bounds = _compute_inverted_outer_bounds(
            ax,
            clip_path,
            is_geo_projected=is_geo_projected,
            include_ax_limits=include_ax_limits,
        )
        clip_path = _invert_clip_path(clip_path, outer_bounds)

    for target in targets:
        if hasattr(target, "set_clip_on"):
            target.set_clip_on(True)
        target.set_clip_path(clip_path, transform=clip_transform)
    return artist


def _try_import_xarray_lazy() -> Any | None:
    return try_import_optional("xarray")


def _normalize_halo_array(raw: Any) -> tuple[np.ndarray, bool]:
    """Convert numeric ndarray/MaskedArray to C-contiguous ``float32`` or ``float64``."""
    is_masked = isinstance(raw, np.ma.MaskedArray)
    if is_masked:
        dt = raw.dtype
    else:
        raw = np.asarray(raw)
        dt = raw.dtype

    if dt == np.float32:
        is_f32 = True
        target_dtype: Any = np.float32
        nan_fill: Any = np.float32(np.nan)
    elif np.issubdtype(dt, np.floating) or np.issubdtype(dt, np.integer):
        is_f32 = False
        target_dtype = np.float64
        nan_fill = np.nan
    else:
        raise TypeError(f"fill_coastal_halo requires a real numeric dtype (float or int), got {dt}")

    if is_masked:
        if np.ma.is_masked(raw) and np.any(np.ma.getmaskarray(raw)):
            arr = np.ma.filled(raw.astype(target_dtype, copy=False), nan_fill)
        else:
            arr = np.asarray(np.ma.getdata(raw), dtype=target_dtype)
    else:
        arr = np.asarray(raw, dtype=target_dtype)

    return np.ascontiguousarray(arr, dtype=target_dtype), is_f32


def _run_coastal_halo_kernel(
    arr: np.ndarray,
    *,
    is_f32: bool,
    iterations: int,
    wrap_lon: bool,
    connectivity: int,
    parallel: bool,
) -> np.ndarray:
    from ._regionmaskx_rs import fill_coastal_halo_f32, fill_coastal_halo_f64

    if is_f32:
        return np.asarray(
            fill_coastal_halo_f32(arr, iterations, wrap_lon, connectivity, parallel),
            dtype=np.float32,
        )
    return np.asarray(
        fill_coastal_halo_f64(arr, iterations, wrap_lon, connectivity, parallel),
        dtype=np.float64,
    )


def _infer_wrap_lon_from_coord(lon_obj: Any) -> bool:
    if lon_obj is None or getattr(lon_obj, "ndim", 0) != 1:
        return False
    vals = np.asarray(lon_obj.values, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size < 2:
        return False
    units = str(getattr(lon_obj, "attrs", {}).get("units", "")).lower()
    if "radian" in units:
        finite = np.rad2deg(finite)
    return float(np.max(finite) - np.min(finite)) >= 350.0


def _extract_spatial_dims_from_pair(lon_obj: Any, lat_obj: Any) -> tuple[str, str]:
    lat_ndim = getattr(lat_obj, "ndim", 0)
    lon_ndim = getattr(lon_obj, "ndim", 0)
    if lat_ndim == 1 and lon_ndim == 1:
        lat_dim = str(lat_obj.dims[0])
        lon_dim = str(lon_obj.dims[0])
    elif lat_ndim == 2 and lon_ndim == 2 and set(lat_obj.dims) == set(lon_obj.dims):
        lat_dim = str(lat_obj.dims[0])
        lon_dim = str(lat_obj.dims[1])
    else:
        raise ValueError(
            "Cannot infer 2D (lat, lon) dimensions from coordinates with dims "
            f"{getattr(lat_obj, 'dims', None)!r} and {getattr(lon_obj, 'dims', None)!r}"
        )
    if lat_dim == lon_dim:
        raise ValueError(f"fill_coastal_halo requires distinct 2D spatial dimensions, got {lat_dim!r}")
    return (lat_dim, lon_dim)


def _fill_coastal_halo_dataarray(
    da: Any,
    *,
    iterations: int,
    wrap_lon: bool | None,
    connectivity: int,
    dims: tuple[str, str] | None,
    parallel: bool,
    xr: Any,
    ds_hint: Any = None,
) -> Any:
    from .coords import detect_coord_pair, is_dask_collection

    if da.ndim < 2:
        raise ValueError(f"fill_coastal_halo requires at least 2 dimensions, got ndim={da.ndim}")

    lon_coord_obj: Any = None
    if dims is not None:
        lat_dim, lon_dim = dims
        if lat_dim not in da.dims or lon_dim not in da.dims:
            raise ValueError(f"dims {dims!r} not found in DataArray dims {tuple(da.dims)!r}")
        if wrap_lon is None:
            if lon_dim in da.coords and getattr(da.coords[lon_dim], "ndim", 0) == 1:
                lon_coord_obj = da.coords[lon_dim]
            else:
                try:
                    cand_lon, _ = detect_coord_pair(da)
                    if cand_lon.ndim == 1 and str(cand_lon.dims[0]) == lon_dim:
                        lon_coord_obj = cand_lon
                except KeyError:
                    pass
                if lon_coord_obj is None and ds_hint is not None:
                    if lon_dim in ds_hint.coords:
                        lon_coord_obj = ds_hint.coords[lon_dim]
                    elif lon_dim in getattr(ds_hint, "data_vars", {}):
                        lon_coord_obj = ds_hint.data_vars[lon_dim]
    else:
        try:
            lon_obj, lat_obj = detect_coord_pair(da)
        except KeyError:
            if ds_hint is None:
                raise
            lon_obj, lat_obj = detect_coord_pair(ds_hint)
        lat_dim, lon_dim = _extract_spatial_dims_from_pair(lon_obj, lat_obj)
        if lat_dim not in da.dims or lon_dim not in da.dims:
            raise ValueError(
                f"Detected spatial dims {(lat_dim, lon_dim)!r} not found in DataArray dims {tuple(da.dims)!r}"
            )
        lon_coord_obj = lon_obj

    effective_wrap_lon = _infer_wrap_lon_from_coord(lon_coord_obj) if wrap_lon is None else wrap_lon

    orig_dims = tuple(da.dims)
    leading_dims = tuple(d for d in orig_dims if d not in (lat_dim, lon_dim))
    target_dims = (*leading_dims, lat_dim, lon_dim)
    work_da = da.transpose(*target_dims) if target_dims != orig_dims else da

    raw = work_da.compute().data if is_dask_collection(work_da) else work_da.data
    arr, is_f32 = _normalize_halo_array(raw)
    filled = _run_coastal_halo_kernel(
        arr,
        is_f32=is_f32,
        iterations=iterations,
        wrap_lon=effective_wrap_lon,
        connectivity=connectivity,
        parallel=parallel,
    )

    out = xr.DataArray(
        filled,
        dims=target_dims,
        coords=work_da.coords,
        attrs=dict(da.attrs),
        name=da.name,
    )
    if target_dims != orig_dims:
        out = out.transpose(*orig_dims)
    return out


def _fill_coastal_halo_dataset(
    ds: Any,
    *,
    iterations: int,
    wrap_lon: bool | None,
    connectivity: int,
    dims: tuple[str, str] | None,
    parallel: bool,
) -> Any:
    from .coords import detect_coord_pair

    xr = import_optional_dependency("xarray", feature="fill_coastal_halo() on xarray.Dataset objects")

    if not ds.data_vars:
        return xr.Dataset({}, coords=ds.coords, attrs=dict(ds.attrs))

    if dims is not None:
        lat_dim, lon_dim = dims
        if lat_dim not in ds.dims or lon_dim not in ds.dims:
            raise ValueError(f"dims {dims!r} not found in Dataset dims {dict(ds.dims)!r}")

    ds_coord_dims: tuple[str, str] | None = None
    if dims is None:
        try:
            ds_lon, ds_lat = detect_coord_pair(ds)
        except KeyError:
            ds_coord_dims = None
        else:
            try:
                ds_coord_dims = _extract_spatial_dims_from_pair(ds_lon, ds_lat)
            except ValueError:
                ds_coord_dims = None

    out_vars: dict[Any, Any] = {}
    processed_any = False
    has_2d_var = False

    for vname, da in ds.data_vars.items():
        if da.ndim < 2:
            out_vars[vname] = da
            continue
        has_2d_var = True
        if dims is not None:
            if dims[0] not in da.dims or dims[1] not in da.dims:
                out_vars[vname] = da
                continue
            out_vars[vname] = _fill_coastal_halo_dataarray(
                da,
                iterations=iterations,
                wrap_lon=wrap_lon,
                connectivity=connectivity,
                dims=dims,
                parallel=parallel,
                xr=xr,
                ds_hint=ds,
            )
            processed_any = True
        else:
            var_dims: tuple[str, str] | None = None
            explicit_hint: tuple[str, str] | None = None
            try:
                v_lon, v_lat = detect_coord_pair(da)
            except KeyError:
                v_lon, v_lat = None, None
            if v_lon is not None and v_lat is not None:
                try:
                    var_dims = _extract_spatial_dims_from_pair(v_lon, v_lat)
                except ValueError:
                    var_dims = None
            if var_dims is None:
                if ds_coord_dims is not None and ds_coord_dims[0] in da.dims and ds_coord_dims[1] in da.dims:
                    var_dims = ds_coord_dims
                    explicit_hint = ds_coord_dims

            if var_dims is None or var_dims[0] not in da.dims or var_dims[1] not in da.dims:
                out_vars[vname] = da
                continue

            out_vars[vname] = _fill_coastal_halo_dataarray(
                da,
                iterations=iterations,
                wrap_lon=wrap_lon,
                connectivity=connectivity,
                dims=explicit_hint,
                parallel=parallel,
                xr=xr,
                ds_hint=ds,
            )
            processed_any = True

    if dims is None and has_2d_var and not processed_any and ds_coord_dims is None:
        detect_coord_pair(ds)

    return xr.Dataset(out_vars, coords=ds.coords, attrs=dict(ds.attrs))


def fill_coastal_halo(
    data: Any,
    *,
    iterations: int = 2,
    wrap_lon: bool | None = None,
    connectivity: int = 8,
    dims: tuple[str, str] | None = None,
) -> Any:
    """Extrapolate finite coastal grid values outward into ``NaN`` / masked cells.

    Applies ``iterations`` passes of 4- or 8-connected inverse-distance neighbor
    averaging across the trailing ``(lat, lon)`` axes via the Rust halo kernel,
    eliminating white coastal slivers when pairing masked ocean/land fields with
    vector coastline clipping (:func:`clip_by_region`).
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)):
        raise TypeError(f"iterations must be an integer >= 0, got {type(iterations).__name__}")
    n_iters = int(iterations)
    if n_iters < 0:
        raise ValueError(f"iterations must be >= 0, got {n_iters}")

    if isinstance(connectivity, bool) or not isinstance(connectivity, (int, np.integer)):
        raise TypeError(f"connectivity must be 4 or 8, got {type(connectivity).__name__}")
    conn = int(connectivity)
    if conn not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {conn}")

    if wrap_lon is not None and not isinstance(wrap_lon, (bool, np.bool_)):
        raise TypeError(f"wrap_lon must be a bool or None, got {type(wrap_lon).__name__}")
    wrap_opt: bool | None = None if wrap_lon is None else bool(wrap_lon)

    dims_pair: tuple[str, str] | None = None
    if dims is not None:
        if (
            isinstance(dims, (str, bytes))
            or not isinstance(dims, Sequence)
            or len(dims) != 2
            or not isinstance(dims[0], str)
            or not isinstance(dims[1], str)
            or not dims[0]
            or not dims[1]
        ):
            raise ValueError(f"dims must be a (lat_dim, lon_dim) pair of strings, got {dims!r}")
        if dims[0] == dims[1]:
            raise ValueError(f"dims must name two distinct dimensions, got {dims!r}")
        dims_pair = (dims[0], dims[1])

    from .coords import is_xarray_object
    from .options import get_options

    parallel = bool(get_options().get("parallel", True))

    if is_xarray_object(data):
        if hasattr(data, "data_vars"):
            return _fill_coastal_halo_dataset(
                data,
                iterations=n_iters,
                wrap_lon=wrap_opt,
                connectivity=conn,
                dims=dims_pair,
                parallel=parallel,
            )
        xr = import_optional_dependency("xarray", feature="fill_coastal_halo() on xarray.DataArray objects")
        return _fill_coastal_halo_dataarray(
            data,
            iterations=n_iters,
            wrap_lon=wrap_opt,
            connectivity=conn,
            dims=dims_pair,
            parallel=parallel,
            xr=xr,
        )

    is_masked = isinstance(data, np.ma.MaskedArray)
    arr, is_f32 = _normalize_halo_array(data)
    if arr.ndim < 2:
        raise ValueError(f"fill_coastal_halo requires at least 2 dimensions, got ndim={arr.ndim}")

    filled = _run_coastal_halo_kernel(
        arr,
        is_f32=is_f32,
        iterations=n_iters,
        wrap_lon=False if wrap_opt is None else wrap_opt,
        connectivity=conn,
        parallel=parallel,
    )
    if is_masked:
        return np.ma.masked_invalid(filled)
    return filled
