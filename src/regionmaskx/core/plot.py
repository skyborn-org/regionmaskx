"""Lazy compatibility shim mirroring ``regionmask.core.plot`` without importing Matplotlib eagerly."""

# ruff: noqa: F822

from __future__ import annotations

from typing import Any

__all__ = [
    "plot_regions_axes",
    "plot_regions_cartopy",
    "plot_3D_mask",
    "add_mini_axes",
    "add_nine_dash_line",
    "clip_by_region",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from .. import plot as _plot

        return getattr(_plot, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(__all__)
