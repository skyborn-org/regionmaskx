"""Opt-in ``.rmx`` xarray accessor for ``DataArray`` and ``Dataset`` objects.

Importing this module (``import regionmaskx.xarray``) registers the ``.rmx``
accessor on ``xarray.DataArray`` and ``xarray.Dataset`` without affecting
``import regionmaskx``'s strict lazy-import contract.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

__all__ = ["RmxAccessor", "register_xarray_accessor"]


class RmxAccessor:
    """Fluent ``.rmx`` xarray accessor delegating to ``Regions`` / ``_OneRegion`` and halo helpers."""

    __slots__ = ("_obj",)

    def __init__(self, xarray_obj: Any) -> None:
        self._obj = xarray_obj

    def mask(self, regions: Any, **kwargs: Any) -> Any:
        """Create a 2D region mask aligned with this xarray object."""
        return regions.mask(self._obj, **kwargs)

    def mask_3D(self, regions: Any, **kwargs: Any) -> Any:
        """Create a 3D boolean (or sparse/bitpacked) region mask aligned with this xarray object."""
        return regions.mask_3D(self._obj, **kwargs)

    def mask_3D_frac(self, regions: Any, **kwargs: Any) -> Any:
        """Compute exact analytical fractional overlap aligned with this xarray object."""
        return regions.mask_3D_frac(self._obj, **kwargs)

    def compile_reducer(self, regions: Any, **kwargs: Any) -> Any:
        """Compile a reusable :class:`~regionmaskx.ReductionPlan` for this object's spatial grid."""
        return regions.compile_reducer(self._obj, **kwargs)

    def groupby(self, regions: Any, **kwargs: Any) -> Any:
        """Return a fused :class:`~regionmaskx.RegionGroupBy` view for this xarray object."""
        return regions.groupby(self._obj, **kwargs)

    def regional_mean(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe weighted regional mean."""
        return regions.regional_mean(self._obj, **kwargs)

    def regional_sum(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe weighted regional sum."""
        return regions.regional_sum(self._obj, **kwargs)

    def regional_count(self, regions: Any, **kwargs: Any) -> Any:
        """Count valid (non-NaN) grid cells per region."""
        return regions.regional_count(self._obj, **kwargs)

    def regional_std(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional standard deviation."""
        return regions.regional_std(self._obj, **kwargs)

    def regional_var(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional variance."""
        return regions.regional_var(self._obj, **kwargs)

    def regional_min(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional minimum."""
        return regions.regional_min(self._obj, **kwargs)

    def regional_max(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional maximum."""
        return regions.regional_max(self._obj, **kwargs)

    def regional_quantile(self, regions: Any, q: float = 0.5, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional quantile in ``[0.0, 1.0]``."""
        return regions.regional_quantile(self._obj, q=q, **kwargs)

    def regional_skew(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional skewness."""
        return regions.regional_skew(self._obj, **kwargs)

    def regional_kurtosis(self, regions: Any, **kwargs: Any) -> Any:
        """Compute fused NaN-safe regional excess kurtosis."""
        return regions.regional_kurtosis(self._obj, **kwargs)

    def regional_argmin(self, regions: Any, **kwargs: Any) -> Any:
        """Compute per-region minimum value and spatial location coordinates."""
        return regions.regional_argmin(self._obj, **kwargs)

    def regional_argmax(self, regions: Any, **kwargs: Any) -> Any:
        """Compute per-region maximum value and spatial location coordinates."""
        return regions.regional_argmax(self._obj, **kwargs)

    def regional_area_km2(self, regions: Any, **kwargs: Any) -> Any:
        """Compute exact spherical region area in square kilometers on this grid."""
        return regions.regional_area_km2(self._obj, **kwargs)

    def regional_stats(
        self,
        regions: Any,
        stats: Sequence[str | tuple[str, float | int]] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Compute multiple fused statistics in a single spatial pass."""
        if stats is not None:
            kwargs["stats"] = stats
        return regions.regional_stats(self._obj, **kwargs)

    def regional_value_counts(self, regions: Any, **kwargs: Any) -> Any:
        """Compute area/weight-aggregated categorical class counts per region."""
        return regions.regional_value_counts(self._obj, **kwargs)

    def regional_majority(self, regions: Any, **kwargs: Any) -> Any:
        """Compute area/weight-weighted dominant categorical class per region."""
        return regions.regional_majority(self._obj, **kwargs)

    mean = regional_mean
    sum = regional_sum
    count = regional_count
    std = regional_std
    var = regional_var
    min = regional_min
    max = regional_max
    quantile = regional_quantile
    skew = regional_skew
    kurtosis = regional_kurtosis
    argmin = regional_argmin
    argmax = regional_argmax
    area_km2 = regional_area_km2
    stats = regional_stats
    value_counts = regional_value_counts
    majority = regional_majority

    def fill_coastal_halo(self, **kwargs: Any) -> Any:
        """Fill coastal boundary NaN halo cells using nearest-valid neighbor expansion."""
        from .plot import fill_coastal_halo as _fill_coastal_halo

        return _fill_coastal_halo(self._obj, **kwargs)

    def __repr__(self) -> str:
        return f"<regionmaskx.xarray.RmxAccessor for {type(self._obj).__name__}>"


def register_xarray_accessor(*, force: bool = False) -> None:
    """Register the ``.rmx`` accessor on ``xarray.DataArray`` and ``xarray.Dataset``.

    Registration is idempotent when ``force=False``. Calling
    ``import regionmaskx.xarray`` invokes this function automatically; bare
    ``import regionmaskx`` never imports ``xarray``.
    """
    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "xarray is required to register the '.rmx' accessor. "
            "Install it with `pip install 'regionmaskx[xarray]'`."
        ) from exc

    targets = (
        (xr.DataArray, xr.register_dataarray_accessor),
        (xr.Dataset, xr.register_dataset_accessor),
    )
    for cls, register_fn in targets:
        existing = getattr(cls, "rmx", None)
        existing_acc = getattr(existing, "_accessor", existing)
        if not force and existing_acc is RmxAccessor:
            continue
        if existing is not None:
            is_reload = (
                existing_acc is not None
                and getattr(existing_acc, "__module__", None) == __name__
                and getattr(existing_acc, "__qualname__", None) == RmxAccessor.__qualname__
            )
            if force or is_reload:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    register_fn("rmx")(RmxAccessor)
                continue
        register_fn("rmx")(RmxAccessor)


register_xarray_accessor()
