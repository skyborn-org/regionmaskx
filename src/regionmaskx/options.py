"""Global runtime configuration options for regionmaskx."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import warnings

_OPTIONS: dict[str, Any] = {
    "display_max_rows": 10,
    "cache_dir": None,
    "data_dir": None,
    "mask_dtype": "int16",
    "mask_2d_name": "mask",
    "parallel": True,
}
_DATA_DIR_EXPLICIT = False

_VALID_MASK_DTYPES = frozenset({"int16", "int32", "float64", "auto"})


def _validate_option(key: str, value: Any) -> Any:
    if key == "display_max_rows":
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"display_max_rows must be an integer >= 1, got {value!r}")
        return value
    if key in ("cache_dir", "data_dir"):
        if value is None:
            return None
        return str(Path(value))
    if key == "mask_dtype":
        if value not in _VALID_MASK_DTYPES:
            raise ValueError(f"mask_dtype must be one of {sorted(_VALID_MASK_DTYPES)}, got {value!r}")
        return value
    if key == "mask_2d_name":
        if not isinstance(value, str) or not value:
            raise ValueError(f"mask_2d_name must be a non-empty string, got {value!r}")
        return value
    if key == "parallel":
        if not isinstance(value, bool):
            raise ValueError(f"parallel must be a bool, got {value!r}")
        return value
    raise KeyError(f"unknown regionmaskx option {key!r}; valid options: {sorted(_OPTIONS)}")


def get_options() -> dict[str, Any]:
    """Return a copy of the current global regionmaskx options."""
    out = dict(_OPTIONS)
    if not _DATA_DIR_EXPLICIT:
        out["data_dir"] = os.environ.get("REGIONMASKX_DATA_DIR") or None
    return out


class set_options:
    """Set regionmaskx global options permanently or within a ``with`` context."""

    __slots__ = ("_old", "_old_data_dir_explicit")

    def __init__(self, **kwargs: Any) -> None:
        global _DATA_DIR_EXPLICIT
        validated_updates: dict[str, Any] = {}
        for key, value in kwargs.items():
            validated_updates[key] = _validate_option(key, value)

        self._old: dict[str, Any] = {}
        self._old_data_dir_explicit = _DATA_DIR_EXPLICIT
        for key, validated in validated_updates.items():
            self._old[key] = _OPTIONS[key]
            _OPTIONS[key] = validated
            if key == "data_dir":
                _DATA_DIR_EXPLICIT = True

        if validated_updates.get("cache_dir") is not None:
            warnings.warn(
                "regionmaskx is offline-first and does not download remote datasets; "
                "the 'cache_dir' option is accepted for regionmask compatibility and ignored. "
                "Use 'data_dir' (or REGIONMASKX_DATA_DIR) to load local .rmx.zst packs.",
                UserWarning,
                stacklevel=2,
            )

    def __enter__(self) -> set_options:
        return self

    def __exit__(self, *args: Any) -> None:
        global _DATA_DIR_EXPLICIT
        _OPTIONS.update(self._old)
        _DATA_DIR_EXPLICIT = self._old_data_dir_explicit
