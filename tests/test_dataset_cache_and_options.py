"""Unit tests for data_dir-scoped dataset caching, custom pack discovery, and set_options."""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import numpy as np
import pytest

import regionmaskx as rmx


def _make_custom_regions(name: str, x0: float = 0.0, count: int = 1) -> rmx.Regions:
    outlines = []
    names = []
    abbrevs = []
    numbers = []
    for i in range(count):
        base_x = x0 + i * 10.0
        outlines.append(
            np.array(
                [
                    [base_x, 0.0],
                    [base_x + 5.0, 0.0],
                    [base_x + 5.0, 5.0],
                    [base_x, 5.0],
                    [base_x, 0.0],
                ],
                dtype=np.float64,
            )
        )
        names.append(f"{name}_{i}")
        abbrevs.append(f"R{i}")
        numbers.append(100 + i)
    return rmx.Regions(
        outlines,
        numbers=numbers,
        names=names,
        abbrevs=abbrevs,
        name=name,
    )


def test_set_options_data_dir_scopes_cache_without_leak(tmp_path: Path) -> None:
    """Builtin -> set_options(data_dir=tmp) -> builtin restores without stale cache or leaks."""
    custom = _make_custom_regions("custom_ar6", count=2)
    pack_path = tmp_path / "ar6.all.rmx.zst"
    rmx.compile_pack(custom, pack_path, dataset_id="ar6.all")

    builtin_before = rmx.defined_regions.ar6.all
    assert len(builtin_before) > 10

    with rmx.set_options(data_dir=tmp_path):
        overridden_1 = rmx.defined_regions.ar6.all
        overridden_2 = rmx.defined_regions.ar6.all
        assert len(overridden_1) == 2
        assert overridden_1.names == ["custom_ar6_0", "custom_ar6_1"]
        assert overridden_1 is overridden_2

    builtin_after = rmx.defined_regions.ar6.all
    assert builtin_after is builtin_before
    assert len(builtin_after) > 10


def test_set_options_data_dir_none_overrides_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With REGIONMASKX_DATA_DIR set, set_options(data_dir=None) forces built-in resolution."""
    custom = _make_custom_regions("env_ar6", count=2)
    rmx.compile_pack(custom, tmp_path / "ar6.all.rmx.zst", dataset_id="ar6.all")

    monkeypatch.setenv("REGIONMASKX_DATA_DIR", str(tmp_path))
    assert rmx.get_options()["data_dir"] == str(tmp_path)
    env_loaded = rmx.defined_regions.ar6.all
    assert len(env_loaded) == 2

    with rmx.set_options(data_dir=None):
        assert rmx.get_options()["data_dir"] is None
        builtin_inside = rmx.defined_regions.ar6.all
        assert len(builtin_inside) > 10

        # Nested explicit override and restore
        with rmx.set_options(data_dir=tmp_path):
            assert rmx.get_options()["data_dir"] == str(tmp_path)
            assert len(rmx.defined_regions.ar6.all) == 2

        assert rmx.get_options()["data_dir"] is None
        assert len(rmx.defined_regions.ar6.all) > 10

    # Exiting outer block restores REGIONMASKX_DATA_DIR fallback
    assert rmx.get_options()["data_dir"] == str(tmp_path)
    assert len(rmx.defined_regions.ar6.all) == 2


def test_compile_pack_evicts_alias_cache_entries(tmp_path: Path) -> None:
    """Recompiling under an alias (ar6_v4.all) immediately invalidates defined_regions.ar6.all."""
    v1 = _make_custom_regions("ar6_v1", count=1)
    pack_path = tmp_path / "ar6_v4.all.rmx.zst"
    rmx.compile_pack(v1, pack_path, dataset_id="ar6_v4.all")

    with rmx.set_options(data_dir=tmp_path):
        loaded_v1 = rmx.defined_regions.ar6.all
        assert loaded_v1.names == ["ar6_v1_0"]

        # Recompile with the alias dataset_id; even if mtime/size were identical,
        # compile_pack must evict the cached ar6.all entry immediately.
        v2 = _make_custom_regions("ar6_v2", count=3)
        rmx.compile_pack(v2, pack_path, dataset_id="ar6_v4.all")

        loaded_v2 = rmx.defined_regions.ar6.all
        assert loaded_v2 is not loaded_v1
        assert loaded_v2.names == ["ar6_v2_0", "ar6_v2_1", "ar6_v2_2"]


def test_custom_data_dir_pack_is_cached_and_reloads_on_change(tmp_path: Path) -> None:
    """Custom data_dir packs hit the scoped cache and reload when the file changes or is deleted."""
    v1 = _make_custom_regions("china_v1", count=1)
    pack_path = tmp_path / "china.synthetic.rmx.zst"
    rmx.compile_pack(v1, pack_path, dataset_id="china.synthetic")

    with rmx.set_options(data_dir=tmp_path):
        first = getattr(rmx.defined_regions, "china.synthetic")
        second = getattr(rmx.defined_regions, "china.synthetic")
        assert first is second
        assert first.names == ["china_v1_0"]

        # Simulate an external file update (bypassing compile_pack on the target path)
        v2 = _make_custom_regions("china_v2", x0=20.0, count=2)
        staged = tmp_path / "staged.rmx.zst"
        rmx.compile_pack(v2, staged, dataset_id="china.synthetic")
        os.replace(staged, pack_path)
        st = os.stat(pack_path)
        os.utime(pack_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        third = getattr(rmx.defined_regions, "china.synthetic")
        assert third is not first
        assert third.names == ["china_v2_0", "china_v2_1"]

        # Deleting the file invalidates the cached pack
        pack_path.unlink()
        with pytest.raises(AttributeError):
            _ = getattr(rmx.defined_regions, "china.synthetic")


def test_defined_regions_repr_html_and_errors_include_data_dir_packs(tmp_path: Path) -> None:
    """repr(), _repr_html_(), and AttributeError suggestions include active data_dir packs."""
    rmx.compile_pack(
        _make_custom_regions("china_syn", count=1),
        tmp_path / "china.synthetic.rmx.zst",
        dataset_id="china.synthetic",
    )
    rmx.compile_pack(
        _make_custom_regions("basin_pack", count=1),
        tmp_path / "my_basins.rmx.zst",
        dataset_id="my_basins",
    )
    # Non-pack files and subdirectories should be ignored by shallow scanning
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    rmx.compile_pack(
        _make_custom_regions("nested_pack", count=1),
        nested / "nested.pack.rmx.zst",
        dataset_id="nested.pack",
    )

    with rmx.set_options(data_dir=tmp_path):
        text_repr = repr(rmx.defined_regions)
        html_repr = rmx.defined_regions._repr_html_()

        assert "china.synthetic" in text_repr
        assert "my_basins" in text_repr
        assert "nested.pack" not in text_repr

        assert "Data Dir Packs" in html_repr
        assert "china.synthetic" in html_repr
        assert "my_basins" in html_repr
        assert "nested.pack" not in html_repr

        with pytest.raises(AttributeError) as exc_info:
            _ = getattr(rmx.defined_regions, "china.syntetic")
        msg = exc_info.value.args[0]
        assert "'china.synthetic'" in msg
        assert "Did you mean:" in msg
        assert "Data dir packs:" in msg

    # Missing data_dir must not raise in repr or _repr_html_
    missing = tmp_path / "does_not_exist"
    with rmx.set_options(data_dir=missing):
        assert "regionmaskx.defined_regions" in repr(rmx.defined_regions)
        assert "rmx-card" in rmx.defined_regions._repr_html_()


def test_set_options_cache_dir_emits_user_warning_and_validates(tmp_path: Path) -> None:
    """Setting a non-null cache_dir emits a clear UserWarning while preserving validation."""
    cache_path = tmp_path / "cache"
    with pytest.warns(UserWarning, match="offline-first.*cache_dir"):
        with rmx.set_options(cache_dir=cache_path):
            assert rmx.get_options()["cache_dir"] == str(cache_path)

    assert rmx.get_options()["cache_dir"] is None

    # Setting cache_dir=None must not warn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with rmx.set_options(cache_dir=None):
            assert rmx.get_options()["cache_dir"] is None
    assert not caught

    # Invalid sibling option must raise without warning or mutating options
    before = rmx.get_options()
    with warnings.catch_warnings(record=True) as caught_invalid:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="mask_dtype"):
            rmx.set_options(cache_dir=cache_path, data_dir=tmp_path, mask_dtype="invalid")
    assert not caught_invalid
    assert rmx.get_options() == before
