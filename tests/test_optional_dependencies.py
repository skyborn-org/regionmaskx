"""Tests for centralized optional dependency guards and extras/docs alignment."""

from __future__ import annotations

import builtins
import importlib
import json
import os
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

import regionmaskx as rmx
from regionmaskx._optional import (
    OPTIONAL_DEP_SPECS,
    OPTIONAL_EXTRAS,
    format_install_command,
    import_optional_dependency,
    try_import_optional,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _sample_regions() -> rmx.Regions:
    return rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[0], names=["Box"], abbrevs=["BX"])


@contextmanager
def _block_imports(*blocked_roots: str) -> Iterator[None]:
    """Block importing any module under *blocked_roots*, even if installed."""
    blocked = set(blocked_roots)
    saved_modules: dict[str, Any] = {}
    for mod_name in list(sys.modules):
        if mod_name.split(".", 1)[0] in blocked:
            saved_modules[mod_name] = sys.modules.pop(mod_name)

    orig_import = builtins.__import__
    orig_import_module = importlib.import_module

    def _guarded_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if level == 0 and name.split(".", 1)[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return orig_import(name, globals, locals, fromlist, level)

    def _guarded_import_module(name: str, package: str | None = None) -> Any:
        if name.split(".", 1)[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return orig_import_module(name, package)

    builtins.__import__ = _guarded_import
    importlib.import_module = _guarded_import_module
    try:
        yield
    finally:
        builtins.__import__ = orig_import
        importlib.import_module = orig_import_module
        for mod_name in list(sys.modules):
            if mod_name.split(".", 1)[0] in blocked:
                sys.modules.pop(mod_name, None)
        sys.modules.update(saved_modules)


def _assert_guarded_import_error(
    exc_info: pytest.ExceptionInfo[ImportError],
    expected_pkg: str,
    expected_cmd: str,
) -> None:
    msg = str(exc_info.value)
    assert expected_pkg in msg, f"Expected package {expected_pkg!r} in message: {msg!r}"
    assert expected_cmd in msg, f"Expected install command {expected_cmd!r} in message: {msg!r}"
    assert isinstance(exc_info.value.__cause__, ImportError), (
        f"Expected chained ImportError __cause__, got {exc_info.value.__cause__!r}"
    )


def _load_pyproject_project() -> dict[str, Any]:
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib

        return tomllib.loads(raw)["project"]
    except ImportError:
        try:
            import tomli  # type: ignore[import-not-found]

            return tomli.loads(raw)["project"]
        except ImportError:
            pass

    # Minimal fallback parser for Python 3.10 environments without tomli.
    project: dict[str, Any] = {"dependencies": [], "optional-dependencies": {}}
    section: str | None = None
    current_key: str | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip()
            current_key = None
            continue
        if section == "project" and stripped.startswith("dependencies"):
            current_key = "dependencies"
            continue
        if section == "project.optional-dependencies":
            if "=" in stripped and "[" in stripped:
                key = stripped.split("=", 1)[0].strip()
                project["optional-dependencies"][key] = []
                current_key = key
                continue
        if current_key is not None:
            if stripped == "]":
                current_key = None
                continue
            m = re.match(r'^"([^"]+)"', stripped)
            if m:
                if section == "project":
                    project["dependencies"].append(m.group(1))
                elif section == "project.optional-dependencies":
                    project["optional-dependencies"][current_key].append(m.group(1))
    return project


def _req_pkg_name(req: str) -> str:
    return re.split(r"[\s\[<>=!~;]", req.strip(), maxsplit=1)[0].lower().replace("-", "_")


def test_optional_helper_formats_and_chains_errors() -> None:
    assert format_install_command("xarray") == 'pip install "regionmaskx[xarray]"'
    assert format_install_command("cf_xarray") == 'pip install "regionmaskx[cf]"'
    assert format_install_command("matplotlib.pyplot") == 'pip install "regionmaskx[plot]"'
    assert format_install_command("shapely", extra="plot") == 'pip install "regionmaskx[plot]"'
    assert format_install_command("pyproj") == 'pip install "regionmaskx[crs]"'
    assert format_install_command("pandas") == "pip install pandas"

    with _block_imports("nonexistent_optional_pkg_xyz"):
        assert try_import_optional("nonexistent_optional_pkg_xyz") is None
        with pytest.raises(ImportError) as exc_info:
            import_optional_dependency("nonexistent_optional_pkg_xyz", feature="demo()")
        _assert_guarded_import_error(
            exc_info,
            "nonexistent_optional_pkg_xyz",
            "pip install nonexistent_optional_pkg_xyz",
        )


def test_plot_helpers_missing_dependencies_cite_plot_extra() -> None:
    from regionmaskx import plot as rmx_plot

    regions = _sample_regions()
    plot_cmd = 'pip install "regionmaskx[plot]"'

    with _block_imports("matplotlib"):
        with pytest.raises(ImportError) as exc_info:
            rmx_plot.plot_regions_axes(regions)
        _assert_guarded_import_error(exc_info, "matplotlib", plot_cmd)

        with pytest.raises(ImportError) as exc_info:
            rmx_plot.plot_3D_mask(np.zeros((1, 2, 2), dtype=bool))
        _assert_guarded_import_error(exc_info, "matplotlib", plot_cmd)

        class _DummyAx:
            pass

        with pytest.raises(ImportError) as exc_info:
            rmx_plot.add_nine_dash_line(_DummyAx())
        _assert_guarded_import_error(exc_info, "matplotlib", plot_cmd)

        class _DummyPlainAx:
            transData = object()

        class _DummyArtist:
            axes = _DummyPlainAx()

            def set_clip_path(self, *_args: Any, **_kwargs: Any) -> None:
                pass

        with pytest.raises(ImportError) as exc_info:
            rmx_plot.clip_by_region(_DummyArtist(), regions)
        _assert_guarded_import_error(exc_info, "matplotlib", plot_cmd)

    with _block_imports("cartopy"):
        with pytest.raises(ImportError) as exc_info:
            rmx_plot.plot_regions_cartopy(regions)
        _assert_guarded_import_error(exc_info, "cartopy", plot_cmd)

        class _DummyPos:
            x0 = 0.0
            y0 = 0.0
            width = 1.0
            height = 1.0

        class _DummyGeoAx:
            figure = object()
            projection = object()
            transData = object()

            def get_position(self) -> _DummyPos:
                return _DummyPos()

        with pytest.raises(ImportError) as exc_info:
            rmx_plot.add_mini_axes(_DummyGeoAx())
        _assert_guarded_import_error(exc_info, "cartopy", plot_cmd)

        class _DummyGeoArtist:
            axes = _DummyGeoAx()

            def set_clip_path(self, *_args: Any, **_kwargs: Any) -> None:
                pass

        with pytest.raises(ImportError) as exc_info:
            rmx_plot.clip_by_region(_DummyGeoArtist(), regions)
        _assert_guarded_import_error(exc_info, "cartopy", plot_cmd)


def test_clip_by_region_missing_shapely_cites_plot_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    from regionmaskx import plot as rmx_plot

    regions = _sample_regions()
    plot_cmd = 'pip install "regionmaskx[plot]"'

    class _FakePath:
        code_type = np.uint8

    class _FakeCRS:
        pass

    class _FakeProj:
        pass

    class _FakeGeoAx:
        projection = _FakeProj()
        transData = object()

    class _FakeArtist:
        axes = _FakeGeoAx()

        def set_clip_path(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class _FakeMplPathMod:
        Path = _FakePath

    class _FakeCartopyCrsMod:
        CRS = _FakeCRS

        @staticmethod
        def PlateCarree() -> _FakeCRS:
            return _FakeCRS()

    class _FakeCartopyPathMod:
        @staticmethod
        def shapely_to_path(geom: Any) -> Any:
            return geom

    orig_import_module = importlib.import_module

    def _stub_import(name: str, package: str | None = None) -> Any:
        if name == "matplotlib.path":
            return _FakeMplPathMod
        if name == "cartopy.crs":
            return _FakeCartopyCrsMod
        if name == "cartopy.mpl.path":
            return _FakeCartopyPathMod
        if name.split(".", 1)[0] == "shapely":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return orig_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _stub_import)
    with pytest.raises(ImportError) as exc_info:
        rmx_plot.clip_by_region(_FakeArtist(), regions)
    _assert_guarded_import_error(exc_info, "shapely", plot_cmd)


def test_coastal_halo_missing_xarray_cites_xarray_extra() -> None:
    from regionmaskx import plot as rmx_plot

    xarray_cmd = 'pip install "regionmaskx[xarray]"'

    class _FakeDataArray:
        __module__ = "xarray.core.dataarray"

    class _FakeDataset:
        __module__ = "xarray.core.dataset"
        data_vars: dict[str, Any] = {}

    with _block_imports("xarray"):
        with pytest.raises(ImportError) as exc_info:
            rmx_plot.fill_coastal_halo(_FakeDataArray())
        _assert_guarded_import_error(exc_info, "xarray", xarray_cmd)

        with pytest.raises(ImportError) as exc_info:
            rmx_plot.fill_coastal_halo(_FakeDataset())
        _assert_guarded_import_error(exc_info, "xarray", xarray_cmd)


def test_core_interop_methods_missing_dependencies_cite_install_commands(tmp_path: Path) -> None:
    from regionmaskx.core import _require_xarray

    regions = _sample_regions()

    with _block_imports("xarray"):
        with pytest.raises(ImportError) as exc_info:
            _require_xarray()
        _assert_guarded_import_error(exc_info, "xarray", 'pip install "regionmaskx[xarray]"')

        bp = regions.mask_3D(np.array([5.0]), np.array([5.0]), bitpacked=True)
        with pytest.raises(ImportError) as exc_info:
            bp.to_xarray()
        _assert_guarded_import_error(exc_info, "xarray", 'pip install "regionmaskx[xarray]"')

    with _block_imports("shapely"):
        with pytest.raises(ImportError) as exc_info:
            _ = regions.polygons
        _assert_guarded_import_error(exc_info, "shapely", 'pip install "regionmaskx[geopandas]"')

    with _block_imports("pandas"):
        with pytest.raises(ImportError) as exc_info:
            regions.to_dataframe()
        _assert_guarded_import_error(exc_info, "pandas", "pip install pandas")

    with _block_imports("geopandas"):
        with pytest.raises(ImportError) as exc_info:
            regions.to_geoseries()
        _assert_guarded_import_error(exc_info, "geopandas", 'pip install "regionmaskx[geopandas]"')

        with pytest.raises(ImportError) as exc_info:
            regions.to_geodataframe()
        _assert_guarded_import_error(exc_info, "geopandas", 'pip install "regionmaskx[geopandas]"')

    with _block_imports("pyproj"):
        with pytest.raises(ImportError) as exc_info:
            regions.to_crs("EPSG:3857")
        _assert_guarded_import_error(exc_info, "pyproj", 'pip install "regionmaskx[crs]"')

        with pytest.raises(ImportError) as exc_info:
            regions.mask(np.array([5.0]), np.array([5.0]), grid_crs="EPSG:3857")
        _assert_guarded_import_error(exc_info, "pyproj", 'pip install "regionmaskx[crs]"')

        with pytest.raises(ImportError) as exc_info:
            regions.mask_points(np.array([5.0]), np.array([5.0]), grid_crs="EPSG:3857")
        _assert_guarded_import_error(exc_info, "pyproj", 'pip install "regionmaskx[crs]"')

    class _FakeArrowTable:
        schema = object()
        column_names = ["lon", "lat"]

        def __getitem__(self, key: str) -> np.ndarray:
            return np.array([5.0], dtype=np.float64)

        def append_column(self, *_args: Any, **_kwargs: Any) -> Any:
            return self

    with _block_imports("pyarrow"):
        with pytest.raises(ImportError) as exc_info:
            regions.assign_regions(_FakeArrowTable())
        _assert_guarded_import_error(exc_info, "pyarrow", "pip install pyarrow")

    class _FakePolarsFrame:
        columns = ["lon", "lat"]

        def __getitem__(self, key: str) -> np.ndarray:
            return np.array([5.0], dtype=np.float64)

        def with_columns(self, *_args: Any, **_kwargs: Any) -> Any:
            return self

    with _block_imports("polars"):
        with pytest.raises(ImportError) as exc_info:
            regions.assign_regions(_FakePolarsFrame())
        _assert_guarded_import_error(exc_info, "polars", "pip install polars")

    dummy_pq = tmp_path / "dummy.parquet"
    dummy_pq.write_bytes(b"")
    with _block_imports("pyarrow", "polars"):
        with pytest.raises(ImportError) as exc_info:
            rmx.Regions.from_parquet(dummy_pq)
        assert "pip install pyarrow" in str(exc_info.value)
        assert "pip install polars" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, ImportError)


def test_xarray_accessor_and_dask_coords_missing_dependencies() -> None:
    from regionmaskx import coords as rmx_coords

    with _block_imports("xarray"):
        with pytest.raises(ImportError) as exc_info:
            import regionmaskx.xarray  # noqa: F401

            regionmaskx.xarray.register_xarray_accessor(force=True)
        _assert_guarded_import_error(exc_info, "xarray", 'pip install "regionmaskx[xarray]"')

    with _block_imports("dask"):
        with pytest.raises(ImportError) as exc_info:
            rmx_coords.dask_mask_rectilinear(
                prepared=object(),
                lon_da=object(),
                lat_da=object(),
                mode="2d",
            )
        _assert_guarded_import_error(exc_info, "dask", 'pip install "regionmaskx[dask]"')


def test_pyproject_extras_guard_registry_and_docs_stay_aligned() -> None:
    project = _load_pyproject_project()

    # Core dependencies must remain numpy-only.
    core_pkgs = [_req_pkg_name(dep) for dep in project["dependencies"]]
    assert core_pkgs == ["numpy"], f"Expected numpy-only core dependencies, got {core_pkgs}"

    opt_deps: dict[str, list[str]] = project["optional-dependencies"]
    declared_non_dev = {k for k in opt_deps if k != "dev"}
    assert set(OPTIONAL_EXTRAS) == declared_non_dev, (
        f"OPTIONAL_EXTRAS {set(OPTIONAL_EXTRAS)} != pyproject extras {declared_non_dev}"
    )

    extra_pkgs = {extra: {_req_pkg_name(r) for r in reqs} for extra, reqs in opt_deps.items()}

    # plot must include shapely for clip_by_region alongside matplotlib & cartopy.
    assert {"matplotlib", "cartopy", "shapely"}.issubset(extra_pkgs["plot"])
    assert {"xarray", "dask"}.issubset(extra_pkgs["dask"])
    assert "pyproj" in extra_pkgs["crs"]
    assert {"geopandas", "shapely"}.issubset(extra_pkgs["geopandas"])

    # 'all' must cover the union of every non-dev feature extra.
    feature_union: set[str] = set()
    for extra, pkgs in extra_pkgs.items():
        if extra not in ("dev", "all"):
            feature_union |= pkgs
    assert feature_union.issubset(extra_pkgs["all"]), (
        f"Missing from [all]: {feature_union - extra_pkgs['all']}"
    )

    # Every registry entry must stay consistent with pyproject.toml.
    for pkg, (extra, cmd) in OPTIONAL_DEP_SPECS.items():
        if extra is not None:
            assert extra in opt_deps, f"Guard registry references undeclared extra {extra!r}"
            assert pkg in extra_pkgs[extra], (
                f"Package {pkg!r} mapped to extra {extra!r}, but pyproject.toml[{extra!r}] has {extra_pkgs[extra]}"
            )
            assert cmd == f'pip install "regionmaskx[{extra}]"'
        else:
            assert cmd == f"pip install {pkg}"

    # docs/index.md and docs/index.html must advertise the exact same non-dev extras.
    extra_re = re.compile(r'pip install "regionmaskx\[([a-z0-9_-]+)\]"')
    for rel_doc in ("docs/index.md", "docs/index.html"):
        text = (REPO_ROOT / rel_doc).read_text(encoding="utf-8")
        doc_extras = set(extra_re.findall(text))
        assert doc_extras == declared_non_dev, (
            f"{rel_doc} advertises extras {doc_extras}, expected {declared_non_dev}"
        )
        # Ensure xarray extra line does not falsely advertise Dask.
        for line in text.splitlines():
            if 'regionmaskx[xarray]"' in line:
                assert "dask" not in line.lower(), (
                    f"{rel_doc} advertises Dask under regionmaskx[xarray]: {line!r}"
                )


def test_import_regionmaskx_stays_strictly_lazy(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "pycache")
    src_dir = str(REPO_ROOT / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    script = (
        "import json, sys, regionmaskx; "
        "forbidden = ['xarray', 'cf_xarray', 'pandas', 'geopandas', 'shapely', 'matplotlib', 'cartopy', 'dask', 'pyproj', 'pyarrow', 'polars']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip()) == []
