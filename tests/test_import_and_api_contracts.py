"""Tests for strict fail-fast import and API contracts in regionmaskx."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import regionmaskx as rmx


def _box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


@pytest.mark.parametrize("initial", [False, True])
def test_import_preserves_dont_write_bytecode(tmp_path: Path, initial: bool) -> None:
    """Importing regionmaskx must not mutate sys.dont_write_bytecode."""
    env = os.environ.copy()
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "pycache")
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    script = (
        "import sys; "
        f"sys.dont_write_bytecode = {initial!r}; "
        "import regionmaskx; "
        f"assert sys.dont_write_bytecode is {initial!r}, "
        "f'expected {initial!r}, got {sys.dont_write_bytecode!r}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize("ext", [".geojson", ".json", ".shp"])
def test_from_file_bbox_rejected_for_geojson_and_shapefile(tmp_path: Path, ext: str) -> None:
    """Regions.from_file with bbox must raise NotImplementedError for GeoJSON/JSON/Shapefile."""
    p = tmp_path / f"regions{ext}"
    if ext in (".geojson", ".json"):
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"number": 1, "name": "Box", "abbrev": "BX"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0], [0.0, 0.0]]],
                    },
                }
            ],
        }
        p.write_text(json.dumps(fc), encoding="utf-8")
    else:
        p.write_bytes(b"")

    with pytest.raises(NotImplementedError, match=r"\.fgb.*\.parquet.*\.geoparquet"):
        rmx.Regions.from_file(p, bbox=(0.0, 0.0, 10.0, 10.0))


def test_dask_mask_3d_and_frac_reject_drop_true() -> None:
    """mask_3D and mask_3D_frac must raise ValueError on Dask DataArray when drop=True."""
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    r = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[0], names=["Box"], abbrevs=["BX"])
    lon = np.linspace(-15.0, 15.0, 8)
    lat = np.linspace(-15.0, 15.0, 6)
    arr = da.zeros((2, 6, 8), chunks=(1, 3, 4), dtype=np.float32)
    data = xr.DataArray(arr, dims=("time", "lat", "lon"), coords={"lat": lat, "lon": lon})

    with pytest.raises(ValueError, match=r"drop=False.*\.compute\(\)"):
        r.mask_3D(data)

    with pytest.raises(ValueError, match=r"drop=False.*\.compute\(\)"):
        r.mask_3D(data, drop=True)

    with pytest.raises(ValueError, match=r"drop=False.*\.compute\(\)"):
        r.mask_3D_frac(data)

    with pytest.raises(ValueError, match=r"drop=False.*\.compute\(\)"):
        r.mask_3D_frac(data, drop=True)

    # drop=False remains lazy
    m3d = r.mask_3D(data, drop=False)
    assert hasattr(m3d.data, "chunks")
    mfrac = r.mask_3D_frac(data, drop=False)
    assert hasattr(mfrac.data, "chunks")
