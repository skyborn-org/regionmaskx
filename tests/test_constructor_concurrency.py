"""Multi-threaded Python concurrency tests verifying GIL release in constructors and loaders."""

from __future__ import annotations

import json
import math
import struct
import threading
import time
from pathlib import Path
from typing import Callable

import pytest

from regionmaskx._regionmaskx_rs import (
    PreparedRegions,
    compile_rmx_pack_from_prepared,
    load_builtin_dataset,
    load_rmx_pack,
)


def _make_wkb_polygon(lons: list[float], lats: list[float]) -> bytes:
    header = struct.pack("<BII", 1, 3, 1)  # little-endian, Polygon, 1 exterior ring
    ring_hdr = struct.pack("<I", len(lons))
    coords = b"".join(struct.pack("<dd", x, y) for x, y in zip(lons, lats, strict=True))
    return header + ring_hdr + coords


def _build_large_synthetic_inputs(
    n_regions: int = 160, verts_per_ring: int = 400
) -> tuple[list[bytes], str, list[int], list[str], list[str]]:
    """Build a synthetic multi-polygon dataset with >= 50,000 vertices."""
    wkb_list: list[bytes] = []
    features = []
    numbers = list(range(n_regions))
    names = [f"Region_{i}" for i in range(n_regions)]
    abbrevs = [f"R{i}" for i in range(n_regions)]
    cols = 16
    rows = (n_regions + cols - 1) // cols

    for i in range(n_regions):
        r, c = divmod(i, cols)
        cx = -160.0 + c * (320.0 / cols)
        cy = -70.0 + r * (140.0 / max(rows, 1))
        rx = (160.0 / cols) * 0.42
        ry = (70.0 / max(rows, 1)) * 0.42
        lons: list[float] = []
        lats: list[float] = []
        for k in range(verts_per_ring):
            ang = 2.0 * math.pi * k / verts_per_ring
            wobble = 1.0 + 0.15 * math.sin(7.0 * ang)
            lons.append(cx + rx * wobble * math.cos(ang))
            lats.append(cy + ry * wobble * math.sin(ang))
        lons.append(lons[0])
        lats.append(lats[0])
        wkb_list.append(_make_wkb_polygon(lons, lats))
        features.append(
            {
                "type": "Feature",
                "properties": {"number": i, "name": names[i], "abbrev": abbrevs[i]},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[x, y] for x, y in zip(lons, lats, strict=True)]],
                },
            }
        )

    geojson_str = json.dumps({"type": "FeatureCollection", "features": features})
    return wkb_list, geojson_str, numbers, names, abbrevs


def _run_with_heartbeat(work_fn: Callable[[], object], min_duration_s: float = 0.08) -> int:
    """Run `work_fn` repeatedly for at least `min_duration_s` and count concurrent Python ticks."""
    stop = threading.Event()
    started = threading.Event()
    ticks = 0

    def heartbeat() -> None:
        nonlocal ticks
        started.set()
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    started.wait(timeout=2.0)
    time.sleep(0.002)

    ticks_before = ticks
    deadline = time.perf_counter() + min_duration_s
    while True:
        work_fn()
        if time.perf_counter() >= deadline:
            break
    ticks_during = ticks - ticks_before

    stop.set()
    t.join(timeout=2.0)
    return ticks_during


def test_constructors_and_pack_loader_release_gil(tmp_path: Path) -> None:
    """Verify a concurrent Python thread makes progress during pure-Rust construction and loading."""
    n_regions = 160
    verts_per_ring = 400  # 64,000+ vertices (> 50,000 requirement)
    wkb_list, geojson_str, numbers, names, abbrevs = _build_large_synthetic_inputs(
        n_regions=n_regions, verts_per_ring=verts_per_ring
    )

    prep_full = PreparedRegions.from_wkb(wkb_list, numbers, names, abbrevs)
    half = n_regions // 2
    prep_a = prep_full.subset(list(range(0, half)))
    prep_b = prep_full.subset(list(range(half, n_regions)))
    all_indices = list(range(n_regions))

    pack_path = str(tmp_path / "synthetic_large.rmx.zst")
    compile_rmx_pack_from_prepared(prep_full, pack_path, "synth", "1.0", "EPSG:4326", False)

    cases: list[tuple[str, Callable[[], object]]] = [
        ("from_wkb", lambda: PreparedRegions.from_wkb(wkb_list, numbers, names, abbrevs)),
        (
            "from_geojson",
            lambda: PreparedRegions.from_geojson(geojson_str, "number", "name", "abbrev", None, False),
        ),
        ("subset", lambda: prep_full.subset(all_indices)),
        ("union", lambda: prep_a.union(prep_b, numbers)),
        ("load_rmx_pack", lambda: load_rmx_pack(pack_path, "synth")),
    ]

    for label, fn in cases:
        ticks = _run_with_heartbeat(fn, min_duration_s=0.08)
        assert ticks >= 5, (
            f"concurrent Python heartbeat thread made insufficient progress ({ticks} ticks) "
            f"during {label}; GIL may still be held"
        )


def test_detached_constructors_preserve_error_types(tmp_path: Path) -> None:
    """Verify detached constructors and loaders keep exact Python exception types."""
    with pytest.raises(ValueError, match="same length"):
        PreparedRegions.from_wkb([b""], [0, 1], ["a"], ["a"])

    with pytest.raises(ValueError):
        PreparedRegions.from_geojson("{not valid json")

    with pytest.raises(ValueError):
        PreparedRegions.from_shapefile(str(tmp_path / "missing.shp"))

    with pytest.raises(ValueError):
        load_rmx_pack(str(tmp_path / "missing.rmx.zst"))

    with pytest.raises(KeyError, match="unknown built-in dataset"):
        load_builtin_dataset("nonexistent_dataset_id_xyz")
