#!/usr/bin/env python3
"""Export simplified Natural Earth 110m land rings and macro-region polygons to JS.

Reads real Natural Earth shapefiles (`ne_110m_land.shp` and
`ne_110m_admin_0_countries.shp`) using pyshp + shapely and writes
`tools/promo/world_geom.js` for deterministic Canvas2D rendering.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.dont_write_bytecode = True

import shapefile
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.ops import unary_union

DEFAULT_LAND_SHP = Path.home() / ".local/share/cartopy/shapefiles/natural_earth/physical/ne_110m_land.shp"
DEFAULT_COUNTRIES_SHP = (
    Path.home() / ".local/share/cartopy/shapefiles/natural_earth/cultural/ne_110m_admin_0_countries.shp"
)
DEFAULT_OUT_JS = Path(__file__).resolve().parent / "world_geom.js"

# Clip bounds exclude polar Antarctica band so continents fill the isometric plate crisply.
WORLD_CLIP = box(-180.0, -58.0, 180.0, 82.0)

MACRO_REGION_SPECS = [
    ("EAS", "East Asia", lambda rec: rec["ADM0_A3"] in {"CHN", "MNG", "PRK", "KOR", "JPN", "TWN"}),
    ("SAS", "South Asia", lambda rec: rec["ADM0_A3"] in {"IND", "PAK", "BGD", "NPL", "BTN", "LKA"}),
    (
        "ARB",
        "Arabia & NE Africa",
        lambda rec: (
            rec["ADM0_A3"] in {"SAU", "OMN", "YEM", "ARE", "IRQ", "JOR", "SYR", "EGY", "SDN", "ETH", "SOM"}
        ),
    ),
    (
        "EUR",
        "Europe",
        lambda rec: rec["CONTINENT"] == "Europe" and rec["ADM0_A3"] not in {"RUS", "ISL"},
    ),
    (
        "NAM",
        "North America",
        lambda rec: rec["ADM0_A3"] in {"USA", "CAN", "MEX"},
    ),
    ("SAM", "South America", lambda rec: rec["CONTINENT"] == "South America"),
    ("AUS", "Australia", lambda rec: rec["ADM0_A3"] == "AUS"),
]


def _extract_poly_rings(geom, min_area: float = 1.6, tol: float = 0.65) -> list[list[list[float]]]:
    """Return simplified outer polygon rings [[lon, lat], ...] from a shapely geometry."""
    if geom.is_empty:
        return []
    simplified = geom.simplify(tol, preserve_topology=True)
    polys: list[Polygon] = []
    if isinstance(simplified, Polygon):
        polys = [simplified]
    elif isinstance(simplified, MultiPolygon):
        polys = list(simplified.geoms)
    elif hasattr(simplified, "geoms"):
        for g in simplified.geoms:
            if isinstance(g, Polygon):
                polys.append(g)
            elif isinstance(g, MultiPolygon):
                polys.extend(g.geoms)

    rings: list[list[list[float]]] = []
    for poly in polys:
        if poly.area < min_area:
            continue
        coords = list(poly.exterior.coords)
        if len(coords) < 4:
            continue
        ring = [[round(float(x), 2), round(float(y), 2)] for x, y in coords[:-1]]
        if len(ring) >= 3:
            rings.append(ring)
    return rings


def export_world_geom(land_shp: Path, countries_shp: Path, out_js: Path) -> dict[str, int]:
    land_reader = shapefile.Reader(str(land_shp))
    land_rings: list[list[list[float]]] = []
    for shp in land_reader.shapes():
        g = shape(shp.__geo_interface__).buffer(0).intersection(WORLD_CLIP)
        land_rings.extend(_extract_poly_rings(g, min_area=1.6, tol=0.62))

    countries_reader = shapefile.Reader(str(countries_shp))
    country_records = []
    border_rings: list[list[list[float]]] = []
    for sr in countries_reader.iterShapeRecords():
        rec = sr.record.as_dict()
        g = shape(sr.shape.__geo_interface__).buffer(0).intersection(WORLD_CLIP)
        if g.is_empty:
            continue
        country_records.append((rec, g))
        # Subtle country rings for blueprint layer texture (keep larger countries)
        if g.area >= 6.0:
            border_rings.extend(_extract_poly_rings(g, min_area=6.0, tol=1.15))

    regions_out: list[dict[str, Any]] = []
    for code, label, pred in MACRO_REGION_SPECS:
        parts = [g for rec, g in country_records if pred(rec)]
        if not parts:
            continue
        merged = unary_union(parts).buffer(0.08).buffer(-0.08)
        # Keep North America contiguous west of -48 and east of -168 (avoid antimeridian wrap)
        if code == "NAM":
            merged = merged.intersection(box(-168.0, 14.0, -50.0, 78.0))
        elif code == "EUR":
            merged = merged.intersection(box(-12.0, 34.0, 36.0, 72.0))
        rings = _extract_poly_rings(merged, min_area=3.2, tol=0.72)
        if not rings:
            continue
        rp = merged.representative_point()
        regions_out.append(
            {
                "id": code,
                "label": label,
                "centroid": [round(float(rp.x), 2), round(float(rp.y), 2)],
                "rings": rings,
            }
        )

    payload = {
        "source": "Natural Earth 1:110m physical land & cultural countries",
        "bounds": [-180, -58, 180, 82],
        "land": land_rings,
        "borders": border_rings,
        "regions": regions_out,
    }

    out_js.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "// Auto-generated by tools/promo/export_world_geom.py from Natural Earth 110m shapefiles.\n"
        "// Do not hand-edit.\n"
        "window.WORLD_GEOM = "
    )
    out_js.write_text(header + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")

    land_pts = sum(len(r) for r in land_rings)
    reg_pts = sum(len(r) for reg in regions_out for r in reg["rings"])
    return {
        "land_rings": len(land_rings),
        "land_pts": land_pts,
        "border_rings": len(border_rings),
        "regions": len(regions_out),
        "region_pts": reg_pts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Natural Earth 110m coastlines & regions to JS.")
    parser.add_argument("--land", type=Path, default=DEFAULT_LAND_SHP)
    parser.add_argument("--countries", type=Path, default=DEFAULT_COUNTRIES_SHP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JS)
    args = parser.parse_args()
    stats = export_world_geom(args.land, args.countries, args.out)
    print(f"Exported {args.out}: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
