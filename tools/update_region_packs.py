#!/usr/bin/env python3
"""Zero-proxy upstream sync & offline RMXR v2 (or v1) pack compiler for regionmaskx.

Fetches official IPCC AR6 WGI v4 and Natural Earth (v5.1.2 / v5.0.0) vectors
over direct HTTP (no proxies), compiles `builtin-regions.rmx.zst` via
`regionmaskx-defc`, enforces the 1.5 MiB embedded size budget, and prints a
per-dataset size & BLAKE3 digest diff report against the previous bundle.
"""

from __future__ import annotations

# ruff: noqa: E402
import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "rust" / "regionmaskx-registry" / "assets" / "builtin-regions.rmx.zst"
DEFAULT_MAX_BYTES = 1_572_864  # 1.5 MiB strict Tier 1 budget

PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "ftp_proxy",
    "FTP_PROXY",
)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

UPSTREAM_SOURCES: dict[str, dict[str, Any]] = {
    "ar6_v4": {
        "url": "https://github.com/regionmask/regionmask/raw/main/data/IPCC-WGI-reference-regions-v4.zip",
        "fname": "IPCC-WGI-reference-regions-v4.zip",
        "sha256": "c83881a18e74912385ad578282de721cc8e866b62cbbc75446e52e7041c81cff",
    },
    "ne_512_countries_110": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/110m_cultural/ne_110m_admin_0_countries.zip",
        "fname": "ne_5.1.2_110m_admin_0_countries.zip",
        "sha256": "0f243aeac8ac6cf26f0417285b0bd33ac47f1b5bdb719fd3e0df37d03ea37110",
    },
    "ne_512_land_110": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/110m_physical/ne_110m_land.zip",
        "fname": "ne_5.1.2_110m_land.zip",
        "sha256": "1926c621afd6ac67c3f36639bb1236134a48d82226dc675d3e3df53d02d2a3de",
    },
    "ne_512_countries_50": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/50m_cultural/ne_50m_admin_0_countries.zip",
        "fname": "ne_5.1.2_50m_admin_0_countries.zip",
        "sha256": "5fed433373581fa648920435f937d95f2d3c0200e067409c6478dcdf1b853139",
    },
    "ne_512_land_50": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/50m_physical/ne_50m_land.zip",
        "fname": "ne_5.1.2_50m_land.zip",
        "sha256": "0b8e670cf80dce9cbebe2a193bc44ba5602758c22e1fa603980553646d7ff162",
    },
    "ne_512_ocean_basins_50": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/50m_physical/ne_50m_geography_marine_polys.zip",
        "fname": "ne_5.1.2_50m_geography_marine_polys.zip",
        "sha256": "9e460b9fe2566d3f466d69096348953f5348bab63ce1328c94c3072b9f48eef1",
    },
    "ne_512_us_states_50": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/50m_cultural/ne_50m_admin_1_states_provinces_lakes.zip",
        "fname": "ne_5.1.2_50m_admin_1_states_provinces_lakes.zip",
        "sha256": "2506a9fad6b5de40d6fe096e341d32ced112d58ac5dd3eb85b907bb16942e6bc",
    },
    "ne_500_countries_110": {
        "url": "https://naturalearth.s3.amazonaws.com/5.0.0/110m_cultural/ne_110m_admin_0_countries.zip",
        "fname": "ne_5.0.0_110m_admin_0_countries.zip",
        "sha256": "c07cff53ff08cd0edbdf428c17e1f1b96306c963ec9fb25c8928b2813a2e0d5d",
    },
}

TIER2_SOURCES: dict[str, dict[str, Any]] = {
    "ne_512_countries_10": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/10m_cultural/ne_10m_admin_0_countries.zip",
        "fname": "ne_5.1.2_10m_admin_0_countries.zip",
        "sha256": "ce1ac7036499a0edd641fbc093cd209a98f96a49d2eca8480aaacad35138a7f6",
        "format": "shapefile",
    },
    "ne_512_land_10": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/10m_physical/ne_10m_land.zip",
        "fname": "ne_5.1.2_10m_land.zip",
        "sha256": "e547d749445eaa0964aba76738090ec88f5e63c4585122170f98c67a7ea922dc",
        "format": "shapefile",
    },
    "ne_512_us_states_10": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/10m_cultural/ne_10m_admin_1_states_provinces_lakes.zip",
        "fname": "ne_5.1.2_10m_admin_1_states_provinces_lakes.zip",
        "sha256": "7c41f8aa2827c6cfbd458faff584119bb3a628047f0c4b45cff5fa071cc8a11b",
        "format": "shapefile",
    },
    "ne_512_admin_1_states_provinces_50": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/50m_cultural/ne_50m_admin_1_states_provinces.zip",
        "fname": "ne_5.1.2_50m_admin_1_states_provinces.zip",
        "sha256": "61f79e6705e62a55d6bcf698394295a589af5e24a4b2684c6519dd35c1300bf6",
        "format": "shapefile",
    },
    "ne_512_admin_1_states_provinces_10": {
        "url": "https://naturalearth.s3.amazonaws.com/5.1.2/10m_cultural/ne_10m_admin_1_states_provinces.zip",
        "fname": "ne_5.1.2_10m_admin_1_states_provinces.zip",
        "sha256": "efc59726337323058f9446210adc96673179cd344e053666ee3d28cb58ba2b05",
        "format": "shapefile",
    },
    "eurostat_nuts_2021_10m": {
        "url": "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_10M_2021_4326.geojson",
        "fname": "NUTS_RG_10M_2021_4326.geojson",
        "sha256": "db37daeeb4f7c1b9a4c25ec986319357a0c7b3bb7634ac612fedbf202e829471",
        "format": "geojson",
    },
    "eurostat_nuts_2021_20m": {
        "url": "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326.geojson",
        "fname": "NUTS_RG_20M_2021_4326.geojson",
        "sha256": "65239ec4bfca335041535b8ad73328fcc47c2b3c1f232561f0f84a169714fcf9",
        "format": "geojson",
    },
    "eurostat_nuts_2021_10m_levl_0": {
        "url": "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_10M_2021_4326_LEVL_0.geojson",
        "fname": "NUTS_RG_10M_2021_4326_LEVL_0.geojson",
        "sha256": "cde7bebc35803ee455a6e3b6d257582e2f7fbe54dedb93ff4c9ea09b153f5c1c",
        "format": "geojson",
    },
    "eurostat_nuts_2021_10m_levl_1": {
        "url": "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_10M_2021_4326_LEVL_1.geojson",
        "fname": "NUTS_RG_10M_2021_4326_LEVL_1.geojson",
        "sha256": "ea4743fa8bf802e4da11beb37fb01e79ed84612425e906ed85476cc49ea0a3cd",
        "format": "geojson",
    },
    "eurostat_nuts_2021_10m_levl_2": {
        "url": "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_10M_2021_4326_LEVL_2.geojson",
        "fname": "NUTS_RG_10M_2021_4326_LEVL_2.geojson",
        "sha256": "e16464047f57ca69eab82042e6590ac14561b0892bd31c893ecc0b30189ce435",
        "format": "geojson",
    },
    "eurostat_nuts_2021_10m_levl_3": {
        "url": "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_10M_2021_4326_LEVL_3.geojson",
        "fname": "NUTS_RG_10M_2021_4326_LEVL_3.geojson",
        "sha256": "8220cc08f4635c778bfda18a12406176728ebcd9468f4022a15b9a47cbf24b96",
        "format": "geojson",
    },
}

TIER2_PRESETS: dict[str, tuple[str, str, str, dict]] = {
    "countries_10": (
        "ne_512_countries_10",
        "natural_earth_v5_1_2.countries_10",
        "5.1.2",
        {
            "name_field": "NAME",
            "abbrev_field": "POSTAL",
            "iso_a3_field": "ISO_A3",
            "iso_a3_fallback_field": "ISO_A3_EH",
        },
    ),
    "land_10": (
        "ne_512_land_10",
        "natural_earth_v5_1_2.land_10",
        "5.1.2",
        {
            "combine_all": True,
            "combine_number": 0,
            "combine_name": "land",
            "combine_abbrev": "lnd",
        },
    ),
    "us_states_10": (
        "ne_512_us_states_10",
        "natural_earth_v5_1_2.us_states_10",
        "5.1.2",
        {
            "name_field": "name",
            "abbrev_field": "postal",
            "field_filter": ["admin", "United States of America"],
            "bbox_filter": [-180.0, 18.0, -45.0, 72.0],
            "reset_index_numbers": True,
        },
    ),
    "admin_1_states_provinces_50": (
        "ne_512_admin_1_states_provinces_50",
        "natural_earth_v5_1_2.admin_1_states_provinces_50",
        "5.1.2",
        {
            "name_field": "name",
            "abbrev_field": "iso_3166_2",
            "iso_a3_field": "adm0_a3",
            "reset_index_numbers": True,
        },
    ),
    "admin_1_states_provinces_10": (
        "ne_512_admin_1_states_provinces_10",
        "natural_earth_v5_1_2.admin_1_states_provinces_10",
        "5.1.2",
        {
            "name_field": "name",
            "abbrev_field": "iso_3166_2",
            "iso_a3_field": "adm0_a3",
            "reset_index_numbers": True,
        },
    ),
    "nuts_2021_10m": (
        "eurostat_nuts_2021_10m",
        "eurostat.nuts_2021_10m",
        "NUTS-2021",
        {
            "name_field": "NAME_LATN",
            "abbrev_field": "NUTS_ID",
            "iso_a3_field": "ISO3_CODE",
            "reset_index_numbers": True,
        },
    ),
    "nuts_2021_20m": (
        "eurostat_nuts_2021_20m",
        "eurostat.nuts_2021_20m",
        "NUTS-2021",
        {
            "name_field": "NAME_LATN",
            "abbrev_field": "NUTS_ID",
            "iso_a3_field": "ISO3_CODE",
            "reset_index_numbers": True,
        },
    ),
    "nuts_2021_10m_levl_0": (
        "eurostat_nuts_2021_10m_levl_0",
        "eurostat.nuts_2021_10m_levl_0",
        "NUTS-2021",
        {
            "name_field": "NAME_LATN",
            "abbrev_field": "NUTS_ID",
            "iso_a3_field": "ISO3_CODE",
            "reset_index_numbers": True,
        },
    ),
    "nuts_2021_10m_levl_1": (
        "eurostat_nuts_2021_10m_levl_1",
        "eurostat.nuts_2021_10m_levl_1",
        "NUTS-2021",
        {
            "name_field": "NAME_LATN",
            "abbrev_field": "NUTS_ID",
            "iso_a3_field": "ISO3_CODE",
            "reset_index_numbers": True,
        },
    ),
    "nuts_2021_10m_levl_2": (
        "eurostat_nuts_2021_10m_levl_2",
        "eurostat.nuts_2021_10m_levl_2",
        "NUTS-2021",
        {
            "name_field": "NAME_LATN",
            "abbrev_field": "NUTS_ID",
            "iso_a3_field": "ISO3_CODE",
            "reset_index_numbers": True,
        },
    ),
    "nuts_2021_10m_levl_3": (
        "eurostat_nuts_2021_10m_levl_3",
        "eurostat.nuts_2021_10m_levl_3",
        "NUTS-2021",
        {
            "name_field": "NAME_LATN",
            "abbrev_field": "NUTS_ID",
            "iso_a3_field": "ISO3_CODE",
            "reset_index_numbers": True,
        },
    ),
}

CONTINENTS_SPEC = [
    ("Africa", "AF", "Africa"),
    ("Antarctica", "AN", "Antarctica"),
    ("Asia", "AS", "Asia"),
    ("Europe", "EU", "Europe"),
    ("North America", "NA", "North America"),
    ("Oceania", "OC", "Oceania"),
    ("South America", "SA", "South America"),
]


def clean_proxy_env() -> dict[str, str]:
    env = os.environ.copy()
    for k in PROXY_ENV_KEYS:
        env.pop(k, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _validate_sha256_digest(expected_sha256: str | None, url: str) -> str:
    if not isinstance(expected_sha256, str) or not SHA256_HEX_RE.fullmatch(expected_sha256):
        raise ValueError(
            f"Invalid or missing SHA-256 digest for {url}: {expected_sha256!r} "
            "(expected a 64-character lowercase hex string)"
        )
    return expected_sha256


def download_direct(
    url: str,
    dst: pathlib.Path,
    expected_sha256: str | None,
    *,
    refresh_checksums: bool = False,
) -> pathlib.Path:
    if not refresh_checksums:
        pinned = _validate_sha256_digest(expected_sha256, url)
        if dst.exists() and dst.stat().st_size > 0:
            data = dst.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
            if actual != pinned:
                raise RuntimeError(
                    f"SHA256 mismatch for cached {dst} ({url}): expected {pinned}, got {actual}"
                )
            return dst

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, headers={"User-Agent": "regionmaskx-updater/1.0"})
    with opener.open(req, timeout=120) as resp:
        data = resp.read()

    actual = hashlib.sha256(data).hexdigest()
    if refresh_checksums:
        status = "MATCH" if expected_sha256 == actual else "CHANGED"
        print(f"  [refresh-checksums] {dst.name}: sha256={actual} ({status}, pinned={expected_sha256})")
    else:
        pinned = _validate_sha256_digest(expected_sha256, url)
        if actual != pinned:
            raise RuntimeError(f"SHA256 mismatch for {url}: expected {pinned}, got {actual}")

    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    return dst


def extract_zip_find_shp(zip_path: pathlib.Path, extract_dir: pathlib.Path) -> pathlib.Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    shps = list(extract_dir.rglob("*.shp"))
    if not shps:
        raise FileNotFoundError(f"No .shp found in {zip_path}")
    return shps[0]


def run_defc(args: list[str], defc_bin: str | None, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    if defc_bin:
        cmd = [defc_bin, *args]
    else:
        ramdisk = REPO_ROOT / "tools" / "with_ramdisk.sh"
        cargo_cmd = [
            "cargo",
            "run",
            "--release",
            "-p",
            "regionmaskx-defc",
            "--bin",
            "regionmaskx-defc",
            "--",
            *args,
        ]
        cmd = [str(ramdisk), *cargo_cmd] if ramdisk.exists() else cargo_cmd
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env, text=True, capture_output=True, check=True)


def parse_inspect_output(stdout: str) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    summary: dict[str, str] = {}
    datasets: dict[str, dict[str, str]] = {}
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        return summary, datasets
    for tok in lines[0].split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            summary[k] = v
    pat = re.compile(r"^([^\s(]+)\s+\((.+)\)$")
    for ln in lines[1:]:
        m = pat.match(ln)
        if not m:
            continue
        ds_id, meta_str = m.group(1), m.group(2)
        meta: dict[str, str] = {}
        for part in meta_str.split(", "):
            if "=" in part:
                k, v = part.split("=", 1)
                meta[k] = v
        datasets[ds_id] = meta
    return summary, datasets


def build_continents_entry(countries_110_shp: pathlib.Path, workdir: pathlib.Path) -> dict:
    """Build dissolved 7-continent GeoJSON from Natural Earth 110m countries when shapely/geopandas
    are available, or fall back to pure-Rust group_by_field compilation."""
    try:
        import geopandas as gpd
        import shapely

        gdf = gpd.read_file(countries_110_shp)
        features = []
        for idx, (cont_val, abbrev, name) in enumerate(CONTINENTS_SPEC):
            sub = gdf[gdf["CONTINENT"] == cont_val]
            geom = shapely.unary_union(sub.geometry)
            features.append(
                {
                    "type": "Feature",
                    "properties": {"number": idx, "abbrev": abbrev, "name": name},
                    "geometry": json.loads(shapely.to_geojson(geom)),
                }
            )
        gj_path = workdir / "continents_110.geojson"
        gj_path.write_text(
            json.dumps({"type": "FeatureCollection", "features": features}),
            encoding="utf-8",
        )
        return {
            "kind": "geojson",
            "path": str(gj_path),
            "dataset_id": "continents",
            "upstream_version": "5.1.2",
            "number_field": "number",
            "name_field": "name",
            "abbrev_field": "abbrev",
            "snap_90s_rows": [1],
            "snap_90s_atol": 0.0011,
        }
    except ImportError:
        return {
            "kind": "shapefile",
            "path": str(countries_110_shp),
            "dataset_id": "continents",
            "upstream_version": "5.1.2",
            "group_by_field": "CONTINENT",
            "group_by_entries": [list(item) for item in CONTINENTS_SPEC],
            "snap_90s_rows": [159],
            "snap_90s_atol": 0.0011,
        }


def build_tier1_manifest(
    shp_paths: dict[str, pathlib.Path],
    workdir: pathlib.Path,
    zstd_level: int,
    max_bytes: int,
    include_v500: bool,
    format_version: int = 2,
) -> dict:
    datasets = [
        {"kind": "giorgi"},
        {"kind": "srex"},
        {"kind": "prudence"},
        {"kind": "climate_indices"},
        build_continents_entry(shp_paths["ne_512_countries_110"], workdir),
        {"kind": "htap"},
        {
            "kind": "shapefile",
            "path": str(shp_paths["ar6_v4"]),
            "dataset_id": "ar6.all",
            "upstream_version": "IPCC-WGI-v4",
            "name_field": "Name",
            "abbrev_field": "Acronym",
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ar6_v4"]),
            "dataset_id": "ar6.land",
            "upstream_version": "IPCC-WGI-v4",
            "name_field": "Name",
            "abbrev_field": "Acronym",
            "field_contains_filter": ["Type", "Land"],
            "reset_index_numbers": False,
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ar6_v4"]),
            "dataset_id": "ar6.ocean",
            "upstream_version": "IPCC-WGI-v4",
            "name_field": "Name",
            "abbrev_field": "Acronym",
            "field_contains_filter": ["Type", "Ocean"],
            "reset_index_numbers": False,
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ne_512_countries_110"]),
            "dataset_id": "natural_earth_v5_1_2.countries_110",
            "upstream_version": "5.1.2",
            "name_field": "NAME",
            "abbrev_field": "POSTAL",
            "iso_a3_field": "ISO_A3",
            "iso_a3_fallback_field": "ISO_A3_EH",
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ne_512_land_110"]),
            "dataset_id": "natural_earth_v5_1_2.land_110",
            "upstream_version": "5.1.2",
            "combine_all": True,
            "combine_number": 0,
            "combine_name": "land",
            "combine_abbrev": "lnd",
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ne_512_countries_50"]),
            "dataset_id": "natural_earth_v5_1_2.countries_50",
            "upstream_version": "5.1.2",
            "name_field": "NAME",
            "abbrev_field": "POSTAL",
            "iso_a3_field": "ISO_A3",
            "iso_a3_fallback_field": "ISO_A3_EH",
            "snap_90s_rows": [239],
            "snap_90s_atol": 0.0011,
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ne_512_land_50"]),
            "dataset_id": "natural_earth_v5_1_2.land_50",
            "upstream_version": "5.1.2",
            "combine_all": True,
            "combine_number": 0,
            "combine_name": "land",
            "combine_abbrev": "lnd",
            "snap_90s_rows": [1378],
            "snap_90s_atol": 0.0011,
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ne_512_ocean_basins_50"]),
            "dataset_id": "natural_earth_v5_1_2.ocean_basins_50",
            "upstream_version": "5.1.2",
            "name_field": "name",
            "abbrev_field": "name",
            "merge_row_pairs": [[74, 113]],
            "snap_180e_atol": 0.000103,
        },
        {
            "kind": "shapefile",
            "path": str(shp_paths["ne_512_us_states_50"]),
            "dataset_id": "natural_earth_v5_1_2.us_states_50",
            "upstream_version": "5.1.2",
            "name_field": "name",
            "abbrev_field": "postal",
            "field_filter": ["admin", "United States of America"],
            "bbox_filter": [-180.0, 18.0, -45.0, 72.0],
            "reset_index_numbers": True,
        },
    ]

    if include_v500 and "ne_500_countries_110" in shp_paths:
        datasets.append(
            {
                "kind": "shapefile",
                "path": str(shp_paths["ne_500_countries_110"]),
                "dataset_id": "natural_earth_v5_0_0.countries_110",
                "upstream_version": "5.0.0",
                "name_field": "NAME",
                "abbrev_field": "POSTAL",
                "iso_a3_field": "ISO_A3",
                "iso_a3_fallback_field": "ISO_A3_EH",
            }
        )

    return {
        "zstd_level": zstd_level,
        "format_version": format_version,
        "max_bytes": max_bytes,
        "datasets": datasets,
    }


def report_diff(
    old_summary: dict[str, str],
    old_datasets: dict[str, dict[str, str]],
    new_summary: dict[str, str],
    new_datasets: dict[str, dict[str, str]],
) -> None:
    old_bytes = int(old_summary.get("bytes", "0"))
    new_bytes = int(new_summary.get("bytes", "0"))
    delta = new_bytes - old_bytes
    print(
        f"\n=== RMXR Bundle Report ===\n"
        f"  old: {old_bytes:,} bytes (blake3={old_summary.get('blake3', 'none')[:16]})\n"
        f"  new: {new_bytes:,} bytes (blake3={new_summary.get('blake3', 'none')[:16]})\n"
        f"  diff: {delta:+,} bytes | datasets: {new_summary.get('datasets', '?')} | total_regions: {new_summary.get('total_regions', '?')}"
    )
    print("\nPer-dataset inventory & BLAKE3 diff:")
    all_ids = list(dict.fromkeys([*old_datasets.keys(), *new_datasets.keys()]))
    for ds_id in all_ids:
        o = old_datasets.get(ds_id)
        n = new_datasets.get(ds_id)
        if o is None and n is not None:
            status = "ADDED"
        elif n is None and o is not None:
            status = "REMOVED"
        elif o and n and o.get("blake3") == n.get("blake3"):
            status = "UNCHANGED"
        else:
            status = "UPDATED"
        meta = n or o or {}
        print(
            f"  [{status:9s}] {ds_id:42s} regions={meta.get('regions', '?'):>4s} "
            f"parts={meta.get('parts', '?'):>5s} verts={meta.get('vertices', '?'):>7s} "
            f"blake3={meta.get('blake3', '?')}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync upstream vectors and compile RMXR packs.")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--zstd-level", type=int, default=19)
    parser.add_argument("--format-version", type=int, choices=(1, 2), default=2)
    parser.add_argument("--no-v500", action="store_true", help="Exclude natural_earth_v5_0_0.countries_110")
    parser.add_argument("--source-dir", type=pathlib.Path, default=None, help="Reuse/cache upstream zip dir")
    parser.add_argument("--defc-bin", type=str, default=None, help="Prebuilt regionmaskx-defc binary")
    parser.add_argument("--tier2-dir", type=pathlib.Path, default=None, help="Optional dir for Tier 2 packs")
    parser.add_argument(
        "--tier2-presets",
        type=str,
        default="countries_10,land_10,us_states_10",
        help=(
            "Comma-separated Tier 2 preset names (or 'all') when --tier2-dir is set. "
            f"Available: {', '.join(TIER2_PRESETS)}"
        ),
    )
    parser.add_argument("--skip-tier1", action="store_true", help="Only build Tier 2 packs")
    parser.add_argument("--dry-run", action="store_true", help="Compile and diff without overwriting --out")
    parser.add_argument(
        "--refresh-checksums",
        action="store_true",
        help=(
            "Local maintainer mode: download upstream archives, print computed SHA-256 digests "
            "for review, and skip strict digest mismatch failures (forbidden in CI workflows)."
        ),
    )
    args = parser.parse_args()

    env = clean_proxy_env()
    tmp_parent = os.environ.get("TMPDIR") or (
        "/Volumes/RegionmaskxRAM/tmp" if os.path.isdir("/Volumes/RegionmaskxRAM") else None
    )

    with tempfile.TemporaryDirectory(prefix="rmx_sync_", dir=tmp_parent) as workdir_str:
        workdir = pathlib.Path(workdir_str)
        zip_dir = args.source_dir if args.source_dir else (workdir / "zips")
        zip_dir.mkdir(parents=True, exist_ok=True)
        ext_dir = workdir / "extracted"

        if not args.skip_tier1:
            keys_to_fetch = [
                k for k in UPSTREAM_SOURCES if not (args.no_v500 and k == "ne_500_countries_110")
            ]
            shp_paths: dict[str, pathlib.Path] = {}

            for key in keys_to_fetch:
                spec = UPSTREAM_SOURCES[key]
                zpath = zip_dir / spec["fname"]
                print(f"Syncing {key} -> {spec['fname']}...")
                download_direct(
                    spec["url"],
                    zpath,
                    spec["sha256"],
                    refresh_checksums=args.refresh_checksums,
                )
                shp_paths[key] = extract_zip_find_shp(zpath, ext_dir / key)

            manifest = build_tier1_manifest(
                shp_paths=shp_paths,
                workdir=workdir,
                zstd_level=args.zstd_level,
                max_bytes=args.max_bytes,
                include_v500=not args.no_v500,
                format_version=args.format_version,
            )
            manifest_path = workdir / "tier1_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            staged_out = workdir / "builtin-regions.rmx.zst"
            compile_res = run_defc(
                [
                    "--compile-manifest",
                    str(manifest_path),
                    "--out",
                    str(staged_out),
                    "--format-version",
                    str(args.format_version),
                ],
                args.defc_bin,
                env,
            )
            print(compile_res.stdout.strip())

            old_summary: dict[str, str] = {}
            old_datasets: dict[str, dict[str, str]] = {}
            if args.out.exists():
                old_insp = run_defc(["--inspect", str(args.out)], args.defc_bin, env)
                old_summary, old_datasets = parse_inspect_output(old_insp.stdout)

            new_insp = run_defc(["--inspect", str(staged_out)], args.defc_bin, env)
            new_summary, new_datasets = parse_inspect_output(new_insp.stdout)
            run_defc(["--verify", str(staged_out)], args.defc_bin, env)

            report_diff(old_summary, old_datasets, new_summary, new_datasets)

            if not args.dry_run:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                tmp_dst = args.out.with_name(f".{args.out.name}.tmp.{os.getpid()}")
                shutil.copyfile(staged_out, tmp_dst)
                os.replace(tmp_dst, args.out)
                print(f"\nAtomically updated {args.out} ({args.out.stat().st_size:,} bytes)")

        if args.tier2_dir is not None:
            args.tier2_dir.mkdir(parents=True, exist_ok=True)
            if args.tier2_presets.strip().lower() == "all":
                selected_presets = list(TIER2_PRESETS.keys())
            else:
                selected_presets = [p.strip() for p in args.tier2_presets.split(",") if p.strip()]
                unknown = [p for p in selected_presets if p not in TIER2_PRESETS]
                if unknown:
                    raise SystemExit(f"Unknown Tier 2 preset(s): {unknown}. Valid: {list(TIER2_PRESETS)}")

            for preset_name in selected_presets:
                key, ds_id, upstream_ver, extra = TIER2_PRESETS[preset_name]
                spec = TIER2_SOURCES[key]
                src_path = zip_dir / spec["fname"]
                print(f"Syncing Tier 2 {preset_name} ({key})...")
                download_direct(
                    spec["url"],
                    src_path,
                    spec["sha256"],
                    refresh_checksums=args.refresh_checksums,
                )
                fmt = spec.get("format", "shapefile")
                input_path = extract_zip_find_shp(src_path, ext_dir / key) if fmt == "shapefile" else src_path
                t2_manifest = {
                    "zstd_level": args.zstd_level,
                    "format_version": args.format_version,
                    "datasets": [
                        {
                            "kind": fmt,
                            "path": str(input_path),
                            "dataset_id": ds_id,
                            "upstream_version": upstream_ver,
                            **extra,
                        }
                    ],
                }
                mpath = workdir / f"{ds_id}.json"
                mpath.write_text(json.dumps(t2_manifest, indent=2), encoding="utf-8")
                out_pack = args.tier2_dir / f"{ds_id}.rmx.zst"
                staged_t2 = workdir / f"{ds_id}.rmx.zst"
                run_defc(
                    [
                        "--compile-manifest",
                        str(mpath),
                        "--out",
                        str(staged_t2),
                        "--format-version",
                        str(args.format_version),
                    ],
                    args.defc_bin,
                    env,
                )
                if not args.dry_run:
                    tmp_t2 = out_pack.with_name(f".{out_pack.name}.tmp.{os.getpid()}")
                    shutil.copyfile(staged_t2, tmp_t2)
                    os.replace(tmp_t2, out_pack)
                    print(f"Wrote Tier 2 pack {out_pack} ({out_pack.stat().st_size:,} bytes)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
