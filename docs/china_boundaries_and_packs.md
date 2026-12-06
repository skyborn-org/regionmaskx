# China Standard Boundaries, Custom Packs, and Cartography

`regionmaskx` cleanly separates **scientific WGS-84 masking** from **cartographic map presentation** and provides a pure-Rust pipeline for compiling, distributing, and loading custom boundary packs (including China administrative divisions and standard map layouts) without `GDAL` or `GeoPandas`.

## 1. Scientific WGS-84 Masking vs. Cartographic Presentation

- **Area Masking (`mask`, `mask_3D`, `mask_3D_frac`, `regional_*`)**: Always evaluates closed area polygons in WGS-84 (or the dataset's declared geographic coordinate frame). Cartographic inset frames or Nine-Dash Line polylines must never alter gridded area averages or cell counts.
- **Cartographic Helpers (`plot.py`)**: Strictly lazy Matplotlib/Cartopy helpers keep visual map styling independent of numerical masking:
  - `add_mini_axes(ax, bounds=(0.76, 0.03, 0.22, 0.28), extent=(105.0, 123.0, 2.0, 24.0))`: creates a South China Sea / regional inset axes inheriting the parent Cartopy projection.
  - `add_nine_dash_line(ax, segments=None, *, review_number=None, transform=None)`: draws Nine-Dash Line polyline segments (plus optional map approval / review number annotation) using `LineCollection`.
  - `clip_by_region(artist, region, *, transform=None)`: clips Matplotlib or Cartopy artists (`contourf`, `pcolormesh`, `imshow`, `quiver`, `scatter`, collections) to a selected `Regions` or `_OneRegion` boundary path.

```python
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import regionmaskx as rmx

china = rmx.defined_regions.natural_earth.countries_110[["China"]]
fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
ax.coastlines(linewidth=0.6)

# Clip a contoured field cleanly to the boundary
cf = ax.contourf(lon, lat, field, transform=ccrs.PlateCarree())
rmx.clip_by_region(cf, china, transform=ccrs.PlateCarree())

# Add South China Sea inset and Nine-Dash Line cartographic overlay
mini = rmx.add_mini_axes(ax)
rmx.add_nine_dash_line(mini, review_number="GS(2024)0000")
```

## 2. Pure-Rust `WGS-84 <-> GCJ-02` Coordinate Transforms

`regionmaskx` includes vectorized, GIL-released Rust bindings for `gcj02_to_wgs84` and `wgs84_to_gcj02`, supporting both scalar floats and NumPy arrays with `< 1e-7°` round-trip precision:

```python
import regionmaskx as rmx

wgs_lon, wgs_lat = rmx.gcj02_to_wgs84(116.403376, 39.918058)
gcj_lon, gcj_lat = rmx.wgs84_to_gcj02(wgs_lon, wgs_lat)
```

## 3. Compiling Custom Boundary Packs (`compile_pack`)

Custom boundary datasets (e.g., provincial, municipal, or county polygons with `adcode` identifiers) can be compiled from GeoJSON or Shapefile into deterministic, BLAKE3-verified **`RMXR` v2** `.rmx.zst` bundles using `compile_pack`:

```python
import regionmaskx as rmx

rmx.compile_pack(
    "china_provinces_gcj02.geojson",
    "china_provinces.rmx.zst",
    dataset_id="china.provinces",
    upstream_version="2024.1",
    gcj02_to_wgs84=True,
    number_col="adcode",
    name_col="name",
    abbrev_col="abbrev",
)

provinces = rmx.Regions.from_pack("china_provinces.rmx.zst", dataset_id="china.provinces")
```

### Handling Duplicate Administrative Names

County- and district-level datasets frequently contain duplicate names across different provinces or cities (for example, `"朝阳区"` in both Beijing and Changchun). `regionmaskx` automatically detects collisions and raises a formatted disambiguation table showing exact `idx`, `number` (e.g., `adcode`), `abbrev`, and `iso_a3` so callers can select unambiguously without silent overwrites:

```python
# Ambiguous name raises KeyError with formatted disambiguation table
# Unique number (adcode) or abbrev resolves in O(1):
bj_cy = provinces[110105]
```

## 4. `REGIONMASKX_DATA_DIR` & `regionmaskx.data_providers` Plugins

External packs can be discovered in two ways without modifying the core wheel:

1. **Runtime data directory override**: Set `REGIONMASKX_DATA_DIR=/path/to/packs` or call `rmx.set_options(data_dir="/path/to/packs")` to load `<dataset_id>.rmx.zst` or `overlay.rmx.zst` bundles automatically.
2. **Provider plugins**: Register an entry point under the `"regionmaskx.data_providers"` group in a separate package's `pyproject.toml`, or register dynamically at runtime:

```python
rmx.register_provider(
    "china_provinces",
    lambda: rmx.Regions.from_pack("china_provinces.rmx.zst", dataset_id="china.provinces"),
)
provinces = rmx.defined_regions.china_provinces
```
