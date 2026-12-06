# Curvilinear, Unstructured, and Native HEALPix Grids

Modern Earth-system models (ICON, MPAS, FV3, FESOM, IFS/OIFS, NextGEMS HEALPix) and satellite swaths use 2D curvilinear grids, 1D unstructured meshes, or hierarchical discrete global grids rather than 1D regular lat-lon axes. `regionmaskx` handles these natively in pure Rust.

## 1. Supported Grid Types & Auto-Detection

`regionmaskx` inspects NumPy arrays and `xarray.DataArray` / `xarray.Dataset` objects via CF metadata and coordinate conventions:

| Grid Family | Typical Coordinates / Attributes | Auto-Detection Support |
| :--- | :--- | :--- |
| **1D Rectilinear** | `lon`/`lat`, `longitude`/`latitude`, `axis="X"/"Y"`, `standard_name` | Native scanline Active Edge Table |
| **2D Curvilinear** | 2D `lon(y, x)` / `lat(y, x)` (e.g., POP, MOM6, WRF, rotated pole) | `8×8` tile bbox pruning + polygon interior fast-fill |
| **N-D Swath Grids** | `ndim >= 3` coords such as `(orbit, scan, pixel)` | Automatic flatten/reshape preserving NaN coordinates |
| **ICON** | `clon` / `clat` (including `units="radian"` / `"radians"`) | Automatic radian-to-degree conversion |
| **MPAS** | `lonCell` / `latCell` (radians or degrees) | Automatic coordinate & radian detection |
| **UGRID / UXarray** | `face_lon` / `face_lat`, `node_lon` / `node_lat` | Unstructured 1D spatial R-tree evaluation |
| **HEALPix** | `crs` / `grid_mapping` (`healpix_nside`, `nside`, `healpix_order`) or `cell_ids` (`xdggs`-style) | Pure-Rust nested quadtree engine (zero `lon`/`lat` materialization) |

For curvilinear, unstructured, and N-D swath inputs, non-finite (`NaN`) coordinates are safely masked to `fill_value` (`-1` for `int16`/`int32`, `NaN` for `float64`, `False` for `mask_3D`) rather than rejecting the grid.

## 2. 2D Curvilinear Grids & Quad-Cell Fractional Overlap

For 2D curvilinear grids, `regionmaskx` accelerates masking and fused reductions with `8×8` tile spatial coherence:

- **Empty-tile skip**: If the `8×8` tile bounding box hits zero candidate polygons in the R-tree, all `64` cells are skipped in O(1).
- **Polygon-interior fast-fill**: If all 4 tile bbox corners lie strictly inside a winning polygon part and zero exterior/hole edges intersect the tile bbox, all `64` cells are filled in a single pass.
- **Native 3D & reductions**: `mask_3D()` preserves overlapping regions natively in Rust, and `regional_mean` / `regional_sum` / `regional_count` / `regional_std` / `regional_var` / `regional_min` / `regional_max` / `regional_quantile` stream directly without `NotImplementedError` or Python `np.stack` loops.

```python
import numpy as np
import regionmaskx as rmx

ar6 = rmx.defined_regions.ar6.land
m3d = ar6.mask_3D(lon2d, lat2d)
plan = ar6.compile_reducer(lon2d, lat2d, weights="cos_lat")
curv_mean = plan.mean(field_3d)
```

For analytical fractional coverage on curvilinear quadrilateral cells, pass explicit `(nlat + 1, nlon + 1)` cell corners via `lon_b=` / `lat_b=` or let `regionmaskx` infer cell bounds automatically:

```python
frac = ar6.mask_3D_frac(lon2d, lat2d, lon_b=lon_corners, lat_b=lat_corners, area_mode="spherical")
```

## 3. Pure-Rust Native HEALPix Engine

`regionmaskx` implements standard Gorski et al. (2005) HEALPix geometry (`zoom <= 29`, `nside = 2**zoom`, `12 * nside**2` full-sky cells) in `regionmaskx-core` with **zero** `healpy` or C dependencies.

When masking full-sky `nest=True` or `nest=False` grids, the hierarchical nested quadtree starts at a coarse base level and descends recursively:

- **Subtree skip**: Coarse tiles whose conservative `(center, max_pixel_radius)` bounding box has zero R-tree polygon candidates skip `4^d` leaf cells in O(1).
- **Subtree fast-fill**: Coarse tiles wholly inside a single winning polygon (all boundary samples inside and zero polygon edges intersecting the tile bbox) fill `4^d` leaf cells in O(1).
- **Zero coordinate allocation**: A `zoom=10` full-sky grid (`12,582,912` cells) can be masked without allocating `~200 MiB` of temporary `lon`/`lat` `float64` coordinate arrays.

```python
import regionmaskx as rmx

ar6 = rmx.defined_regions.ar6.land

# Direct full-sky HEALPix mask (nside = 1024 -> 12,582,912 cells)
hp_mask = ar6.mask_healpix(nside=1024, nest=True)

# Subset of cell_ids (e.g., regional HEALPix cutout or xdggs Dataset)
sub_mask = ar6.mask_healpix(nside=1024, nest=True, cell_ids=cell_id_array)

# Or pass an xarray object carrying HEALPix crs / cell_ids metadata directly
ds_mask = ar6.mask(healpix_da)
```

To inspect pixel center coordinates directly in Python:

```python
lon_c, lat_c = rmx.healpix_centers(nside=64, nest=True)
```

## 4. Unstructured & Dask-Chunked Meshes

1D unstructured grids (`dims=("cell",)` or `unstructured=True`) support both eager NumPy/xarray arrays and Dask-chunked `cell` dimensions across `mask()`, `mask_3D()`, `compile_reducer()`, and all `regional_*` reductions:

```python
dask_unstr = icon_da.chunk({"time": 4, "cell": 65536})
mean_ts = ar6.regional_mean(dask_unstr, unstructured=True, weights="cos_lat")
```
