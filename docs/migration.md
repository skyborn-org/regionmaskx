# Migrating from `regionmask` to `regionmaskx`

`regionmaskx` preserves familiar `regionmask` workflows (`Regions`, `defined_regions`, `from_geopandas`, `mask`, `mask_3D`, `mask_3D_frac_approx`, `plot`, `plot_regions`, `flatten_3D_mask`) while eliminating C geospatial dependencies, offline download failures, and `float64` memory blowups.

## 1. Import & Offline Built-In Regions

In most scripts, migrating starts with changing the import:

```python
# Before
import regionmask

# After
import regionmaskx as regionmask  # or: import regionmaskx as rmx
```

All Tier 1 climate and Natural Earth datasets load **offline in `< 1 ms`** from the embedded `RMXR` v2 binary asset (`giorgi`, `srex`, `prudence`, `ar6.{all,land,ocean}`, `natural_earth_v5_1_2.*`, `natural_earth_v5_0_0.*`, and `natural_earth` alias) without `pooch`, `cartopy`, `geopandas`, or network access.

### Strict Lazy Imports

`import regionmaskx` only imports Python's standard library, `numpy`, and the compiled Rust extension `regionmaskx._regionmaskx_rs` (`~13.6 ms` startup). Heavy packages (`xarray`, `pandas`, `geopandas`, `shapely`, `matplotlib`, `cartopy`, `dask`) are imported lazily only when an API requiring them is called.

## 2. Default Mask Dtype (`int16` vs `float64` + `NaN`)

By default, `regionmask` returns `float64` masks with `NaN` outside polygons (`8` bytes per cell). `regionmaskx` defaults to compact `int16` with sentinel `-1` outside regions (`2` bytes per cell — **`4×` smaller**, automatically promoted to `int32` if region numbers exceed `int16` bounds).

If downstream code relies on `np.isnan(mask)` or `float64` NaN masking:

```python
# Drop-in float64 + NaN parity
m_f64 = regions.mask(lon, lat, dtype="float64")

# Or set globally for a session
regionmask.set_options(mask_dtype="float64")
```

For `mask_3D()`, `regionmaskx` returns `bool` (`1` byte per cell) by default, and supports `sparse=True` returning a CSR `SparseMask3D` object. On `drop=True`, `regionmaskx` pre-filters bounding boxes in Rust so empty regions never allocate dense `(nlat, nlon)` planes.

## 3. Replacing `.where(mask).weighted(cos_lat).mean()` with Fused Reductions

A common `regionmask` pattern materializes a full-tensor masked copy for every region:

```python
# Legacy pattern: creates full (time, lat, lon) copies per region
mask = countries.mask(ds["tas"])
china_ts = ds["tas"].where(mask == 0).weighted(np.cos(np.deg2rad(ds.lat))).mean(["lat", "lon"])
india_ts = ds["tas"].where(mask == 1).weighted(np.cos(np.deg2rad(ds.lat))).mean(["lat", "lon"])
```

In `regionmaskx`, replace this with fused Rayon-parallel reductions:

```python
sub = countries[["China", "India"]]
ts = sub.regional_mean(ds["tas"], weights="cos_lat")
# Also available: regional_sum, regional_count, regional_std, regional_var,
# regional_min, regional_max, regional_quantile
```

When reducing multiple variables or arrays on the same grid, compile the spatial plan once with `compile_reducer` or request multiple statistics in a single pass with `reduce_multi` / `regional_stats`:

```python
plan = sub.compile_reducer(ds, weights="cos_lat")
mean_tas = plan.mean(ds["tas"])
std_tas = plan.std(ds["tas"], ddof=1)
p95_tas = plan.quantile(ds["tas"], 0.95)

# Single-pass multi-statistic aggregation with valid coverage threshold
stats_ds = sub.regional_stats(
    ds["tas"],
    weights="cos_lat",
    stats=["mean", "std", "count", ("quantile", 0.9)],
    min_valid_frac=0.5,
)
```

For `xarray.Dataset` inputs, `sub.regional_mean(ds, weights="cos_lat")` automatically groups variables sharing identical spatial coordinates and compiles **one** `ReductionPlan` per grid group.

### Replacing `ds.groupby(mask_2D)` with `regions.groupby(...)`

Calling `ds.groupby(regions.mask(ds))` forces xarray to fall back to dense integer indexing across unmasked `-1` sentinel cells (`int16` default fill value, which eliminates `float64` NaN allocations during masking) and executes one separate Python reduction per group. Prefer `regions.groupby(...)` instead:

```python
gb = sub.groupby(ds["tas"], weights="cos_lat", min_valid_frac=0.5)
mean_ts = gb.mean()
p90_ts = gb.quantile(0.9)
summary = gb.agg(["mean", "std", "min", "max", "count"])
```

If you specifically need raw xarray `ds.groupby(mask_2D)` semantics (for example custom Python UDFs), filter out the `int16` `-1` unmasked sentinel explicitly before aggregating:

```python
mask_2d = regions.mask(ds["tas"])  # int16 with fill_value=-1 for unmasked cells
grouped = ds["tas"].where(mask_2d != -1).groupby(mask_2d)
```

## 4. Lazy Dask Streaming

When `data` is a Dask-backed `xarray.DataArray` or `xarray.Dataset`, `regional_mean`, `regional_sum`, and `regional_count` stream lazily via `dask.array.blockwise` / `map_blocks` across both leading chunks (`time`, `member`, `level`) and spatial chunks (`lat`, `lon`) without triggering eager `.compute()`. Note that `drop=True` is not supported on lazy Dask reductions because active regions depend on data/chunk evaluation; use `drop=False` (or pre-subset regions).

## 5. Exact `mask_3D_frac` vs `mask_3D_frac_approx`

`regionmask.mask_3D_frac_approx()` allocates a `10×10` supersampled grid (`100×` grid memory). `regionmaskx.mask_3D_frac()` computes **exact** analytical Sutherland–Hodgman polygon-cell overlap in either `"spherical"` (`y = sin(lat)`) or `"planar"` mode, supporting both `"float32"` and native `"float64"` (`< 1e-14` conservation), as well as 2D curvilinear quad cells. `mask_3D_frac_approx()` is retained as a drop-in alias that delegates to exact analytical `"planar"` mode.

## 6. Plotting, Closed Borders & Clipping

- `plot()` and `plot_regions()` fix `regionmask#317` by closing polygon rings (`PolyCollection(..., closed=True)`) and support `transform=` (`PR #530`).
- `clip_by_region(artist, region, *, transform=None)` clips Matplotlib / Cartopy artists (`contourf`, `pcolormesh`, `imshow`, `quiver`, `scatter`, collections) strictly lazily.
- Pure-Rust file loading via `Regions.from_file("regions.geojson")` or `Regions.from_file("regions.shp")` removes the runtime dependency on `geopandas` / `fiona` / `pyogrio` for standard GeoJSON and Shapefile inputs.
