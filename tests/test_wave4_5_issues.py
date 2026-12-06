"""Comprehensive tests for Wave 4 & 5 issues (#37, #38, #39, #40, #41, #42)."""

from __future__ import annotations

import importlib
import math
import struct
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from regionmaskx import (
    BitpackedMask3D,
    ReductionPlan,
    Regions,
    clip_by_region,
    fill_coastal_halo,
    healpix_centers,
)
from regionmaskx import _regionmaskx_rs as _rs

EARTH_RADIUS_KM = 6_371.0088


def _box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
        dtype=np.float64,
    )


def _two_box_regions() -> Regions:
    return Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(20.0, 0.0, 30.0, 10.0)],
        numbers=[1, 2],
        names=["WestBox", "EastBox"],
        abbrevs=["WB", "EB"],
        iso_a3s=["WST", "EST"],
        metadata={"basin_group": ["Alpha", "Beta"]},
    )


def _wkb_polygon(coords: list[tuple[float, float]]) -> bytes:
    """Encode a simple single-ring 2D WKB Polygon (little-endian) without Shapely."""
    pts = b"".join(struct.pack("<dd", float(x), float(y)) for x, y in coords)
    return struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(coords)) + pts


# ---------------------------------------------------------------------------
# Issue #37: FlatGeobuf (.fgb), GeoArrow, and zero-GeoPandas GeoParquet
# ---------------------------------------------------------------------------


def test_fgb_roundtrip_and_bbox_pushdown_issue_37(tmp_path: Path) -> None:
    """#37: write_fgb_polygons + Regions.from_file('.fgb', bbox=...) Hilbert R-tree pruning."""
    features: list[tuple[list[list[list[tuple[float, float]]]], dict[str, str]]] = []
    for i in range(6):
        x0 = float(i * 20)
        ring = [
            (x0, 0.0),
            (x0 + 10.0, 0.0),
            (x0 + 10.0, 10.0),
            (x0, 10.0),
            (x0, 0.0),
        ]
        features.append(
            (
                [[ring]],
                {
                    "number": str(i + 1),
                    "name": f"Zone{i + 1}",
                    "abbrev": f"Z{i + 1}",
                    "iso_a3": f"I0{i + 1}",
                    "group": "even" if (i % 2 == 0) else "odd",
                },
            )
        )

    fgb_bytes = _rs.write_fgb_polygons(features, crs_epsg=4326, index_node_size=2)
    assert fgb_bytes[:8] == b"fgb\x03fgb\x00"

    fgb_path = tmp_path / "zones.fgb"
    fgb_path.write_bytes(fgb_bytes)

    regs_all = Regions.from_file(
        fgb_path,
        numbers="number",
        names="name",
        abbrevs="abbrev",
        iso_a3="iso_a3",
    )
    assert len(regs_all) == 6
    assert regs_all.crs == "EPSG:4326"
    # Packed Hilbert R-tree spatially reorders features; assert order-independently
    assert set(regs_all.numbers) == {1, 2, 3, 4, 5, 6}
    by_num = {
        num: (regs_all.names[idx], regs_all.abbrevs[idx], regs_all.metadata["group"][idx])
        for idx, num in enumerate(regs_all.numbers)
    }
    for i in range(6):
        num = i + 1
        assert by_num[num] == (f"Zone{num}", f"Z{num}", "even" if (i % 2 == 0) else "odd")

    # Spatial pushdown bbox selects only Zone2 ([20, 30]) and Zone3 ([40, 50])
    regs_sub = Regions.from_file(
        fgb_path,
        numbers="number",
        names="name",
        abbrevs="abbrev",
        iso_a3="iso_a3",
        bbox=(22.0, 2.0, 45.0, 8.0),
    )
    assert set(regs_sub.numbers) == {2, 3}
    assert set(regs_sub.abbrevs) == {"Z2", "Z3"}

    lon = np.array([5.0, 25.0, 45.0, 65.0], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)
    m_all = regs_all.mask(lon, lat)
    m_sub = regs_sub.mask(lon, lat)
    assert list(m_all[0]) == [1, 2, 3, 4]
    assert list(m_sub[0]) == [-1, 2, 3, -1]


def test_geoarrow_stream_and_array_ingestion_issue_37() -> None:
    """#37: Zero-copy GeoArrow WKB table ingestion via __arrow_c_stream__ and __arrow_c_array__."""
    pa = pytest.importorskip("pyarrow")

    wkb_col = pa.array(
        [
            _wkb_polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]),
            _wkb_polygon([(20.0, 0.0), (30.0, 0.0), (30.0, 10.0), (20.0, 10.0), (20.0, 0.0)]),
        ],
        type=pa.binary(),
    )
    geom_field = pa.field(
        "geometry",
        pa.binary(),
        metadata={
            b"ARROW:extension:name": b"geoarrow.wkb",
            b"ARROW:extension:metadata": b'{"crs":{"id":{"authority":"EPSG","code":4326}}}',
        },
    )
    schema = pa.schema(
        [
            pa.field("reg_id", pa.int64()),
            pa.field("reg_name", pa.string()),
            pa.field("reg_abbr", pa.string()),
            pa.field("iso", pa.string()),
            pa.field("tag", pa.string()),
            geom_field,
        ]
    )
    table = pa.table(
        {
            "reg_id": [10, 20],
            "reg_name": ["North", "South"],
            "reg_abbr": ["N", "S"],
            "iso": ["NTH", "STH"],
            "tag": ["t1", "t2"],
            "geometry": wkb_col,
        },
        schema=schema,
    )

    # pyarrow.Table exposes __arrow_c_stream__
    regs_stream = Regions.from_geoarrow(
        table,
        geom_col="geometry",
        number_col="reg_id",
        name_col="reg_name",
        abbrev_col="reg_abbr",
        iso_col="iso",
    )
    assert regs_stream.numbers == [10, 20]
    assert regs_stream.names == ["North", "South"]
    assert regs_stream.abbrevs == ["N", "S"]
    assert regs_stream.iso_a3s == ["NTH", "STH"]
    assert regs_stream.metadata["tag"] == ["t1", "t2"]
    assert "4326" in (regs_stream.crs or "")
    assert list(regs_stream.mask(np.array([5.0, 25.0]), np.array([5.0]))[0]) == [10, 20]

    # Single RecordBatch exposes __arrow_c_array__
    batch = table.to_batches()[0]
    regs_batch = Regions.from_geoarrow(
        batch,
        geom_col="geometry",
        number_col="reg_id",
        name_col="reg_name",
        abbrev_col="reg_abbr",
    )
    assert regs_batch.numbers == [10, 20]


def test_geoparquet_pyarrow_reader_issue_37(tmp_path: Path) -> None:
    """#37: Zero-GeoPandas GeoParquet ingestion via pyarrow.parquet."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    table = pa.table(
        {
            "id": [1, 2],
            "name": ["Alpha", "Beta"],
            "abbr": ["AL", "BT"],
            "geometry": pa.array(
                [
                    _wkb_polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]),
                    _wkb_polygon([(30.0, 0.0), (40.0, 0.0), (40.0, 10.0), (30.0, 10.0), (30.0, 0.0)]),
                ],
                type=pa.binary(),
            ),
        },
        schema=pa.schema(
            [
                pa.field("id", pa.int64()),
                pa.field("name", pa.string()),
                pa.field("abbr", pa.string()),
                pa.field("geometry", pa.binary()),
            ],
            metadata={
                b"geo": (
                    b'{"version":"1.0.0","primary_column":"geometry","columns":'
                    b'{"geometry":{"encoding":"WKB","crs":{"id":{"authority":"EPSG","code":4326}}}}}'
                )
            },
        ),
    )
    pq_path = tmp_path / "regions.parquet"
    pq.write_table(table, pq_path)

    regs = Regions.from_file(pq_path, numbers="id", names="name", abbrevs="abbr")
    assert regs.numbers == [1, 2]
    assert regs.names == ["Alpha", "Beta"]
    assert regs.crs == "EPSG:4326"
    assert list(regs.mask(np.array([5.0, 35.0]), np.array([5.0]))[0]) == [1, 2]

    regs_bbox = Regions.from_parquet(
        pq_path, numbers="id", names="name", abbrevs="abbr", bbox=(28.0, 0.0, 42.0, 10.0)
    )
    assert regs_bbox.numbers == [2]


def test_geoparquet_polars_optional_issue_37(tmp_path: Path) -> None:
    """#37: Polars Parquet DataFrame ingestion via Arrow C Stream when Polars is installed."""
    pl = pytest.importorskip("polars")

    df = pl.DataFrame(
        {
            "id": [5, 6],
            "name": ["P1", "P2"],
            "abbr": ["P1", "P2"],
            "geometry": [
                _wkb_polygon([(0.0, 0.0), (8.0, 0.0), (8.0, 8.0), (0.0, 8.0), (0.0, 0.0)]),
                _wkb_polygon([(12.0, 0.0), (20.0, 0.0), (20.0, 8.0), (12.0, 8.0), (12.0, 0.0)]),
            ],
        }
    )
    regs = Regions.from_geoarrow(
        df, geom_col="geometry", number_col="id", name_col="name", abbrev_col="abbr"
    )
    assert regs.numbers == [5, 6]
    assert list(regs.mask(np.array([4.0, 16.0]), np.array([4.0]))[0]) == [5, 6]


def test_geoarrow_duckdb_optional_issue_37() -> None:
    """#37: DuckDB spatial Arrow stream ingestion when duckdb is installed."""
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    wkb1 = _wkb_polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)])
    con.execute("CREATE TABLE t (id INT, name VARCHAR, abbr VARCHAR, geom BLOB)")
    con.execute("INSERT INTO t VALUES (1, 'Duck1', 'D1', ?)", [wkb1])
    rel = con.sql("SELECT id, name, abbr, geom FROM t")
    regs = Regions.from_geoarrow(
        rel.arrow(), geom_col="geom", number_col="id", name_col="name", abbrev_col="abbr"
    )
    assert regs.numbers == [1]
    assert int(regs.mask(np.array([5.0]), np.array([5.0]))[0, 0]) == 1


# ---------------------------------------------------------------------------
# Issue #38: Opt-in `.rmx` xarray accessor & strict lazy imports
# ---------------------------------------------------------------------------


def test_optin_xarray_accessor_and_lazy_import_issue_38() -> None:
    """#38 + #119: Lazy top-level import, warning-free opt-in .rmx registration, DataArray & Dataset parity."""
    xr = pytest.importorskip("xarray")
    repo_root = Path(__file__).resolve().parent.parent
    probe_code = (
        "import sys, regionmaskx\n"
        "heavy = ('xarray','pandas','geopandas','shapely','matplotlib','cartopy',"
        "'dask','pyarrow','polars','regionmaskx.xarray','regionmaskx.plot')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected eager imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # Opt-in import registers `.rmx` cleanly without warnings even across reload/re-register
    import regionmaskx.xarray as rmx_xr
    from regionmaskx import register_xarray_accessor

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        register_xarray_accessor()
        register_xarray_accessor(force=True)
        importlib.reload(rmx_xr)
    assert len(rec) == 0, [str(w.message) for w in rec]

    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 22.5, 27.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    vals = np.array([[1.0, 2.0, 10.0, 20.0], [3.0, 4.0, 30.0, np.nan]], dtype=np.float64)
    da = xr.DataArray(vals, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="tas")
    ds = xr.Dataset({"tas": da, "pr": da * 2.0})

    # #119 check: regions.mask(ds) & regions.mask_3D(ds) work directly on xr.Dataset
    m2_ds = regs.mask(ds)
    m3_ds = regs.mask_3D(ds)
    assert np.array_equal(m2_ds.values, regs.mask(da).values)
    assert np.array_equal(m3_ds.values, regs.mask_3D(da).values)

    # .rmx parity on DataArray
    assert np.array_equal(da.rmx.mask(regs).values, regs.mask(da).values)
    assert np.array_equal(da.rmx.mask_3D(regs).values, regs.mask_3D(da).values)
    assert np.allclose(da.rmx.mask_3D_frac(regs).values, regs.mask_3D_frac(da).values)
    assert np.allclose(da.rmx.mean(regs).values, regs.regional_mean(da).values)
    assert np.allclose(da.rmx.regional_sum(regs).values, regs.regional_sum(da).values)
    assert np.allclose(da.rmx.count(regs).values, regs.regional_count(da).values)
    assert np.allclose(da.rmx.std(regs).values, regs.regional_std(da).values)
    assert np.allclose(da.rmx.var(regs).values, regs.regional_var(da).values)
    assert np.allclose(da.rmx.min(regs).values, regs.regional_min(da).values)
    assert np.allclose(da.rmx.max(regs).values, regs.regional_max(da).values)
    assert np.allclose(da.rmx.quantile(regs, q=0.5).values, regs.regional_quantile(da, q=0.5).values)
    assert np.allclose(da.rmx.skew(regs).values, regs.regional_skew(da).values, equal_nan=True)
    assert np.allclose(da.rmx.kurtosis(regs).values, regs.regional_kurtosis(da).values, equal_nan=True)
    assert np.allclose(da.rmx.area_km2(regs).values, regs.regional_area_km2(da).values)
    assert np.allclose(da.rmx.argmax(regs)["value"].values, regs.regional_argmax(da)["value"].values)
    assert np.allclose(da.rmx.argmin(regs)["value"].values, regs.regional_argmin(da)["value"].values)
    assert np.allclose(
        da.rmx.stats(regs, ["mean", "count"])["mean"].values,
        regs.regional_stats(da, stats=["mean", "count"])["mean"].values,
    )
    assert np.allclose(
        da.rmx.compile_reducer(regs).mean(da).values,
        regs.regional_mean(da).values,
    )
    assert np.allclose(da.rmx.groupby(regs).mean().values, regs.regional_mean(da).values)

    # .rmx parity on Dataset
    assert np.array_equal(ds.rmx.mask(regs).values, m2_ds.values)
    ds_mean = ds.rmx.mean(regs)
    assert np.allclose(ds_mean["pr"].values, 2.0 * ds_mean["tas"].values)
    ds_halo = ds.rmx.fill_coastal_halo(iterations=1)
    assert np.isfinite(ds_halo["tas"].values[1, 3])


# ---------------------------------------------------------------------------
# Issue #39: Seamless inverted cartographic clipping & coastal halo fill
# ---------------------------------------------------------------------------


def test_clip_by_region_invert_matplotlib_and_cartopy_issue_39() -> None:
    """#39: Complementary invert=True clipping on Matplotlib Axes & Cartopy GeoAxes."""
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    # Region with a hole (outer [2..8]x[2..8], inner island [4..6]x[4..6])
    donut = {
        "type": "Polygon",
        "coordinates": [
            [[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0], [2.0, 2.0]],
            [[4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0], [4.0, 4.0]],
        ],
    }
    regs = Regions([donut], numbers=[1], names=["Donut"], abbrevs=["DNT"])

    fig, ax = plt.subplots(figsize=(2, 2), dpi=50)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 10.0)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    artist = ax.pcolormesh(
        np.array([0.0, 10.0]),
        np.array([0.0, 10.0]),
        np.array([[1.0]]),
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    clip_by_region(artist, regs, invert=True)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    plt.close(fig)

    h, w, _ = buf.shape
    # Corners (exterior of donut) and center (hole island) stay colored; ring body [2..8]\[4..6] is white/clipped
    corner_px = buf[2, 2, :3]
    center_px = buf[h // 2, w // 2, :3]
    ring_px = buf[int(h * 0.7), int(w * 0.5), :3]
    assert not np.all(corner_px == 255)
    assert not np.all(center_px == 255)
    assert np.all(ring_px == 255)

    # Cartopy GeoAxes smoke check when cartopy is available
    ccrs = pytest.importorskip("cartopy.crs")
    fig_c, ax_c = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()}, figsize=(2, 2), dpi=40)
    ax_c.set_extent([-20.0, 20.0, -20.0, 20.0], crs=ccrs.PlateCarree())
    mesh_c = ax_c.pcolormesh(
        np.linspace(-20.0, 20.0, 5),
        np.linspace(-20.0, 20.0, 5),
        np.ones((4, 4)),
        transform=ccrs.PlateCarree(),
    )
    clip_by_region(mesh_c, regs[1], invert=True)
    assert mesh_c.get_clip_path() is not None
    fig_c.canvas.draw()
    plt.close(fig_c)


def test_fill_coastal_halo_issue_39() -> None:
    """#39: fill_coastal_halo across ndarray f32/f64, MaskedArray, DataArray, Dataset, wrap_lon, connectivity."""
    xr = pytest.importorskip("xarray")
    arr_f64 = np.array(
        [
            [10.0, np.nan, np.nan, 20.0],
            [np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    # Regional 4-connectivity, 1 iter: (0,1) gets 10.0, (0,2) gets 20.0, (1,0) gets 10.0, (1,3) gets 20.0
    out_reg4 = fill_coastal_halo(arr_f64, iterations=1, wrap_lon=False, connectivity=4)
    assert out_reg4.dtype == np.float64
    assert np.isclose(out_reg4[0, 1], 10.0)
    assert np.isclose(out_reg4[0, 2], 20.0)
    assert np.isclose(out_reg4[1, 0], 10.0)
    assert np.isclose(out_reg4[1, 3], 20.0)
    assert np.isnan(out_reg4[1, 1])

    # 8-connectivity reaches diagonal (1,1) in 1 iteration
    out_reg8 = fill_coastal_halo(arr_f64, iterations=1, wrap_lon=False, connectivity=8)
    assert np.isclose(out_reg8[1, 1], 10.0)

    # Global longitudinal wrapping across col 0 <-> col -1
    wrap_arr = np.full((2, 4), np.nan, dtype=np.float32)
    wrap_arr[0, 0] = 42.0
    out_nowrap = fill_coastal_halo(wrap_arr, iterations=1, wrap_lon=False, connectivity=4)
    out_wrap = fill_coastal_halo(wrap_arr, iterations=1, wrap_lon=True, connectivity=4)
    assert out_wrap.dtype == np.float32
    assert np.isnan(out_nowrap[0, 3])
    assert np.isclose(out_wrap[0, 3], 42.0)

    # MaskedArray preserves MaskedArray type
    ma = np.ma.masked_invalid(arr_f64)
    out_ma = fill_coastal_halo(ma, iterations=2, wrap_lon=False, connectivity=8)
    assert isinstance(out_ma, np.ma.MaskedArray)
    assert not np.ma.is_masked(out_ma)

    # DataArray with transposed dims & auto-inferred global wrap_lon=True
    da = xr.DataArray(
        wrap_arr.T,
        dims=("lon", "lat"),
        coords={"lon": np.linspace(0.0, 355.0, 4), "lat": np.array([-10.0, 10.0])},
        name="sst",
        attrs={"units": "K"},
    )
    da_filled = fill_coastal_halo(da, iterations=1, connectivity=4)
    assert da_filled.dims == ("lon", "lat")
    assert da_filled.name == "sst"
    assert da_filled.attrs["units"] == "K"
    assert np.isclose(da_filled.sel(lon=355.0, lat=-10.0).values, 42.0)

    # Dataset preserves non-spatial 1D variables
    ds = xr.Dataset({"sst": da, "meta_1d": ("lat", [1.0, 2.0])})
    ds_filled = fill_coastal_halo(ds, iterations=1, connectivity=4)
    assert np.array_equal(ds_filled["meta_1d"].values, [1.0, 2.0])
    assert np.isclose(ds_filled["sst"].sel(lon=355.0, lat=-10.0).values, 42.0)

    with pytest.raises(ValueError):
        fill_coastal_halo(arr_f64, iterations=-1)
    with pytest.raises(ValueError):
        fill_coastal_halo(arr_f64, connectivity=6)


# ---------------------------------------------------------------------------
# Issue #40: Point-in-polygon, coastal snapping & table assignment
# ---------------------------------------------------------------------------


def test_mask_points_nearest_and_assign_regions_issue_40() -> None:
    """#40: mask_points, nearest_region, assign_regions across arrays, N-D, DataFrames, antimeridian, polar."""
    regs = _two_box_regions()

    # Inside, outside, coastal snap, cutoff, NaN
    lons = np.array([5.0, 10.5, 19.8, 15.0, np.nan], dtype=np.float64)
    lats = np.array([5.0, 5.0, 5.0, 5.0, 5.0], dtype=np.float64)

    strict, strict_d = regs.mask_points(lons, lats, return_distance=True)
    assert list(strict) == [1, -1, -1, -1, -1]
    assert strict_d[0] == 0.0
    assert np.all(np.isnan(strict_d[1:]))

    # 0.5 deg at lat=5 is ~55.38 km; 0.2 deg is ~22.15 km
    near, near_d = regs.nearest_region(
        lons, lats, max_distance_km=60.0, return_distance=True
    )
    assert list(near) == [1, 1, 2, -1, -1]
    assert near_d[0] == 0.0
    assert 40.0 < near_d[1] < 60.0
    assert 15.0 < near_d[2] < 30.0
    assert np.isnan(near_d[3]) and np.isnan(near_d[4])

    # N-D shape preservation + as_names / flag / float64 dtype
    lon_2d = np.array([[5.0, 25.0], [15.0, 10.2]])
    lat_2d = np.array([[5.0, 5.0], [5.0, 5.0]])
    names_2d = regs.nearest_region(lon_2d, lat_2d, max_distance_km=50.0, as_names=True)
    assert names_2d.shape == (2, 2)
    assert names_2d.tolist() == [["WestBox", "EastBox"], ["", "WestBox"]]

    f64_2d = regs.mask_points(lon_2d, lat_2d, dtype="float64")
    assert f64_2d.dtype == np.float64
    assert np.isclose(f64_2d[0, 0], 1.0) and np.isnan(f64_2d[1, 0])

    # Antimeridian wrap (lon=365 == 5) and polar cap check
    assert int(regs.mask_points(np.array([365.0]), np.array([5.0]))[0]) == 1
    polar_reg = Regions(
        [np.array([[-180.0, 80.0], [180.0, 80.0], [180.0, 90.0], [-180.0, 90.0], [-180.0, 80.0]])],
        numbers=[9],
        names=["NorthCap"],
        abbrevs=["NC"],
    )
    assert int(polar_reg.mask_points(np.array([45.0]), np.array([85.0]))[0]) == 9

    # Dict / Mapping table auto-detection
    tbl_dict = {"longitude": [5.0, 10.1, 50.0], "latitude": [5.0, 5.0, 5.0]}
    out_dict = regs.assign_regions(
        tbl_dict, col="reg", distance_col="dist_km", nearest=True, max_distance_km=30.0
    )
    assert "reg" not in tbl_dict
    assert list(out_dict["reg"]) == [1, 1, -1]
    assert out_dict["dist_km"][0] == 0.0
    assert 0.0 < out_dict["dist_km"][1] < 30.0
    assert np.isnan(out_dict["dist_km"][2])

    # Projected CRS auto-enables planar_metric=True
    proj_reg = Regions(
        [_box(0.0, 0.0, 1000.0, 1000.0)],
        numbers=[1],
        crs="EPSG:3857",
    )
    pid, pdist = proj_reg.nearest_region(
        np.array([500.0, 1500.0]), np.array([500.0, 500.0]), return_distance=True
    )
    assert list(pid) == [1, 1]
    assert np.isclose(pdist[0], 0.0)
    assert np.isclose(pdist[1], 500.0)  # Euclidean distance in EPSG:3857 coordinate units (m)


def test_assign_regions_pandas_issue_40() -> None:
    """#40: assign_regions on pandas.DataFrame returns shallow copy without mutating input."""
    pd = pytest.importorskip("pandas")
    regs = _two_box_regions()
    df = pd.DataFrame({"x": [5.0, 19.8, 80.0], "y": [5.0, 5.0, 5.0]})
    out = regs.assign_regions(
        df, col="region_name", distance_col="dist_km", nearest=True, max_distance_km=30.0, as_names=True
    )
    assert "region_name" not in df.columns
    assert list(out["region_name"]) == ["WestBox", "EastBox", ""]
    assert out["dist_km"].iloc[0] == 0.0
    assert 0.0 < out["dist_km"].iloc[1] < 30.0
    assert np.isnan(out["dist_km"].iloc[2])


def test_assign_regions_polars_and_pyarrow_issue_40() -> None:
    """#40: assign_regions on pyarrow.Table and polars.DataFrame when installed."""
    regs = _two_box_regions()
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table({"lon": [5.0, 25.0], "lat": [5.0, 5.0]})
    out_pa = regs.assign_regions(tbl, col="reg", distance_col="dist_km")
    assert out_pa["reg"].to_pylist() == [1, 2]
    assert out_pa["dist_km"].to_pylist() == [0.0, 0.0]

    pl = pytest.importorskip("polars")
    df_pl = pl.DataFrame({"lon": [5.0, 25.0], "lat": [5.0, 5.0]})
    out_pl = regs.assign_regions(df_pl, col="reg", distance_col="dist_km")
    assert out_pl["reg"].to_list() == [1, 2]


# ---------------------------------------------------------------------------
# Issue #41: ReductionPlan persistence (mmap RMXP) & BitpackedMask3D binding
# ---------------------------------------------------------------------------


def test_reduction_plan_save_load_mmap_and_bitpacked_compile_issue_41(tmp_path: Path) -> None:
    """#41: RMXP v1 save/load(mmap=True/False), corruption detection, BitpackedMask3D.compile_reducer."""
    xr = pytest.importorskip("xarray")
    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 22.5, 27.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    data = xr.DataArray(
        np.array(
            [
                [[1.0, 2.0, 10.0, 20.0], [3.0, 9.0, 30.0, 90.0]],
                [[2.0, 4.0, 5.0, 15.0], [6.0, 18.0, 25.0, np.nan]],
            ],
            dtype=np.float64,
        ),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        name="var",
    )

    plan = regs.compile_reducer(data, weights="cos_lat")
    rmxp_path = tmp_path / "plan.rmxp"
    plan.save(rmxp_path)
    assert rmxp_path.exists()

    for use_mmap in (True, False):
        loaded = ReductionPlan.load(rmxp_path, mmap=use_mmap)
        assert loaded.numbers == plan.numbers
        assert loaded.names == plan.names
        assert loaded.abbrevs == plan.abbrevs
        assert loaded.grid_kind == plan.grid_kind
        assert loaded.grid_shape == plan.grid_shape
        assert np.allclose(loaded.mean(data).values, plan.mean(data).values, equal_nan=True)
        assert np.allclose(loaded.skew(data).values, plan.skew(data).values, equal_nan=True)
        assert np.allclose(loaded.kurtosis(data).values, plan.kurtosis(data).values, equal_nan=True)
        assert np.allclose(loaded.argmax(data)["lon"].values, plan.argmax(data)["lon"].values, equal_nan=True)
        assert np.allclose(loaded.argmin(data)["index"].values, plan.argmin(data)["index"].values, equal_nan=True)

    # Corruption detection via BLAKE3 checksum & truncation
    raw = bytearray(rmxp_path.read_bytes())
    corrupt_path = tmp_path / "corrupt.rmxp"
    raw_flipped = bytearray(raw)
    raw_flipped[len(raw_flipped) // 2] ^= 0xFF
    corrupt_path.write_bytes(bytes(raw_flipped))
    with pytest.raises(ValueError):
        ReductionPlan.load(corrupt_path, mmap=True)
    with pytest.raises(ValueError):
        ReductionPlan.load(corrupt_path, mmap=False)

    trunc_path = tmp_path / "trunc.rmxp"
    trunc_path.write_bytes(bytes(raw[:-10]))
    with pytest.raises(ValueError):
        ReductionPlan.load(trunc_path, mmap=True)

    # BitpackedMask3D.compile_reducer & ReductionPlan.from_bitpacked_mask parity
    bp = regs.mask_3D(data, drop=False, bitpacked=True)
    assert isinstance(bp, BitpackedMask3D)
    plan_ref = regs.compile_reducer(data, weights="cos_lat")
    plan_bp = bp.compile_reducer(weights="cos_lat")
    assert np.allclose(plan_bp.mean(data).values, plan_ref.mean(data).values)
    assert np.allclose(plan_bp.std(data).values, plan_ref.std(data).values)
    assert np.allclose(plan_bp.area_km2(data).values, plan_ref.area_km2(data).values)

    # Raw uint8 array path
    plan_raw = ReductionPlan.from_bitpacked_mask(
        bp.data,
        n_regions=len(regs),
        region_numbers=regs.numbers,
        lat=lat,
        cos_lat=True,
    )
    assert np.allclose(plan_raw.mean(data.values), plan_ref.mean(data).values)


# ---------------------------------------------------------------------------
# Issue #42: Higher moments (skew, kurtosis), argmin/argmax, and exact area_km2
# ---------------------------------------------------------------------------


def _weighted_skew_kurtosis_ref(vals: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    fin = np.isfinite(vals) & np.isfinite(weights) & (weights > 0.0)
    x = vals[fin]
    w = weights[fin]
    if x.size < 3:
        return math.nan, math.nan
    w_sum = float(np.sum(w))
    mu = float(np.sum(w * x) / w_sum)
    dx = x - mu
    m2 = float(np.sum(w * dx**2))
    if m2 <= 0.0:
        return math.nan, math.nan
    var = m2 / w_sum
    m3 = float(np.sum(w * dx**3))
    skew = (m3 / w_sum) / (var**1.5)
    if x.size < 4:
        return skew, math.nan
    m4 = float(np.sum(w * dx**4))
    kurt = (m4 / w_sum) / (var**2) - 3.0
    return skew, kurt


def test_higher_moments_skew_and_kurtosis_issue_42() -> None:
    """#42: Exact weighted skew & excess kurtosis parity + fused stats + Dask."""
    xr = pytest.importorskip("xarray")
    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 22.5, 27.5], dtype=np.float64)
    lat = np.array([2.0, 8.0], dtype=np.float64)
    # WestBox: 4 valid cells; EastBox: 3 valid cells + 1 NaN -> skew defined, kurtosis NaN!
    arr = np.array([[1.0, 2.0, 10.0, 20.0], [4.0, 16.0, 50.0, np.nan]], dtype=np.float64)
    da = xr.DataArray(arr, dims=("lat", "lon"), coords={"lat": lat, "lon": lon}, name="v")

    skew_xr = regs.regional_skew(da, weights="cos_lat")
    kurt_xr = regs.regional_kurtosis(da, weights="cos_lat")

    cos_w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], arr.shape)
    exp_s0, exp_k0 = _weighted_skew_kurtosis_ref(arr[:, :2].ravel(), cos_w[:, :2].ravel())
    exp_s1, exp_k1 = _weighted_skew_kurtosis_ref(arr[:, 2:].ravel(), cos_w[:, 2:].ravel())

    assert np.isclose(skew_xr.values[0], exp_s0)
    assert np.isclose(skew_xr.values[1], exp_s1)
    assert np.isclose(kurt_xr.values[0], exp_k0)
    assert np.isnan(kurt_xr.values[1])

    # Fused multi-stat pass + RegionGroupBy parity
    stats_ds = regs.regional_stats(
        da, weights="cos_lat", stats=["mean", "std", "skew", "kurtosis", "argmin", "argmax"]
    )
    assert np.allclose(stats_ds["skew"].values, skew_xr.values, equal_nan=True)
    assert np.allclose(stats_ds["kurtosis"].values, kurt_xr.values, equal_nan=True)
    gb = regs.groupby(da, weights="cos_lat")
    assert np.allclose(gb.skew().values, skew_xr.values, equal_nan=True)
    assert np.allclose(gb.kurtosis().values, kurt_xr.values, equal_nan=True)

    # Dask multi-spatial-chunk lazy support when dask is installed
    dask = pytest.importorskip("dask")
    pytest.importorskip("dask.array")
    lazy_sk = regs.regional_skew(da.chunk({"lat": 1, "lon": 2}), weights="cos_lat")
    assert dask.is_dask_collection(lazy_sk.data)
    assert np.allclose(lazy_sk.compute().values, skew_xr.values, equal_nan=True)


def test_argmin_argmax_across_grid_types_issue_42() -> None:
    """#42: regional_argmin/argmax across rectilinear, transposed, curvilinear, unstructured, HEALPix, min_valid_frac."""
    xr = pytest.importorskip("xarray")
    regs = _two_box_regions()
    lon = np.array([2.5, 7.5, 22.5, 27.5], dtype=np.float64)
    lat = np.array([2.0, 8.0], dtype=np.float64)
    arr = np.array([[5.0, 1.0, 20.0, 20.0], [9.0, 1.0, np.nan, 7.0]], dtype=np.float64)
    da = xr.DataArray(arr, dims=("lat", "lon"), coords={"lat": lat, "lon": lon})

    # Rectilinear + tie-breaking (WestBox min=1.0 at (row=0,col=1) -> flat idx 1, not idx 5; EastBox max=20.0 at idx 2)
    amin = regs.regional_argmin(da)
    amax = regs.regional_argmax(da)
    assert list(amin["value"].values) == [1.0, 7.0]
    assert list(amin["index"].values) == [1.0, 7.0]
    assert list(amin["lat_index"].values) == [0.0, 1.0]
    assert list(amin["lon_index"].values) == [1.0, 3.0]
    assert np.allclose(amin["lon"].values, [7.5, 27.5])
    assert np.allclose(amin["lat"].values, [2.0, 8.0])

    assert list(amax["value"].values) == [9.0, 20.0]
    assert list(amax["index"].values) == [4.0, 2.0]
    assert np.allclose(amax["lon"].values, [2.5, 22.5])
    assert np.allclose(amax["lat"].values, [8.0, 2.0])

    # Transposed DataArray (lon, lat) maps back to identical geographic coordinates
    da_T = da.transpose("lon", "lat")
    amax_T = regs.regional_argmax(da_T)
    assert np.allclose(amax_T["value"].values, amax["value"].values)
    assert np.allclose(amax_T["lon"].values, amax["lon"].values)
    assert np.allclose(amax_T["lat"].values, amax["lat"].values)

    # min_valid_frac failure -> NaN values and NaN coords/indices (EastBox has 3/4 = 0.75 valid)
    amax_mvf = regs.regional_argmax(da, min_valid_frac=0.9)
    assert np.isclose(amax_mvf["value"].values[0], 9.0)
    assert np.isnan(amax_mvf["value"].values[1])
    assert np.isnan(amax_mvf["index"].values[1])
    assert np.isnan(amax_mvf["lon"].values[1])
    assert np.isnan(amax_mvf["lat"].values[1])

    # Curvilinear 2D
    lon2d, lat2d = np.meshgrid(lon, lat)
    c_max = regs.regional_argmax(arr, lon2d, lat2d)
    assert isinstance(c_max, dict)
    assert np.allclose(c_max["lon"], [2.5, 22.5])
    assert np.allclose(c_max["lat"], [8.0, 2.0])

    # Unstructured 1D
    u_lon = np.array([3.0, 7.0, 24.0, 28.0])
    u_lat = np.array([3.0, 7.0, 3.0, 7.0])
    u_val = np.array([11.0, 33.0, 44.0, 22.0])
    u_max = regs.regional_argmax(u_val, u_lon, u_lat, unstructured=True)
    assert "lat_index" not in u_max
    assert np.allclose(u_max["value"], [33.0, 44.0])
    assert np.allclose(u_max["lon"], [7.0, 24.0])
    assert np.allclose(u_max["index"], [1.0, 2.0])

    # HEALPix
    nside = 4
    hp_lon, hp_lat = healpix_centers(nside, nest=True)
    hp_da = xr.DataArray(
        np.arange(hp_lon.size, dtype=np.float64),
        dims=("cell",),
        attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "healpix_order": "nested"},
    )
    global_reg = Regions(
        [_box(-180.0, -90.0, 180.0, 90.0)],
        numbers=[1],
        names=["Globe"],
        abbrevs=["GLB"],
    )
    hp_max = global_reg.regional_argmax(hp_da)
    idx_hp = int(hp_max["index"].values[0])
    assert np.isclose(hp_max["lon"].values[0], hp_lon[idx_hp])
    assert np.isclose(hp_max["lat"].values[0], hp_lat[idx_hp])


def test_regional_area_km2_global_curvilinear_and_data_aware_issue_42() -> None:
    """#42: Exact spherical Earth area (4*pi*R^2), curvilinear quad, and data-aware NaN masking."""
    xr = pytest.importorskip("xarray")
    earth_area_km2 = 4.0 * math.pi * EARTH_RADIUS_KM**2
    global_reg = Regions(
        [_box(-180.0, -90.0, 180.0, 90.0)],
        numbers=[1],
        names=["Globe"],
        abbrevs=["GLB"],
    )

    # 1. Global rectilinear sum matches 4*pi*R^2 within 1e-6 relative
    lon = np.arange(-179.0, 180.0, 2.0, dtype=np.float64)
    lat = np.arange(-89.0, 90.0, 2.0, dtype=np.float64)
    rect_area = global_reg.regional_area_km2(lon, lat)
    assert np.isclose(rect_area[0], earth_area_km2, rtol=1e-6)

    # 2. Global HEALPix sum matches 4*pi*R^2 within 1e-10 relative
    nside = 4
    hp_da = xr.DataArray(
        np.ones(12 * nside * nside, dtype=np.float64),
        dims=("cell",),
        attrs={"grid_mapping_name": "healpix", "healpix_nside": nside, "healpix_order": "nested"},
    )
    hp_area = global_reg.regional_area_km2(hp_da)
    assert np.isclose(hp_area.values[0], earth_area_km2, rtol=1e-10)

    # 3. Curvilinear quad area matches rectilinear area on a lat/lon mesh
    lon2d, lat2d = np.meshgrid(lon, lat)
    curvi_area = global_reg.regional_area_km2(lon2d, lat2d)
    assert np.isclose(curvi_area[0], earth_area_km2, rtol=1e-4)

    # 4. Data-aware NaN masking reduces area to finite cells only
    regs = _two_box_regions()
    sub_lon = np.array([2.5, 7.5, 12.5, 17.5, 22.5, 27.5], dtype=np.float64)
    sub_lat = np.array([2.5, 7.5], dtype=np.float64)
    static_area = regs.regional_area_km2(sub_lon, sub_lat)
    # Mask out 1 of 2 lat rows in EastBox -> exact area drops accordingly
    da = xr.DataArray(
        np.array(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0, np.nan, np.nan],
            ],
            dtype=np.float64,
        ),
        dims=("lat", "lon"),
        coords={"lat": sub_lat, "lon": sub_lon},
    )
    valid_area = regs.regional_area_km2(da)
    assert np.isclose(valid_area.values[0], static_area[0])
    assert 0.45 * static_area[1] < valid_area.values[1] < 0.55 * static_area[1]

    # Fractional area matches analytical spherical box area closely
    frac_area = regs.regional_area_km2(sub_lon, sub_lat, fractional=True)
    assert np.allclose(frac_area, static_area)
