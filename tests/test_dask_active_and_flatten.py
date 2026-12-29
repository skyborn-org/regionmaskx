"""Tests for Rust active-region discovery, lazy Dask Dataset/drop=True masking, and lazy flatten_3D_mask."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import regionmaskx as rmx
from regionmaskx.coords import is_dask_collection


def _box(x0: float, y0: float, x1: float, y1: float) -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    }


def _sample_regions() -> rmx.Regions:
    return rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(100.0, 50.0, 110.0, 60.0),  # inactive on local [-5, 25] x [-5, 15] grid
            _box(12.0, 0.0, 22.0, 10.0),
        ],
        numbers=[10, 20, 30],
        names=["Region A", "Region Far", "Region C"],
        abbrevs=["RA", "RF", "RC"],
    )


def _assert_3d_parity(lazy_da: object, eager_da: object, *, rtol: float = 0.0) -> None:
    dask = pytest.importorskip("dask")
    assert dask.is_dask_collection(lazy_da)
    computed = lazy_da.compute()  # type: ignore[attr-defined]
    assert computed.dims == eager_da.dims  # type: ignore[attr-defined]
    assert computed.dtype == eager_da.dtype  # type: ignore[attr-defined]
    np.testing.assert_array_equal(
        computed.coords["region"].values, eager_da.coords["region"].values  # type: ignore[attr-defined]
    )
    np.testing.assert_array_equal(
        computed.coords["abbrevs"].values, eager_da.coords["abbrevs"].values  # type: ignore[attr-defined]
    )
    np.testing.assert_array_equal(
        computed.coords["names"].values, eager_da.coords["names"].values  # type: ignore[attr-defined]
    )
    if rtol > 0.0:
        np.testing.assert_allclose(computed.values, eager_da.values, rtol=rtol, atol=1e-6)  # type: ignore[attr-defined]
    else:
        np.testing.assert_array_equal(computed.values, eager_da.values)  # type: ignore[attr-defined]


def test_is_dask_collection_dataset_and_cold_import() -> None:
    xr = pytest.importorskip("xarray")
    da = pytest.importorskip("dask.array")

    lon = np.linspace(0.0, 10.0, 6)
    lat = np.linspace(0.0, 10.0, 4)
    np_da = xr.DataArray(np.zeros((4, 6)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon})
    dask_da = np_da.chunk({"lat": 2, "lon": 3})
    np_ds = xr.Dataset({"v": np_da})
    dask_ds = xr.Dataset({"v": dask_da})
    mixed_ds = xr.Dataset({"v1": np_da, "v2": dask_da})

    assert not is_dask_collection(np_da)
    assert is_dask_collection(dask_da)
    assert not is_dask_collection(np_ds)
    assert is_dask_collection(dask_ds)
    assert is_dask_collection(mixed_ds)
    assert is_dask_collection(da.zeros((4, 6), chunks=(2, 3)))

    code = (
        "import json, sys, regionmaskx; "
        "loaded = [m for m in ('dask', 'xarray') if m in sys.modules]; "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout.strip()) == []


@pytest.mark.parametrize("as_dataset", [False, True])
@pytest.mark.parametrize("drop", [True, False])
def test_dask_rectilinear_mask_3d_and_frac_parity(as_dataset: bool, drop: bool) -> None:
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")

    regs = _sample_regions()
    lon = np.linspace(-2.0, 24.0, 14)
    lat = np.linspace(-2.0, 12.0, 8)
    eager_da = xr.DataArray(
        np.zeros((2, 8, 14), dtype=np.float32),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
    )
    eager_obj = xr.Dataset({"temp": eager_da}) if as_dataset else eager_da
    lazy_obj = eager_obj.chunk({"time": 1, "lat": 4, "lon": 7})

    # 2D mask
    lazy_2d = regs.mask(lazy_obj)
    eager_2d = regs.mask(eager_obj)
    assert dask.is_dask_collection(lazy_2d)
    assert lazy_2d.chunksizes == {"lat": (4, 4), "lon": (7, 7)}
    np.testing.assert_array_equal(lazy_2d.compute().values, eager_2d.values)
    assert lazy_2d.attrs["standard_name"] == eager_2d.attrs["standard_name"]

    # 3D boolean mask
    lazy_3d = regs.mask_3D(lazy_obj, drop=drop)
    eager_3d = regs.mask_3D(eager_obj, drop=drop)
    assert lazy_3d.chunksizes["lat"] == (4, 4)
    assert lazy_3d.chunksizes["lon"] == (7, 7)
    _assert_3d_parity(lazy_3d, eager_3d)

    # 3D boolean mask with min_frac
    lazy_mf = regs.mask_3D(lazy_obj, drop=drop, min_frac=0.25)
    eager_mf = regs.mask_3D(eager_obj, drop=drop, min_frac=0.25)
    assert lazy_mf.chunksizes["lat"] == (4, 4)
    assert lazy_mf.chunksizes["lon"] == (7, 7)
    _assert_3d_parity(lazy_mf, eager_mf)

    # 3D fractional mask (float32 and float64)
    for dt in ("float32", "float64"):
        lazy_frac = regs.mask_3D_frac(lazy_obj, drop=drop, dtype=dt)
        eager_frac = regs.mask_3D_frac(eager_obj, drop=drop, dtype=dt)
        assert lazy_frac.chunksizes["lat"] == (4, 4)
        assert lazy_frac.chunksizes["lon"] == (7, 7)
        _assert_3d_parity(lazy_frac, eager_frac, rtol=1e-5)


@pytest.mark.parametrize("as_dataset", [False, True])
def test_dask_curvilinear_unstructured_healpix_drop_true(as_dataset: bool) -> None:
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")

    regs = _sample_regions()
    lon1d = np.linspace(-2.0, 24.0, 12)
    lat1d = np.linspace(-2.0, 12.0, 8)
    lon2d, lat2d = np.meshgrid(lon1d, lat1d)

    # Curvilinear
    curv_da = xr.DataArray(
        np.zeros((8, 12), dtype=np.float32),
        dims=("y", "x"),
        coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)},
    )
    curv_eager = xr.Dataset({"v": curv_da}) if as_dataset else curv_da
    curv_lazy = curv_eager.chunk({"y": 4, "x": 6})

    c_m2 = regs.mask(curv_lazy)
    assert dask.is_dask_collection(c_m2)
    assert c_m2.chunksizes == {"y": (4, 4), "x": (6, 6)}
    np.testing.assert_array_equal(c_m2.compute().values, regs.mask(curv_eager).values)

    c_m3 = regs.mask_3D(curv_lazy, drop=True)
    assert c_m3.chunksizes["y"] == (4, 4)
    assert c_m3.chunksizes["x"] == (6, 6)
    _assert_3d_parity(c_m3, regs.mask_3D(curv_eager, drop=True))

    c_mf = regs.mask_3D_frac(curv_lazy, drop=True, dtype="float64")
    assert c_mf.chunksizes["y"] == (4, 4)
    assert c_mf.chunksizes["x"] == (6, 6)
    _assert_3d_parity(c_mf, regs.mask_3D_frac(curv_eager, drop=True, dtype="float64"), rtol=1e-6)

    # Unstructured
    unstr_da = xr.DataArray(
        np.zeros(lon2d.size, dtype=np.float32),
        dims=("cell",),
        coords={"lon": ("cell", lon2d.ravel()), "lat": ("cell", lat2d.ravel())},
    )
    unstr_eager = xr.Dataset({"v": unstr_da}) if as_dataset else unstr_da
    unstr_lazy = unstr_eager.chunk({"cell": 24})

    u_m2 = regs.mask(unstr_lazy, unstructured=True)
    assert dask.is_dask_collection(u_m2)
    assert u_m2.chunksizes == {"cell": (24, 24, 24, 24)}
    np.testing.assert_array_equal(u_m2.compute().values, regs.mask(unstr_eager, unstructured=True).values)

    u_m3 = regs.mask_3D(unstr_lazy, drop=True, unstructured=True)
    assert u_m3.chunksizes["cell"] == (24, 24, 24, 24)
    _assert_3d_parity(u_m3, regs.mask_3D(unstr_eager, drop=True, unstructured=True))

    # HEALPix
    nside = 4
    n_pix = 12 * nside * nside
    hp_da = xr.DataArray(
        np.zeros(n_pix, dtype=np.float32),
        dims=("cell",),
        coords={"cell": ("cell", np.arange(n_pix, dtype=np.int64))},
        attrs={"healpix_nside": nside, "healpix_nest": True},
    )
    hp_eager = (
        xr.Dataset({"v": hp_da}, attrs={"healpix_nside": nside, "healpix_nest": True})
        if as_dataset
        else hp_da
    )
    hp_lazy = hp_eager.chunk({"cell": 64})

    h_m2 = regs.mask(hp_lazy)
    assert dask.is_dask_collection(h_m2)
    assert h_m2.chunksizes == {"cell": (64, 64, 64)}
    np.testing.assert_array_equal(h_m2.compute().values, regs.mask(hp_eager).values)

    h_m3 = regs.mask_3D(hp_lazy, drop=True)
    assert h_m3.chunksizes["cell"] == (64, 64, 64)
    _assert_3d_parity(h_m3, regs.mask_3D(hp_eager, drop=True))


def test_dask_empty_active_regions_preserves_chunks() -> None:
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")

    far_regions = rmx.Regions([_box(120.0, 50.0, 130.0, 60.0)], numbers=[99], names=["Far"], abbrevs=["FR"])
    lon = np.linspace(0.0, 10.0, 8)
    lat = np.linspace(0.0, 10.0, 6)
    ds = xr.Dataset(
        {"v": (("lat", "lon"), np.zeros((6, 8), dtype=np.float32))},
        coords={"lat": lat, "lon": lon},
    ).chunk({"lat": 3, "lon": 4})

    m3d = far_regions.mask_3D(ds, drop=True)
    assert dask.is_dask_collection(m3d)
    assert m3d.shape == (0, 6, 8)
    assert m3d.chunksizes == {"region": (0,), "lat": (3, 3), "lon": (4, 4)}
    assert m3d.compute().shape == (0, 6, 8)

    mfrac = far_regions.mask_3D_frac(ds, drop=True)
    assert dask.is_dask_collection(mfrac)
    assert mfrac.shape == (0, 6, 8)
    assert mfrac.chunksizes == {"region": (0,), "lat": (3, 3), "lon": (4, 4)}
    assert mfrac.compute().shape == (0, 6, 8)

    # Curvilinear empty
    lon2d, lat2d = np.meshgrid(lon, lat)
    curv = xr.DataArray(
        np.zeros((6, 8), dtype=np.float32),
        dims=("y", "x"),
        coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)},
    ).chunk({"y": 3, "x": 4})
    c_empty = far_regions.mask_3D(curv, drop=True)
    assert dask.is_dask_collection(c_empty)
    assert c_empty.shape == (0, 6, 8)
    assert c_empty.chunksizes == {"region": (0,), "y": (3, 3), "x": (4, 4)}

    # Unstructured empty
    unstr = xr.DataArray(
        np.zeros(lon2d.size, dtype=np.float32),
        dims=("cell",),
        coords={"lon": ("cell", lon2d.ravel()), "lat": ("cell", lat2d.ravel())},
    ).chunk({"cell": 16})
    u_empty = far_regions.mask_3D(unstr, drop=True, unstructured=True)
    assert dask.is_dask_collection(u_empty)
    assert u_empty.shape == (0, lon2d.size)
    assert u_empty.chunksizes == {"region": (0,), "cell": (16, 16, 16)}

    # HEALPix empty (subset of cell_ids far from region)
    hp = xr.DataArray(
        np.zeros(8, dtype=np.float32),
        dims=("cell",),
        coords={"cell_ids": ("cell", np.arange(8, dtype=np.int64))},
        attrs={"healpix_nside": 4, "healpix_nest": True},
    ).chunk({"cell": 4})
    h_empty = far_regions.mask_3D(hp, drop=True)
    assert dask.is_dask_collection(h_empty)
    assert h_empty.shape == (0, 8)
    assert h_empty.chunksizes == {"region": (0,), "cell": (4, 4)}


def test_flatten_3d_mask_lazy_transposed_options_attrs_and_overlap() -> None:
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")

    regs = _sample_regions()
    lon = np.linspace(-2.0, 24.0, 12)
    lat = np.linspace(-2.0, 12.0, 8)
    ds = xr.Dataset(
        {"v": (("lat", "lon"), np.zeros((8, 12), dtype=np.float32))},
        coords={"lat": lat, "lon": lon},
    ).chunk({"lat": 4, "lon": 6})

    mask_3d_lazy = regs.mask_3D(ds, drop=True)
    mask_3d_eager = regs.mask_3D(ds.compute(), drop=True)

    # Default option-driven float64 + transposed region axis (lat, lon, region)
    with rmx.set_options(mask_dtype="float64"):
        transposed = mask_3d_lazy.transpose("lat", "lon", "region")
        flat_lazy = rmx.flatten_3D_mask(transposed)
        assert dask.is_dask_collection(flat_lazy)
        assert flat_lazy.dtype == np.float64
        assert flat_lazy.dims == ("lat", "lon")
        assert flat_lazy.chunksizes == {"lat": (4, 4), "lon": (6, 6)}
        assert flat_lazy.attrs["standard_name"] == "region"
        np.testing.assert_array_equal(flat_lazy.attrs["flag_values"], [10, 30])
        assert flat_lazy.attrs["flag_meanings"] == "RA RC"
        assert "_FillValue" not in flat_lazy.attrs

        eager_2d = regs.mask(ds.compute(), dtype="float64")
        np.testing.assert_array_equal(
            np.isnan(flat_lazy.compute().values), np.isnan(eager_2d.values)
        )
        np.testing.assert_allclose(
            flat_lazy.compute().values, eager_2d.values, equal_nan=True
        )

    # Integer mask attaches _FillValue and honors middle region axis + chunked region axis
    mid_region = mask_3d_lazy.transpose("lat", "region", "lon").chunk({"region": 1, "lat": 4, "lon": 6})
    flat_int = rmx.flatten_3D_mask(mid_region, dtype="int16", flag="names")
    assert dask.is_dask_collection(flat_int)
    assert flat_int.dtype == np.int16
    assert flat_int.dims == ("lat", "lon")
    assert flat_int.chunksizes == {"lat": (4, 4), "lon": (6, 6)}
    assert flat_int.attrs["standard_name"] == "region"
    np.testing.assert_array_equal(flat_int.attrs["flag_values"], [10, 30])
    assert flat_int.attrs["flag_meanings"] == "Region_A Region_C"
    assert flat_int.attrs["_FillValue"] == -1
    np.testing.assert_array_equal(
        flat_int.compute().values, regs.mask(ds.compute(), dtype="int16").values
    )

    # Eager numpy parity with transposed DataArray
    flat_eager = rmx.flatten_3D_mask(mask_3d_eager.transpose("lat", "lon", "region"), dtype="int16")
    assert not dask.is_dask_collection(flat_eager)
    np.testing.assert_array_equal(flat_eager.values, flat_int.compute().values)
    assert flat_eager.attrs["flag_meanings"] == "RA RC"
    assert flat_eager.attrs["_FillValue"] == -1

    # Raw Dask array (no xarray wrapper)
    raw_dask_3d = da.from_array(mask_3d_eager.values, chunks=(2, 4, 6))
    raw_flat = rmx.flatten_3D_mask(raw_dask_3d, dtype="float64")
    assert dask.is_dask_collection(raw_flat)
    assert raw_flat.chunks == ((4, 4), (6, 6))
    assert raw_flat.compute().shape == (8, 12)

    # Overlapping regions: lazy at graph construction, raises ValueError at compute time
    ov_regs = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(5.0, 0.0, 15.0, 10.0)],
        numbers=[0, 1],
        names=["A", "B"],
        abbrevs=["A", "B"],
        overlap=True,
    )
    ov_3d_lazy = ov_regs.mask_3D(ds, drop=True)
    ov_flat_lazy = rmx.flatten_3D_mask(ov_3d_lazy)
    assert dask.is_dask_collection(ov_flat_lazy)
    with pytest.raises(ValueError, match="overlapping 3D mask"):
        ov_flat_lazy.compute()

    # Overlapping eager raises immediately
    with pytest.raises(ValueError, match="overlapping 3D mask"):
        rmx.flatten_3D_mask(ov_3d_lazy.compute())


def test_dask_antimeridian_lon_eval_nan_coords_datetime_and_true_laziness() -> None:
    """Verify seam-crossing wrap_lon, NaN coords, DatetimeIndex, and zero eager data compute."""
    xr = pytest.importorskip("xarray")
    dask = pytest.importorskip("dask")
    da = pytest.importorskip("dask.array")

    regs = rmx.Regions(
        [
            _box(-170.0, -10.0, -150.0, 10.0),
            _box(150.0, -10.0, 170.0, 10.0),
            _box(10.0, 40.0, 20.0, 50.0),  # inactive on [-15, 15] lat band
        ],
        numbers=[1, 2, 3],
        names=["West Pacific", "East Pacific", "Europe"],
        abbrevs=["WP", "EP", "EU"],
    )

    # 1. Seam-crossing [0, 360) rectilinear grid with wrap_lon=180 and DatetimeIndex + trap Dask data
    lon_360 = np.linspace(0.0, 350.0, 36)
    lat = np.linspace(-15.0, 15.0, 8)
    times = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")

    def _boom(_block: np.ndarray) -> np.ndarray:
        raise AssertionError("Lazy masking must not eagerly compute Dataset data variables")

    trap_data = da.map_blocks(
        _boom,
        da.zeros((2, 8, 36), chunks=(1, 4, 18), dtype=np.float32),
        dtype=np.float32,
    )
    ds_trap = xr.Dataset(
        {"temp": (("time", "lat", "lon"), trap_data)},
        coords={"time": times, "lat": lat, "lon": lon_360, "source_id": "model-a"},
    )
    ds_eager = xr.Dataset(
        {"temp": (("time", "lat", "lon"), np.zeros((2, 8, 36), dtype=np.float32))},
        coords={"time": times, "lat": lat, "lon": lon_360, "source_id": "model-a"},
    )

    for wrap_arg in (180, True):
        lazy_2d = regs.mask(ds_trap, wrap_lon=wrap_arg)
        eager_2d = regs.mask(ds_eager, wrap_lon=wrap_arg)
        assert dask.is_dask_collection(lazy_2d)
        assert lazy_2d.chunksizes == {"lat": (4, 4), "lon": (18, 18)}
        np.testing.assert_array_equal(lazy_2d.compute().values, eager_2d.values)

        lazy_3d = regs.mask_3D(ds_trap, drop=True, wrap_lon=wrap_arg)
        eager_3d = regs.mask_3D(ds_eager, drop=True, wrap_lon=wrap_arg)
        _assert_3d_parity(lazy_3d, eager_3d)

        lazy_mf = regs.mask_3D(ds_trap, drop=True, min_frac=0.25, wrap_lon=wrap_arg)
        eager_mf = regs.mask_3D(ds_eager, drop=True, min_frac=0.25, wrap_lon=wrap_arg)
        _assert_3d_parity(lazy_mf, eager_mf)

        lazy_frac = regs.mask_3D_frac(ds_trap, drop=True, wrap_lon=wrap_arg)
        eager_frac = regs.mask_3D_frac(ds_eager, drop=True, wrap_lon=wrap_arg)
        _assert_3d_parity(lazy_frac, eager_frac, rtol=1e-5)

    # 2. NaN coordinates on rectilinear and curvilinear Dask grids with drop=True
    lon_nan = np.array([155.0, np.nan, 165.0, 200.0, 205.0, np.nan])
    lat_nan = np.array([-5.0, np.nan, 5.0, 8.0])
    ds_nan = xr.Dataset(
        {"v": (("lat", "lon"), da.zeros((4, 6), chunks=(2, 3), dtype=np.float32))},
        coords={"lat": lat_nan, "lon": lon_nan},
    )
    _assert_3d_parity(regs.mask_3D(ds_nan, drop=True), regs.mask_3D(ds_nan.compute(), drop=True))
    _assert_3d_parity(
        regs.mask_3D_frac(ds_nan, drop=True),
        regs.mask_3D_frac(ds_nan.compute(), drop=True),
        rtol=1e-5,
    )

    lon_all_nan = np.full(6, np.nan)
    ds_all_nan = xr.Dataset(
        {"v": (("lat", "lon"), da.zeros((4, 6), chunks=(2, 3), dtype=np.float32))},
        coords={"lat": lat_nan, "lon": lon_all_nan},
    )
    empty_nan_3d = regs.mask_3D(ds_all_nan, drop=True)
    assert dask.is_dask_collection(empty_nan_3d)
    assert empty_nan_3d.shape == (0, 4, 6)
    assert empty_nan_3d.compute().shape == (0, 4, 6)

    lon2d, lat2d = np.meshgrid(np.linspace(145.0, 175.0, 6), np.linspace(-12.0, 12.0, 4))
    lon2d[1, 2] = np.nan
    lat2d[2, 3] = np.nan
    curv_nan = xr.DataArray(
        da.zeros((4, 6), chunks=(2, 3), dtype=np.float32),
        dims=("y", "x"),
        coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)},
    )
    _assert_3d_parity(
        regs.mask_3D(curv_nan, drop=True),
        regs.mask_3D(curv_nan.compute(), drop=True),
    )

    # 3. flatten_3D_mask edge cases: 1D rejection, 0-region lazy, 2D unstructured lazy, str dtype
    with pytest.raises(ValueError, match=">= 2 dimensions"):
        rmx.flatten_3D_mask(np.zeros(4, dtype=bool))

    flat_empty_int = rmx.flatten_3D_mask(empty_nan_3d, dtype="int16")
    assert dask.is_dask_collection(flat_empty_int)
    assert flat_empty_int.shape == (4, 6)
    assert flat_empty_int.chunksizes == {"lat": (2, 2), "lon": (3, 3)}
    np.testing.assert_array_equal(flat_empty_int.compute().values, np.full((4, 6), -1, dtype=np.int16))

    flat_empty_str = rmx.flatten_3D_mask(empty_nan_3d, dtype="str")
    assert dask.is_dask_collection(flat_empty_str)
    np.testing.assert_array_equal(flat_empty_str.compute().values, np.full((4, 6), "", dtype="<U1"))

    flat_str = rmx.flatten_3D_mask(regs.mask_3D(ds_trap, drop=True, wrap_lon=180), dtype="str", flag="abbrevs")
    assert dask.is_dask_collection(flat_str)
    np.testing.assert_array_equal(
        flat_str.compute().values,
        regs.mask(ds_eager, wrap_lon=180, dtype="str", flag="abbrevs").values,
    )

    unstr_da = xr.DataArray(
        da.zeros(12, chunks=6, dtype=np.float32),
        dims=("cell",),
        coords={
            "lon": ("cell", np.linspace(145.0, 205.0, 12)),
            "lat": ("cell", np.zeros(12)),
            "station": ("cell", [f"s{i}" for i in range(12)]),
        },
    )
    unstr_3d = regs.mask_3D(unstr_da, drop=True, unstructured=True)
    unstr_flat = rmx.flatten_3D_mask(unstr_3d, dtype="int16")
    assert dask.is_dask_collection(unstr_flat)
    assert unstr_flat.dims == ("cell",)
    assert unstr_flat.chunksizes == {"cell": (6, 6)}
    np.testing.assert_array_equal(
        unstr_flat.compute().values,
        regs.mask(unstr_da.compute(), unstructured=True, dtype="int16").values,
    )
