"""Regression tests for SparseMask3D wrapper and compact 3D mask interoperability."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

import regionmaskx as rmx
from regionmaskx import BitpackedMask3D, SparseMask3D


def _box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _disjoint_regions() -> rmx.Regions:
    return rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(100.0, 50.0, 110.0, 60.0),  # inactive on local [-5, 25] x [-5, 15] grid
            _box(12.0, 0.0, 22.0, 10.0),
        ],
        numbers=[10, 20, 30],
        names=["Region Alpha", "Region Far", "Region Gamma"],
        abbrevs=["RA", "RF", "RG"],
    )


def _overlapping_regions() -> rmx.Regions:
    return rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(5.0, 5.0, 15.0, 15.0),
        ],
        numbers=[1, 2],
        names=["Overlap One", "Overlap Two"],
        abbrevs=["O1", "O2"],
        overlap=True,
    )


def test_sparse_mask_lazy_export_contract() -> None:
    """Importing regionmaskx and SparseMask3D must not eagerly load xarray or matplotlib."""
    code = (
        "import json, sys, regionmaskx; "
        "from regionmaskx import SparseMask3D; "
        "loaded = [m for m in ('xarray', 'matplotlib', 'dask', 'pandas') if m in sys.modules]; "
        "print(json.dumps({'loaded': loaded, 'ok': SparseMask3D is not None}))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout.strip())
    assert payload["ok"] is True
    assert payload["loaded"] == []


def test_sparse_mask_drop_metadata_and_conversions() -> None:
    """mask_3D(sparse=True) honors drop=True, preserves metadata, and supports to_dense/to_2d."""
    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    da = xr.DataArray(
        np.zeros((8, 14), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    # drop=True drops inactive region 20
    sp_drop = regs.mask_3D(da, sparse=True, drop=True)
    assert isinstance(sp_drop, SparseMask3D)
    assert sp_drop.n_regions == 2
    assert len(sp_drop) == 2
    assert sp_drop.n_lat == 8
    assert sp_drop.n_lon == 14
    assert sp_drop.spatial_shape == (8, 14)
    assert sp_drop.shape == (2, 8, 14)
    assert sp_drop.numbers == [10, 30]
    assert sp_drop.abbrevs == ["RA", "RG"]
    assert sp_drop.names == ["Region Alpha", "Region Gamma"]
    assert not sp_drop.is_fractional
    assert sp_drop.weights is None
    assert sp_drop.indptr.shape == (3,)
    assert int(sp_drop.indptr[-1]) == sp_drop.nnz

    dense_drop = regs.mask_3D(da, drop=True)
    np.testing.assert_array_equal(sp_drop.to_dense_bool(), dense_drop.values)
    np.testing.assert_allclose(sp_drop.to_dense_frac(), dense_drop.values.astype(np.float32))

    sp_dense_xr = sp_drop.to_dense()
    assert sp_dense_xr.dims == dense_drop.dims
    np.testing.assert_array_equal(sp_dense_xr.values, dense_drop.values)
    np.testing.assert_array_equal(sp_dense_xr.coords["region"].values, [10, 30])
    np.testing.assert_array_equal(sp_dense_xr.coords["abbrevs"].values, ["RA", "RG"])
    np.testing.assert_array_equal(sp_dense_xr.coords["names"].values, ["Region Alpha", "Region Gamma"])

    sp_2d_xr = sp_drop.to_2d(fill_value=-99)
    assert sp_2d_xr.dims == ("lat", "lon")
    assert sp_2d_xr.dtype == np.int32
    expected_2d = rmx.flatten_3D_mask(dense_drop, dtype="int32", fill_value=-99)
    np.testing.assert_array_equal(sp_2d_xr.values, expected_2d.values)

    sp_2d_np = sp_drop.to_2d(fill_value=-99, as_xarray=False)
    assert isinstance(sp_2d_np, np.ndarray)
    np.testing.assert_array_equal(sp_2d_np, expected_2d.values)

    # drop=False keeps all 3 regions
    sp_all = regs.mask_3D(lon, lat, sparse=True, drop=False)
    assert isinstance(sp_all, SparseMask3D)
    assert sp_all.n_regions == 3
    assert sp_all.numbers == [10, 20, 30]
    assert sp_all.abbrevs == ["RA", "RF", "RG"]
    assert sp_all.names == ["Region Alpha", "Region Far", "Region Gamma"]
    assert isinstance(sp_all.to_dense(), np.ndarray)
    np.testing.assert_array_equal(sp_all.to_dense(), regs.mask_3D(lon, lat, drop=False, as_numpy=True))


def test_sparse_mask_frac_drop_and_rejects_to_2d_and_flatten() -> None:
    """mask_3D_frac(sparse=True) honors drop=True and rejects 2D flattening with ValueError."""
    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    da = xr.DataArray(
        np.zeros((8, 14), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    sp_frac = regs.mask_3D_frac(da, sparse=True, drop=True)
    dense_frac = regs.mask_3D_frac(da, drop=True)
    assert isinstance(sp_frac, SparseMask3D)
    assert sp_frac.is_fractional is True
    assert sp_frac.n_regions == 2
    assert sp_frac.numbers == [10, 30]
    assert sp_frac.abbrevs == ["RA", "RG"]
    assert sp_frac.names == ["Region Alpha", "Region Gamma"]
    assert sp_frac.weights is not None

    np.testing.assert_allclose(sp_frac.to_dense_frac(), dense_frac.values, atol=1e-6)
    sp_frac_xr = sp_frac.to_dense()
    assert sp_frac_xr.dims == dense_frac.dims
    np.testing.assert_allclose(sp_frac_xr.values, dense_frac.values, atol=1e-6)
    np.testing.assert_array_equal(sp_frac_xr.coords["region"].values, [10, 30])

    with pytest.raises(ValueError, match="fractional"):
        sp_frac.to_2d()

    with pytest.raises(ValueError, match="fractional"):
        rmx.flatten_3D_mask(sp_frac)

    raw_frac = regs.prepared.mask_rectilinear_3d_sparse(lon, lat, fractional=True)
    with pytest.raises(ValueError, match="fractional"):
        rmx.flatten_3D_mask(raw_frac)


def test_sparse_mask_empty_active_regions() -> None:
    """drop=True with zero active regions behaves cleanly across properties, flatten, and reduce."""
    xr = pytest.importorskip("xarray")

    far = rmx.Regions([_box(120.0, 50.0, 130.0, 60.0)], numbers=[99], names=["Far"], abbrevs=["FR"])
    lon = np.linspace(0.0, 10.0, 6, dtype=np.float64)
    lat = np.linspace(0.0, 10.0, 4, dtype=np.float64)
    da = xr.DataArray(
        np.ones((2, 4, 6), dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
    )

    sp = far.mask_3D(da, sparse=True, drop=True)
    assert sp.n_regions == 0
    assert sp.shape == (0, 4, 6)
    assert sp.numbers == []
    assert sp.indptr.tolist() == [0]
    assert sp.to_dense_bool().shape == (0, 4, 6)
    assert sp.to_dense().shape == (0, 4, 6)

    flat = rmx.flatten_3D_mask(sp, dtype="float64")
    assert flat.shape == (4, 6)
    assert np.all(np.isnan(flat.values))

    red = sp.reduce(da, kind="mean")
    assert red.dims == ("time", "region")
    assert red.shape == (2, 0)


def test_sparse_mask_reduce_xarray_and_accessor_parity() -> None:
    """SparseMask3D.reduce accepts xarray.DataArray (including .rmx accessor) and matches regional_mean."""
    xr = pytest.importorskip("xarray")
    import regionmaskx.xarray  # noqa: F401

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    rng = np.random.default_rng(7)
    values = rng.normal(size=(3, 8, 14)).astype(np.float64)
    values[1, 2, 3] = np.nan

    da = xr.DataArray(
        values,
        dims=("time", "lat", "lon"),
        coords={"time": ["2020", "2021", "2022"], "lat": lat, "lon": lon},
        name="tas",
        attrs={"units": "K"},
    )

    sp = da.rmx.mask_3D(regs, sparse=True, drop=True)
    assert isinstance(sp, SparseMask3D)
    res_sparse = sp.reduce(da, kind="mean")
    res_expected = regs.regional_mean(da, drop=True)

    assert res_sparse.dims == ("time", "region")
    assert res_sparse.name == "tas"
    assert res_sparse.attrs == {"units": "K"}
    np.testing.assert_array_equal(res_sparse.coords["time"].values, da.coords["time"].values)
    np.testing.assert_array_equal(res_sparse.coords["region"].values, res_expected.coords["region"].values)
    np.testing.assert_array_equal(res_sparse.coords["abbrevs"].values, res_expected.coords["abbrevs"].values)
    np.testing.assert_array_equal(res_sparse.coords["names"].values, res_expected.coords["names"].values)
    np.testing.assert_allclose(res_sparse.values, res_expected.values, rtol=1e-12, atol=1e-12)

    # Transposed spatial dims (time, lon, lat) and xarray weights
    da_t = da.transpose("time", "lon", "lat")
    w_da = xr.DataArray(
        np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon))),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    ).transpose("lon", "lat")
    res_t = sp.reduce(da_t, weights=w_da, kind="mean")
    res_w_expected = regs.regional_mean(da, weights="cos_lat", drop=True)
    assert res_t.dims == ("time", "region")
    np.testing.assert_allclose(res_t.values, res_w_expected.values, rtol=1e-12, atol=1e-12)

    # 2D (lat, lon) DataArray with no leading dims
    da_2d = da.isel(time=0)
    res_2d = sp.reduce(da_2d, kind="mean")
    expected_2d = regs.regional_mean(da_2d, drop=True)
    assert res_2d.dims == ("region",)
    np.testing.assert_allclose(res_2d.values, expected_2d.values, rtol=1e-12, atol=1e-12)

    # NumPy input with drop=True slices active rows
    res_np = sp.reduce(values, kind="mean")
    assert isinstance(res_np, np.ndarray)
    assert res_np.shape == (3, 2)
    np.testing.assert_allclose(res_np, res_expected.values, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", ["int16", "int32", "float64", "str"])
@pytest.mark.parametrize("flag", ["abbrevs", "names", None])
def test_flatten_3d_mask_compact_parity_xarray(dtype: str, flag: str | None) -> None:
    """flatten_3D_mask on BitpackedMask3D and SparseMask3D matches dense 3D xarray flattening."""
    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    da = xr.DataArray(
        np.zeros((8, 14), dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    m_dense = regs.mask_3D(da, drop=True)
    m_bp = regs.mask_3D(da, bitpacked=True, drop=True)
    m_sp = regs.mask_3D(da, sparse=True, drop=True)
    assert isinstance(m_bp, BitpackedMask3D)
    assert isinstance(m_sp, SparseMask3D)

    ref = rmx.flatten_3D_mask(m_dense, dtype=dtype, fill_value=-7, flag=flag, name="custom_mask")
    for compact in (m_bp, m_sp):
        got = rmx.flatten_3D_mask(compact, dtype=dtype, fill_value=-7, flag=flag, name="custom_mask")
        assert got.dims == ref.dims
        assert got.dtype == ref.dtype
        assert got.name == ref.name
        assert set(got.coords) == set(ref.coords)
        for cname in ref.coords:
            np.testing.assert_array_equal(got.coords[cname].values, ref.coords[cname].values)
        assert got.attrs.keys() == ref.attrs.keys()
        for k, v in ref.attrs.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(got.attrs[k], v)
            else:
                assert got.attrs[k] == v
        if dtype == "float64":
            np.testing.assert_array_equal(np.isnan(got.values), np.isnan(ref.values))
            valid = ~np.isnan(ref.values)
            np.testing.assert_array_equal(got.values[valid], ref.values[valid])
        else:
            np.testing.assert_array_equal(got.values, ref.values)


def test_flatten_3d_mask_raw_py_sparse_and_overlap_errors() -> None:
    """flatten_3D_mask works on raw PySparseMask3D and rejects overlapping compact masks."""
    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)

    raw_sp = regs.prepared.mask_rectilinear_3d_sparse(lon, lat, fractional=False)
    dense_np = regs.mask_3D(lon, lat, drop=False, as_numpy=True)
    ref_np = rmx.flatten_3D_mask(dense_np, dtype="int32", fill_value=-5)
    got_raw = rmx.flatten_3D_mask(raw_sp, dtype="int32", fill_value=-5)
    assert isinstance(got_raw, np.ndarray)
    assert got_raw.dtype == ref_np.dtype
    np.testing.assert_array_equal(got_raw, ref_np)

    # Overlapping masks must raise ValueError matching dense behavior
    ov = _overlapping_regions()
    lon_ov = np.array([2.0, 7.0, 12.0], dtype=np.float64)
    lat_ov = np.array([2.0, 7.0, 12.0], dtype=np.float64)

    ov_bp = ov.mask_3D(lon_ov, lat_ov, bitpacked=True, drop=True)
    ov_sp = ov.mask_3D(lon_ov, lat_ov, sparse=True, drop=True)
    ov_raw = ov.prepared.mask_rectilinear_3d_sparse(lon_ov, lat_ov, fractional=False)

    for compact in (ov_bp, ov_sp, ov_raw):
        with pytest.raises(ValueError, match="overlapping 3D mask"):
            rmx.flatten_3D_mask(compact)


def test_plot_3d_mask_compact_and_1d_numpy_guard() -> None:
    """plot_3D_mask succeeds on 2D compact masks and raises clear ValueError on 1D NumPy masks."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    da = xr.DataArray(
        np.zeros((8, 14), dtype=np.float32),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    for mask in (
        regs.mask_3D(lon, lat, bitpacked=True),
        regs.mask_3D(lon, lat, sparse=True),
        regs.mask_3D(da, bitpacked=True),
        regs.mask_3D(da, sparse=True),
    ):
        fig, ax = plt.subplots()
        try:
            artist = rmx.plot_3D_mask(mask, ax=ax)
            assert artist is not None
        finally:
            plt.close(fig)

    # 1D unstructured NumPy mask (dense and bitpacked) must raise clear ValueError
    lon_u = np.array([2.0, 5.0, 15.0, 20.0], dtype=np.float64)
    lat_u = np.array([2.0, 5.0, 5.0, 8.0], dtype=np.float64)
    m_unstr_dense = regs.mask_3D(lon_u, lat_u, unstructured=True, as_numpy=True)
    m_unstr_bp = regs.mask_3D(lon_u, lat_u, unstructured=True, bitpacked=True, as_numpy=True)

    for bad_mask in (m_unstr_dense, m_unstr_bp):
        with pytest.raises(ValueError, match="2D spatial grid"):
            rmx.plot_3D_mask(bad_mask)

    # 1D HEALPix NumPy mask must also raise clear ValueError
    hp_lon, hp_lat = rmx.healpix_centers(nside=2, nest=True)
    m_hp = regs.mask_3D(hp_lon, hp_lat, unstructured=True, as_numpy=True)
    with pytest.raises(ValueError, match="2D spatial grid"):
        rmx.plot_3D_mask(m_hp)


def _make_compact_mask(
    regs: rmx.Regions,
    grid_input: object,
    *,
    mode: str,
    drop: bool,
    as_numpy: bool | None = None,
) -> rmx.CompactMask3D:
    if mode == "bitpacked":
        mask = regs.mask_3D(grid_input, bitpacked=True, drop=drop, as_numpy=as_numpy)
    elif mode == "sparse":
        mask = regs.mask_3D(grid_input, sparse=True, drop=drop, as_numpy=as_numpy)
    else:
        raise AssertionError(f"unexpected compact mode: {mode!r}")
    assert isinstance(mask, rmx.CompactMask3D)
    return mask


def test_compact_mask_base_lazy_export_contract() -> None:
    """Importing CompactMask3D, BitpackedMask3D, and SparseMask3D stays strictly lazy."""
    code = (
        "import json, sys, regionmaskx; "
        "from regionmaskx import CompactMask3D, BitpackedMask3D, SparseMask3D; "
        "loaded = [m for m in ('xarray', 'matplotlib', 'dask', 'pandas') if m in sys.modules]; "
        "print(json.dumps({"
        "'loaded': loaded, "
        "'ok': issubclass(BitpackedMask3D, CompactMask3D) and issubclass(SparseMask3D, CompactMask3D)"
        "}))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout.strip())
    assert payload["ok"] is True
    assert payload["loaded"] == []


@pytest.mark.parametrize("mode", ["bitpacked", "sparse"])
@pytest.mark.parametrize("drop", [False, True])
def test_compact_mask_selection_diagnostics_and_memory_parity(mode: str, drop: bool) -> None:
    """BitpackedMask3D and SparseMask3D expose identical lookup, diagnostic, and memory APIs."""
    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    da = xr.DataArray(
        np.zeros((8, 14), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    )

    dense = regs.mask_3D(da, drop=drop)
    compact = _make_compact_mask(regs, da, mode=mode, drop=drop)

    for attr in (
        "__getitem__",
        "sel",
        "any",
        "count",
        "nbytes",
        "compression_ratio",
        "to_dense",
        "to_2d",
        "compile_reducer",
        "reduce",
    ):
        assert hasattr(compact, attr)

    assert compact.shape == dense.shape
    assert compact.numbers == list(dense.coords["region"].values)
    assert compact.abbrevs == list(dense.coords["abbrevs"].values)
    assert compact.names == list(dense.coords["names"].values)
    assert compact.nbytes > 0
    assert compact.compression_ratio > 0.0

    # Single-region lookup by number, abbrev, and full name
    for key in (10, "RA", "Region Alpha"):
        got_item = compact[key]
        got_sel = compact.sel(key)
        expected = dense.sel(region=10)
        assert isinstance(got_item, xr.DataArray)
        assert got_item.dims == ("lat", "lon")
        assert got_item.attrs["region"] == 10
        assert got_item.attrs["abbrev"] == "RA"
        assert got_item.attrs["long_name"] == "Region Alpha"
        np.testing.assert_array_equal(got_item.values, expected.values)
        np.testing.assert_array_equal(got_sel.values, expected.values)

    # Dropped region must raise KeyError when drop=True, succeed when drop=False
    if drop:
        with pytest.raises(KeyError):
            _ = compact[20]
        with pytest.raises(KeyError):
            _ = compact.sel("RF")
    else:
        far_plane = compact["RF"]
        assert far_plane.shape == (8, 14)
        assert not bool(np.any(far_plane.values))

    # Multi-region selection, slicing, and empty selection
    sub = compact.sel(["RA", 30])
    assert sub.dims == ("region", "lat", "lon")
    np.testing.assert_array_equal(sub.values, dense.sel(region=[10, 30]).values)
    np.testing.assert_array_equal(sub.coords["region"].values, [10, 30])

    sliced = compact[:1]
    assert sliced.shape == (1, 8, 14)
    np.testing.assert_array_equal(sliced.values, dense.values[:1])

    empty_sel = compact.sel([])
    assert empty_sel.shape == (0, 8, 14)
    assert empty_sel.dtype == np.bool_

    # Unknown key raises KeyError
    with pytest.raises(KeyError):
        _ = compact["NON_EXISTENT"]

    # Diagnostics: any() and count()
    any_xr = compact.any()
    cnt_xr = compact.count()
    assert isinstance(any_xr, xr.DataArray) and any_xr.name == "mask_any"
    assert isinstance(cnt_xr, xr.DataArray) and cnt_xr.name == "region_count"
    assert any_xr.dtype == np.bool_
    assert cnt_xr.dtype == np.uint16
    np.testing.assert_array_equal(any_xr.values, dense.values.any(axis=0))
    np.testing.assert_array_equal(cnt_xr.values, dense.values.sum(axis=0).astype(np.uint16))

    # NumPy output mode parity
    assert isinstance(compact.sel("RA", as_xarray=False), np.ndarray)
    assert isinstance(compact.any(as_xarray=False), np.ndarray)
    assert isinstance(compact.count(as_xarray=False), np.ndarray)

    # Overlapping regions count/any parity
    ov = _overlapping_regions()
    ov_da = xr.DataArray(
        np.zeros((3, 3), dtype=np.float64),
        dims=("lat", "lon"),
        coords={"lat": np.array([2.0, 7.0, 12.0]), "lon": np.array([2.0, 7.0, 12.0])},
    )
    ov_dense = ov.mask_3D(ov_da, drop=drop)
    ov_compact = _make_compact_mask(ov, ov_da, mode=mode, drop=drop)
    np.testing.assert_array_equal(ov_compact.any().values, ov_dense.values.any(axis=0))
    np.testing.assert_array_equal(ov_compact.count().values, ov_dense.values.sum(axis=0).astype(np.uint16))
    assert int(ov_compact.count().values[1, 1]) == 2


@pytest.mark.parametrize("mode", ["bitpacked", "sparse"])
@pytest.mark.parametrize("drop", [False, True])
def test_compact_mask_reduce_and_compile_reducer_parity(mode: str, drop: bool) -> None:
    """Both BitpackedMask3D and SparseMask3D reduce DataArray, Dataset, and NumPy matching regional_mean."""
    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    rng = np.random.default_rng(42)
    tas_vals = rng.normal(size=(3, 8, 14)).astype(np.float64)
    tas_vals[1, 2, 3] = np.nan
    pr_vals = rng.uniform(0.0, 10.0, size=(3, 8, 14)).astype(np.float64)

    da = xr.DataArray(
        tas_vals,
        dims=("time", "lat", "lon"),
        coords={"time": ["2020", "2021", "2022"], "lat": lat, "lon": lon},
        name="tas",
        attrs={"units": "K"},
    )
    ds = xr.Dataset(
        {
            "tas": da,
            "pr": (("time", "lon", "lat"), np.swapaxes(pr_vals, 1, 2), {"units": "mm/day"}),
            "global_index": (("time",), np.array([1.0, 2.0, 3.0])),
            "scalar_meta": ((), 99.0),
        },
        coords={"time": ["2020", "2021", "2022"], "lat": lat, "lon": lon},
        attrs={"title": "compact parity dataset"},
    )

    compact = _make_compact_mask(regs, da, mode=mode, drop=drop)

    # 1. DataArray direct reduce & compiled reducer
    expected_da = regs.regional_mean(da, drop=drop)
    got_da = compact.reduce(da, kind="mean")
    plan = compact.compile_reducer()
    got_plan_da = plan.mean(da)

    for res in (got_da, got_plan_da):
        assert isinstance(res, xr.DataArray)
        assert res.dims == ("time", "region")
        assert res.name == "tas"
        assert res.attrs == {"units": "K"}
        np.testing.assert_array_equal(res.coords["region"].values, expected_da.coords["region"].values)
        np.testing.assert_array_equal(res.coords["abbrevs"].values, expected_da.coords["abbrevs"].values)
        np.testing.assert_array_equal(res.coords["names"].values, expected_da.coords["names"].values)
        np.testing.assert_allclose(res.values, expected_da.values, rtol=1e-12, atol=1e-12, equal_nan=True)

    # 2. Dataset direct reduce & compiled reducer
    expected_ds = regs.regional_mean(ds, drop=drop)
    got_ds = compact.reduce(ds, kind="mean")
    got_plan_ds = plan.mean(ds)

    for res_ds in (got_ds, got_plan_ds):
        assert isinstance(res_ds, xr.Dataset)
        assert res_ds.attrs == {"title": "compact parity dataset"}
        assert set(res_ds.data_vars) == {"tas", "pr", "global_index", "scalar_meta"}
        assert res_ds["tas"].dims == ("time", "region")
        assert res_ds["pr"].dims == ("time", "region")
        assert res_ds["global_index"].dims == ("time",)
        assert res_ds["scalar_meta"].dims == ()
        np.testing.assert_array_equal(res_ds["global_index"].values, ds["global_index"].values)
        assert float(res_ds["scalar_meta"].values) == 99.0
        np.testing.assert_allclose(
            res_ds["tas"].values, expected_ds["tas"].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            res_ds["pr"].values, expected_ds["pr"].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Dataset with index_coords=True
    got_ds_idx = compact.reduce(ds, kind="mean", index_coords=True)
    assert "abbrevs" in got_ds_idx.indexes
    assert "names" in got_ds_idx.indexes

    # Dataset with no matching spatial variables raises ValueError
    ds_nomatch = xr.Dataset({"only_time": (("time",), np.array([1.0, 2.0, 3.0]))})
    with pytest.raises(ValueError, match="No variables in Dataset"):
        compact.reduce(ds_nomatch, kind="mean")

    # 3. Weights: cos_lat and transposed xarray weights
    expected_cos = regs.regional_mean(ds, weights="cos_lat", drop=drop)
    plan_cos = compact.compile_reducer(weights="cos_lat")
    got_plan_cos = plan_cos.mean(ds)
    got_direct_cos = compact.reduce(ds, weights="cos_lat", kind="mean")
    for res_cos in (got_plan_cos, got_direct_cos):
        np.testing.assert_allclose(
            res_cos["tas"].values, expected_cos["tas"].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        np.testing.assert_allclose(
            res_cos["pr"].values, expected_cos["pr"].values, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    w_da = xr.DataArray(
        np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon))),
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
    ).transpose("lon", "lat")
    plan_w = compact.compile_reducer(weights=w_da)
    np.testing.assert_allclose(
        plan_w.mean(da).values, expected_cos["tas"].values, rtol=1e-12, atol=1e-12, equal_nan=True
    )

    # 4. NumPy input parity
    got_np = compact.reduce(tas_vals, kind="mean", parallel=False)
    got_plan_np = plan.mean(tas_vals)
    assert isinstance(got_np, np.ndarray)
    assert isinstance(got_plan_np, np.ndarray)
    np.testing.assert_allclose(got_np, expected_da.values, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(got_plan_np, expected_da.values, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("drop", [False, True])
def test_sparse_mask_fractional_full_parity_and_from_sparse_mask(drop: bool) -> None:
    """Fractional SparseMask3D supports lookup, diagnostics, memory, compile_reducer, and Dataset reduce."""
    xr = pytest.importorskip("xarray")

    regs = _disjoint_regions()
    lon = np.linspace(-2.0, 24.0, 14, dtype=np.float64)
    lat = np.linspace(-2.0, 12.0, 8, dtype=np.float64)
    rng = np.random.default_rng(123)
    tas_vals = rng.normal(size=(2, 8, 14)).astype(np.float64)
    pr_vals = rng.uniform(1.0, 5.0, size=(2, 8, 14)).astype(np.float64)

    da = xr.DataArray(
        tas_vals,
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        name="tas",
    )
    ds = xr.Dataset(
        {
            "tas": da,
            "pr": (("time", "lat", "lon"), pr_vals),
            "meta": (("time",), np.array([10.0, 20.0])),
        },
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        attrs={"kind": "fractional"},
    )

    sp_frac = regs.mask_3D_frac(da, sparse=True, drop=drop)
    dense_frac = regs.mask_3D_frac(da, drop=drop)
    assert isinstance(sp_frac, SparseMask3D)
    assert isinstance(sp_frac, rmx.CompactMask3D)
    assert sp_frac.is_fractional is True
    assert sp_frac.nbytes > 0
    assert sp_frac.compression_ratio > 0.0

    # Region selection & diagnostics on fractional sparse mask
    ra = sp_frac["RA"]
    assert ra.dtype == np.float32
    np.testing.assert_allclose(ra.values, dense_frac.sel(region=10).values, atol=1e-6)
    sub = sp_frac.sel(["RA", 30])
    assert sub.dtype == np.float32
    np.testing.assert_allclose(sub.values, dense_frac.sel(region=[10, 30]).values, atol=1e-6)
    np.testing.assert_array_equal(sp_frac.any().values, (dense_frac.values > 0.0).any(axis=0))
    np.testing.assert_array_equal(
        sp_frac.count().values, (dense_frac.values > 0.0).sum(axis=0).astype(np.uint16)
    )

    # compile_reducer() & ReductionPlan.from_sparse_mask() on fractional mask
    expected_ds = regs.regional_mean(ds, fractional=True, drop=drop)
    expected_cos_ds = regs.regional_mean(ds, fractional=True, weights="cos_lat", drop=drop)

    plan_frac = sp_frac.compile_reducer()
    assert plan_frac._fractional is True
    plan_frac_cos = sp_frac.compile_reducer(weights="cos_lat")

    got_ds = sp_frac.reduce(ds, kind="mean")
    got_plan_ds = plan_frac.mean(ds)
    for res in (got_ds, got_plan_ds):
        assert isinstance(res, xr.Dataset)
        assert res.attrs == {"kind": "fractional"}
        assert set(res.data_vars) == {"tas", "pr", "meta"}
        np.testing.assert_array_equal(res["meta"].values, ds["meta"].values)
        np.testing.assert_allclose(
            res["tas"].values, expected_ds["tas"].values, rtol=1e-6, atol=1e-6, equal_nan=True
        )
        np.testing.assert_allclose(
            res["pr"].values, expected_ds["pr"].values, rtol=1e-6, atol=1e-6, equal_nan=True
        )

    got_cos_ds = plan_frac_cos.mean(ds)
    np.testing.assert_allclose(
        got_cos_ds["tas"].values, expected_cos_ds["tas"].values, rtol=1e-6, atol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(
        plan_frac.mean(tas_vals), expected_ds["tas"].values, rtol=1e-6, atol=1e-6, equal_nan=True
    )

    # Raw PySparseMask3D path in ReductionPlan.from_sparse_mask
    raw_sp = regs.prepared.mask_rectilinear_3d_sparse(lon, lat, fractional=True)
    raw_plan = rmx.ReductionPlan.from_sparse_mask(raw_sp, region_numbers=regs.numbers, lat=lat, cos_lat=True)
    expected_all_cos = regs.regional_mean(da, fractional=True, weights="cos_lat", drop=False)
    np.testing.assert_allclose(
        raw_plan.mean(tas_vals), expected_all_cos.values, rtol=1e-6, atol=1e-6, equal_nan=True
    )

    # Fractional sparse mask continues to reject to_2d() and flatten_3D_mask()
    with pytest.raises(ValueError, match="fractional"):
        sp_frac.to_2d()
    with pytest.raises(ValueError, match="fractional"):
        rmx.flatten_3D_mask(sp_frac)


@pytest.mark.parametrize("mode", ["bitpacked", "sparse"])
def test_compact_mask_empty_active_regions_parity(mode: str) -> None:
    """Zero active regions with drop=True behave consistently across BitpackedMask3D and SparseMask3D."""
    xr = pytest.importorskip("xarray")

    far = rmx.Regions([_box(120.0, 50.0, 130.0, 60.0)], numbers=[99], names=["Far"], abbrevs=["FR"])
    lon = np.linspace(0.0, 10.0, 6, dtype=np.float64)
    lat = np.linspace(0.0, 10.0, 4, dtype=np.float64)
    da = xr.DataArray(
        np.ones((2, 4, 6), dtype=np.float64),
        dims=("time", "lat", "lon"),
        coords={"time": [0, 1], "lat": lat, "lon": lon},
        name="tas",
    )
    ds = xr.Dataset({"tas": da, "meta": (("time",), np.array([1.0, 2.0]))})

    compact = _make_compact_mask(far, da, mode=mode, drop=True)
    assert compact.n_regions == 0
    assert compact.shape == (0, 4, 6)
    assert compact.sel([]).shape == (0, 4, 6)
    assert not bool(np.any(compact.any().values))
    assert int(np.sum(compact.count().values)) == 0
    assert compact.nbytes >= 0
    assert compact.compression_ratio >= 0.0

    red_da = compact.reduce(da, kind="mean")
    assert red_da.dims == ("time", "region")
    assert red_da.shape == (2, 0)

    red_ds = compact.reduce(ds, kind="mean")
    assert red_ds["tas"].shape == (2, 0)
    np.testing.assert_array_equal(red_ds["meta"].values, ds["meta"].values)

    plan = compact.compile_reducer()
    assert plan.mean(da).shape == (2, 0)
    assert plan.mean(da.values).shape == (2, 0)
