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
