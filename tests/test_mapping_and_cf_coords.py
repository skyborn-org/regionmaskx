"""Tests for Mapping coordinate containers, optional cf_xarray delegation, and strict CF fallback."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import pytest
import xarray as xr

import regionmaskx as rmx
from regionmaskx.coords import detect_coord_pair, extract_grid_coords
from regionmaskx.plot import fill_coastal_halo
from tests.test_optional_dependencies import _block_imports


class _CustomMapping(Mapping[str, Any]):
    """Minimal custom Mapping subclass (not a dict) for testing Mapping protocol support."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def _sample_regions() -> rmx.Regions:
    box1 = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
    box2 = [(10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (10.0, 10.0), (10.0, 0.0)]
    return rmx.Regions([box1, box2], numbers=[0, 1], names=["West", "East"], abbrevs=["W", "E"])


@pytest.mark.parametrize("container_cls", [dict, _CustomMapping])
def test_mapping_rectilinear_mask_and_reductions(container_cls: type[Any]) -> None:
    regions = _sample_regions()
    lon = np.array([2.5, 7.5, 12.5, 17.5], dtype=np.float64)
    lat = np.array([2.5, 7.5], dtype=np.float64)
    coords = container_cls({"lon": lon, "lat": lat})
    data = np.arange(8, dtype=np.float64).reshape(2, 4)

    # mask, mask_3D, mask_3D_frac
    m2_map = regions.mask(coords)
    m2_ref = regions.mask(lon, lat)
    np.testing.assert_array_equal(m2_map, m2_ref)

    m3_map = regions.mask_3D(coords)
    m3_ref = regions.mask_3D(lon, lat)
    np.testing.assert_array_equal(m3_map, m3_ref)

    mf_map = regions.mask_3D_frac(coords)
    mf_ref = regions.mask_3D_frac(lon, lat)
    np.testing.assert_allclose(mf_map, mf_ref)

    # compile_reducer and regional reduction APIs
    plan_map = regions.compile_reducer(coords)
    plan_ref = regions.compile_reducer(lon, lat)
    np.testing.assert_allclose(plan_map.mean(data), plan_ref.mean(data))

    np.testing.assert_allclose(regions.regional_mean(data, coords), regions.regional_mean(data, lon, lat))
    np.testing.assert_allclose(regions.regional_sum(data, coords), regions.regional_sum(data, lon, lat))
    np.testing.assert_array_equal(
        regions.regional_count(data, coords), regions.regional_count(data, lon, lat)
    )
    argmax_map = regions.regional_argmax(data, coords)
    argmax_ref = regions.regional_argmax(data, lon, lat)
    for key in ("value", "lon", "lat", "index", "lat_index", "lon_index"):
        np.testing.assert_allclose(argmax_map[key], argmax_ref[key])

    stats_map = regions.regional_stats(data, coords, stats=["mean", "count"])
    stats_ref = regions.regional_stats(data, lon, lat, stats=["mean", "count"])
    np.testing.assert_allclose(stats_map["mean"], stats_ref["mean"])
    np.testing.assert_array_equal(stats_map["count"], stats_ref["count"])

    # regional_area_km2: coords-only Mapping and (data, Mapping)
    np.testing.assert_allclose(regions.regional_area_km2(coords), regions.regional_area_km2(lon, lat))
    np.testing.assert_allclose(
        regions.regional_area_km2(data, coords), regions.regional_area_km2(data, lon, lat)
    )


@pytest.mark.parametrize("container_cls", [dict, _CustomMapping])
def test_mapping_curvilinear_mask_and_reductions(container_cls: type[Any]) -> None:
    regions = _sample_regions()
    lon_1d = np.array([2.5, 7.5, 12.5, 17.5], dtype=np.float64)
    lat_1d = np.array([2.5, 7.5], dtype=np.float64)
    lon2d, lat2d = np.meshgrid(lon_1d, lat_1d)
    coords = container_cls({"lon": lon2d, "lat": lat2d})
    data = np.arange(8, dtype=np.float64).reshape(2, 4)

    np.testing.assert_array_equal(regions.mask(coords), regions.mask(lon2d, lat2d))
    np.testing.assert_array_equal(regions.mask_3D(coords), regions.mask_3D(lon2d, lat2d))
    np.testing.assert_allclose(regions.mask_3D_frac(coords), regions.mask_3D_frac(lon2d, lat2d))
    np.testing.assert_allclose(regions.regional_mean(data, coords), regions.regional_mean(data, lon2d, lat2d))


def test_mapping_with_xarray_values_preserves_xarray_output() -> None:
    regions = _sample_regions()
    lon_da = xr.DataArray([2.5, 12.5], dims=("x",), name="lon")
    lat_da = xr.DataArray([5.0], dims=("y",), name="lat")
    m = regions.mask({"lon": lon_da, "lat": lat_da})
    assert isinstance(m, xr.DataArray)
    assert m.dims == ("y", "x")
    np.testing.assert_array_equal(m.values, np.array([[0, 1]], dtype=np.int16))


def test_mapping_use_cf_true_rejected_and_use_cf_false_works() -> None:
    coords = _CustomMapping({"lon": np.array([2.5, 12.5]), "lat": np.array([5.0])})
    with pytest.raises(TypeError, match="use_cf=True"):
        detect_coord_pair(coords, use_cf=True)
    with pytest.raises(TypeError, match="use_cf=True"):
        extract_grid_coords(coords, use_cf=True)

    lon_obj, lat_obj = detect_coord_pair(coords, use_cf=False)
    np.testing.assert_array_equal(lon_obj, np.array([2.5, 12.5]))
    np.testing.assert_array_equal(lat_obj, np.array([5.0]))

    # Missing key raises KeyError
    with pytest.raises(KeyError, match="lat"):
        detect_coord_pair({"lon": np.array([2.5])}, use_cf=False)


def test_use_cf_false_indexes_dataset_data_vars_and_dataarray_coords() -> None:
    regions = _sample_regions()
    ds = xr.Dataset(
        {
            "lon": ("x", np.array([2.5, 12.5])),
            "lat": ("y", np.array([5.0])),
            "other_lon": ("x", np.array([99.0, 99.0]), {"standard_name": "longitude"}),
            "other_lat": ("y", np.array([80.0]), {"standard_name": "latitude"}),
        }
    )
    # lon and lat are in data_vars, NOT ds.coords
    assert "lon" not in ds.coords and "lat" not in ds.coords
    lon_obj, lat_obj = detect_coord_pair(ds, use_cf=False)
    np.testing.assert_array_equal(lon_obj.values, np.array([2.5, 12.5]))
    np.testing.assert_array_equal(lat_obj.values, np.array([5.0]))

    m = regions.mask(ds, use_cf=False)
    np.testing.assert_array_equal(m.values, np.array([[0, 1]], dtype=np.int16))

    da = xr.DataArray(
        np.zeros((1, 2)),
        dims=("lat", "lon"),
        coords={"lon": [2.5, 12.5], "lat": [5.0]},
    )
    lon_da, lat_da = detect_coord_pair(da, use_cf=False)
    np.testing.assert_array_equal(lon_da.values, np.array([2.5, 12.5]))
    np.testing.assert_array_equal(lat_da.values, np.array([5.0]))


@pytest.mark.parametrize("block_cf", [False, True])
def test_use_cf_true_strict_without_cf_metadata(block_cf: bool) -> None:
    da_plain = xr.DataArray(
        np.zeros((1, 2)),
        dims=("lat", "lon"),
        coords={"lon": [2.5, 12.5], "lat": [5.0]},
    )
    ds_plain = xr.Dataset(coords={"lon": ("x", [2.5, 12.5]), "lat": ("y", [5.0])})

    if block_cf:
        with _block_imports("cf_xarray"):
            with pytest.raises(KeyError):
                detect_coord_pair(da_plain, use_cf=True)
            with pytest.raises(KeyError):
                detect_coord_pair(ds_plain, use_cf=True)
    else:
        with pytest.raises(KeyError):
            detect_coord_pair(da_plain, use_cf=True)
        with pytest.raises(KeyError):
            detect_coord_pair(ds_plain, use_cf=True)


@pytest.mark.parametrize("block_cf", [False, True])
def test_use_cf_true_succeeds_with_cf_metadata(block_cf: bool) -> None:
    regions = _sample_regions()
    ds = xr.Dataset(
        {"tas": (("j", "i"), np.ones((1, 2)))},
        coords={
            "xc": ("i", [2.5, 12.5], {"units": "degrees_east"}),
            "yc": ("j", [5.0], {"standard_name": "latitude"}),
        },
    )

    def _run() -> None:
        lon_obj, lat_obj = detect_coord_pair(ds, use_cf=True)
        assert lon_obj.name == "xc"
        assert lat_obj.name == "yc"
        m = regions.mask(ds, use_cf=True)
        np.testing.assert_array_equal(m.values, np.array([[0, 1]], dtype=np.int16))

    if block_cf:
        with _block_imports("cf_xarray"):
            _run()
    else:
        _run()


@pytest.mark.parametrize("block_cf", [False, True])
@pytest.mark.parametrize("use_cf", [None, True])
def test_ambiguous_multiple_cf_candidates_raise_value_error(block_cf: bool, use_cf: bool | None) -> None:
    ds_multi_lon = xr.Dataset(
        {"u": (("y", "x"), np.zeros((1, 2)))},
        coords={
            "lon_u": ("x", [2.5, 12.5], {"standard_name": "longitude"}),
            "lon_v": ("x", [3.0, 13.0], {"units": "degrees_east"}),
            "lat": ("y", [5.0], {"standard_name": "latitude"}),
        },
    )
    ds_multi_lat = xr.Dataset(
        {"v": (("y", "x"), np.zeros((1, 2)))},
        coords={
            "lon": ("x", [2.5, 12.5], {"standard_name": "longitude"}),
            "lat_u": ("y", [5.0], {"standard_name": "latitude"}),
            "lat_v": ("y", [6.0], {"units": "degrees_north"}),
        },
    )

    def _run() -> None:
        with pytest.raises(ValueError, match="Ambiguous CF longitude"):
            detect_coord_pair(ds_multi_lon, use_cf=use_cf)
        with pytest.raises(ValueError, match="Ambiguous CF latitude"):
            detect_coord_pair(ds_multi_lat, use_cf=use_cf)

    if block_cf:
        with _block_imports("cf_xarray"):
            _run()
    else:
        _run()


@pytest.mark.parametrize("block_cf", [False, True])
def test_cf_versus_literal_name_conflict_behavior(block_cf: bool) -> None:
    ds_conflict = xr.Dataset(
        {"tas": (("y", "x"), np.zeros((1, 2)))},
        coords={
            "lon": ("x", [2.5, 12.5]),
            "lat": ("y", [5.0]),
            "rlon": ("x", [15.0, 18.0], {"standard_name": "longitude"}),
            "rlat": ("y", [6.0], {"standard_name": "latitude"}),
        },
    )

    def _run() -> None:
        with pytest.raises(ValueError, match="conflicts with literal"):
            detect_coord_pair(ds_conflict, use_cf=None)

        lon_cf, lat_cf = detect_coord_pair(ds_conflict, use_cf=True)
        assert lon_cf.name == "rlon" and lat_cf.name == "rlat"

        lon_lit, lat_lit = detect_coord_pair(ds_conflict, use_cf=False)
        assert lon_lit.name == "lon" and lat_lit.name == "lat"

    if block_cf:
        with _block_imports("cf_xarray"):
            _run()
    else:
        _run()


def test_healpix_still_triggers_on_missing_lon_lat_but_not_on_ambiguity() -> None:
    # Pure HEALPix dataset without lon/lat still resolves as healpix
    ds_hp = xr.Dataset(
        {"tas": (("cell",), np.zeros(12))},
        coords={"cell_ids": ("cell", np.arange(12), {"nside": 1, "indexing_scheme": "nested"})},
    )
    grid = extract_grid_coords(ds_hp)
    assert grid.kind == "healpix"
    assert grid.healpix_nside == 1

    # Ambiguous CF coordinates + HEALPix metadata must raise ValueError, not swallow it
    ds_hp_ambig = ds_hp.assign_coords(
        {
            "lon_a": ("cell", np.linspace(0, 10, 12), {"standard_name": "longitude"}),
            "lon_b": ("cell", np.linspace(1, 11, 12), {"units": "degrees_east"}),
            "lat_a": ("cell", np.linspace(0, 5, 12), {"standard_name": "latitude"}),
        }
    )
    with pytest.raises(ValueError, match="Ambiguous CF longitude"):
        extract_grid_coords(ds_hp_ambig)


def test_fill_coastal_halo_and_cos_lat_propagate_ambiguity_value_error() -> None:
    ds_ambig = xr.Dataset(
        {"tas": (("y", "x"), np.array([[1.0, np.nan], [2.0, 3.0]]))},
        coords={
            "lon_u": ("x", [2.5, 12.5], {"standard_name": "longitude"}),
            "lon_v": ("x", [3.0, 13.0], {"units": "degrees_east"}),
            "lat": ("y", [2.5, 7.5], {"standard_name": "latitude"}),
        },
    )
    with pytest.raises(ValueError, match="Ambiguous CF longitude"):
        fill_coastal_halo(ds_ambig)
    with pytest.raises(ValueError, match="Ambiguous CF longitude"):
        fill_coastal_halo(ds_ambig["tas"])

    # ReductionPlan.from_mask with weights="cos_lat" propagates latitude ambiguity ValueError
    mask_ambig_lat = xr.DataArray(
        np.array([[0, 1], [0, 1]], dtype=np.int16),
        dims=("y", "x"),
        coords={
            "lon": ("x", [2.5, 12.5]),
            "lat_u": ("y", [2.5, 7.5], {"standard_name": "latitude"}),
            "lat_v": ("y", [3.0, 8.0], {"units": "degrees_north"}),
        },
    )
    with pytest.raises(ValueError, match="Ambiguous CF latitude"):
        rmx.ReductionPlan.from_mask_array(mask_ambig_lat, weights="cos_lat")


def test_two_arg_numpy_fast_path_does_not_import_cf_xarray() -> None:
    regions = _sample_regions()
    lon = np.array([2.5, 12.5], dtype=np.float64)
    lat = np.array([5.0], dtype=np.float64)
    with _block_imports("cf_xarray", "xarray"):
        m = regions.mask(lon, lat)
        np.testing.assert_array_equal(m, np.array([[0, 1]], dtype=np.int16))
        m_map = regions.mask({"lon": lon, "lat": lat})
        np.testing.assert_array_equal(m_map, np.array([[0, 1]], dtype=np.int16))


@pytest.mark.parametrize(("ordering", "expected_nest"), [("nested", True), ("ring", False)])
def test_gribx_healpix_detection_cf_parity_and_grid_mapping_resolution(
    ordering: str, expected_nest: bool
) -> None:
    from regionmaskx.coords import detect_healpix_grid

    nside = 4
    n_cells = 12 * nside * nside
    regions = _sample_regions()

    # 1. Default gribx output (cf_grid_mapping=False): GRIB_* attrs only
    da_grib = xr.DataArray(
        np.zeros(n_cells, dtype=np.float32),
        dims=("values",),
        attrs={
            "GRIB_gridType": "healpix",
            "GRIB_Nside": nside,
            "GRIB_orderingConvention": ordering,
        },
    )
    grid_grib = detect_healpix_grid(da_grib)
    assert grid_grib is not None
    assert grid_grib.kind == "healpix"
    assert grid_grib.healpix_nside == nside
    assert grid_grib.healpix_nest is expected_nest
    assert grid_grib.dims == ("values",)

    # 2. CF-enabled gribx output (cf_grid_mapping=True) with explicit grid_mapping="crs_1"
    other_ordering = "ring" if ordering == "nested" else "nested"
    da_cf = xr.DataArray(
        np.zeros(n_cells, dtype=np.float32),
        dims=("values",),
        attrs={"grid_mapping": "crs_1"},
        coords={
            "crs": xr.DataArray(
                0,
                attrs={
                    "grid_mapping_name": "healpix",
                    "healpix_nside": nside,
                    "indexing_scheme": other_ordering,
                },
            ),
            "crs_1": xr.DataArray(
                0,
                attrs={
                    "grid_mapping_name": "healpix",
                    "healpix_nside": nside,
                    "indexing_scheme": ordering,
                },
            ),
        },
    )
    grid_cf = detect_healpix_grid(da_cf)
    assert grid_cf is not None
    assert grid_cf.kind == "healpix"
    assert grid_cf.healpix_nside == nside
    assert grid_cf.healpix_nest is expected_nest
    assert "crs_1" in grid_cf.coords

    # End-to-end mask parity between default gribx and CF-enabled gribx DataArrays
    mask_grib = regions.mask(da_grib)
    mask_cf = regions.mask(da_cf)
    np.testing.assert_array_equal(mask_grib.values, mask_cf.values)


def test_healpix_missing_ordering_raises_value_error() -> None:
    from regionmaskx.coords import detect_healpix_grid

    nside = 4
    n_cells = 12 * nside * nside

    da_grib_no_order = xr.DataArray(
        np.zeros(n_cells, dtype=np.float32),
        dims=("values",),
        attrs={"GRIB_gridType": "healpix", "GRIB_Nside": nside},
    )
    da_cf_no_order = xr.DataArray(
        np.zeros(n_cells, dtype=np.float32),
        dims=("cell",),
        coords={"crs": xr.DataArray(0, attrs={"grid_mapping_name": "healpix", "healpix_nside": nside})},
    )
    da_cells_no_order = xr.DataArray(
        np.zeros(12, dtype=np.float32),
        dims=("cell",),
        coords={"cell_ids": ("cell", np.arange(12), {"nside": 1})},
    )

    for da_missing in (da_grib_no_order, da_cf_no_order, da_cells_no_order):
        with pytest.raises(ValueError, match="ordering"):
            detect_healpix_grid(da_missing)
        with pytest.raises(ValueError, match="ordering"):
            extract_grid_coords(da_missing)
