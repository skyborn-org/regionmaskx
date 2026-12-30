"""Regression tests for artificial cut-seam exclusion across edge rules and seam-crossing holes."""

from __future__ import annotations

import numpy as np
import pytest

import regionmaskx as rmx


def _south_cap_hole() -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -90.0], [180.0, -90.0], [180.0, -60.0], [-180.0, -60.0], [-180.0, -90.0]],
            [[170.0, -80.0], [-170.0, -80.0], [-170.0, -70.0], [170.0, -70.0], [170.0, -80.0]],
        ],
    }


def _north_cap_hole() -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, 60.0], [180.0, 60.0], [180.0, 90.0], [-180.0, 90.0], [-180.0, 60.0]],
            [[170.0, 70.0], [-170.0, 70.0], [-170.0, 80.0], [170.0, 80.0], [170.0, 70.0]],
        ],
    }


def _band_180_hole() -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -20.0], [180.0, -20.0], [180.0, 20.0], [-180.0, 20.0], [-180.0, -20.0]],
            [[170.0, -10.0], [-170.0, -10.0], [-170.0, 10.0], [170.0, 10.0], [170.0, -10.0]],
        ],
    }


def _band_360_hole() -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [[0.0, -20.0], [360.0, -20.0], [360.0, 20.0], [0.0, 20.0], [0.0, -20.0]],
            [[350.0, -10.0], [10.0, -10.0], [10.0, 10.0], [350.0, 10.0], [350.0, -10.0]],
        ],
    }


def _north_cap_360_hole() -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [
            [[0.0, 60.0], [360.0, 60.0], [360.0, 90.0], [0.0, 90.0], [0.0, 60.0]],
            [[350.0, 70.0], [10.0, 70.0], [10.0, 80.0], [350.0, 80.0], [350.0, 70.0]],
        ],
    }


@pytest.mark.parametrize(
    ("label", "geom", "lon", "lat", "hole_mid_row", "expected_hole_row"),
    [
        (
            "south_cap_hole_lon180",
            _south_cap_hole(),
            np.array([-180.0, -175.0, -170.0, -165.0, 0.0, 165.0, 170.0, 175.0, 180.0]),
            np.array([-90.0, -85.0, -80.0, -75.0, -70.0, -65.0, -60.0]),
            3,
            [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        ),
        (
            "south_cap_hole_lon360",
            _south_cap_hole(),
            np.array([0.0, 165.0, 170.0, 175.0, 180.0, 185.0, 190.0, 195.0, 360.0]),
            np.array([-90.0, -85.0, -80.0, -75.0, -70.0, -65.0, -60.0]),
            3,
            [0, 0, 0, -1, -1, -1, 0, 0, 0],
        ),
        (
            "north_cap_hole_lon180",
            _north_cap_hole(),
            np.array([-180.0, -175.0, -170.0, -165.0, 0.0, 165.0, 170.0, 175.0, 180.0]),
            np.array([60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0]),
            3,
            [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        ),
        (
            "north_cap_hole_lon360",
            _north_cap_hole(),
            np.array([0.0, 165.0, 170.0, 175.0, 180.0, 185.0, 190.0, 195.0, 360.0]),
            np.array([60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0]),
            3,
            [0, 0, 0, -1, -1, -1, 0, 0, 0],
        ),
        (
            "band_180_hole_lon180",
            _band_180_hole(),
            np.array([-180.0, -175.0, -170.0, -165.0, 0.0, 165.0, 170.0, 175.0, 180.0]),
            np.array([-20.0, -15.0, -10.0, 0.0, 10.0, 15.0, 20.0]),
            3,
            [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        ),
        (
            "band_180_hole_lon360",
            _band_180_hole(),
            np.array([0.0, 165.0, 170.0, 175.0, 180.0, 185.0, 190.0, 195.0, 360.0]),
            np.array([-20.0, -15.0, -10.0, 0.0, 10.0, 15.0, 20.0]),
            3,
            [0, 0, 0, -1, -1, -1, 0, 0, 0],
        ),
        (
            "band_360_hole_lon180",
            _band_360_hole(),
            np.array([-180.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 180.0]),
            np.array([-20.0, -15.0, -10.0, 0.0, 10.0, 15.0, 20.0]),
            3,
            [0, 0, 0, -1, -1, -1, 0, 0, 0],
        ),
        (
            "band_360_hole_lon360",
            _band_360_hole(),
            np.array([0.0, 5.0, 10.0, 15.0, 180.0, 345.0, 350.0, 355.0, 360.0]),
            np.array([-20.0, -15.0, -10.0, 0.0, 10.0, 15.0, 20.0]),
            3,
            [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        ),
        (
            "north_cap_360_hole_lon180",
            _north_cap_360_hole(),
            np.array([-180.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 180.0]),
            np.array([60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0]),
            3,
            [0, 0, 0, -1, -1, -1, 0, 0, 0],
        ),
        (
            "north_cap_360_hole_lon360",
            _north_cap_360_hole(),
            np.array([0.0, 5.0, 10.0, 15.0, 180.0, 345.0, 350.0, 355.0, 360.0]),
            np.array([60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0]),
            3,
            [-1, -1, 0, 0, 0, 0, 0, -1, -1],
        ),
    ],
)
def test_seam_crossing_hole_grid_kind_and_edge_rule_parity(
    label: str,
    geom: dict[str, object],
    lon: np.ndarray,
    lat: np.ndarray,
    hole_mid_row: int,
    expected_hole_row: list[int],
) -> None:
    reg = rmx.Regions([geom], numbers=[0])
    lon2d, lat2d = np.meshgrid(lon, lat)
    lon1d = lon2d.ravel()
    lat1d = lat2d.ravel()

    for edge_rule in ("regionmask", "inclusive", "all_touched"):
        m1d = reg.mask(lon, lat, edge_rule=edge_rule, as_numpy=True)
        m2d = reg.mask(lon2d, lat2d, edge_rule=edge_rule, as_numpy=True)
        mun = reg.mask(lon1d, lat1d, edge_rule=edge_rule, unstructured=True, as_numpy=True).reshape(m1d.shape)

        np.testing.assert_array_equal(m1d, m2d, err_msg=f"{label} {edge_rule} 1D vs 2D")
        np.testing.assert_array_equal(m1d, mun, err_msg=f"{label} {edge_rule} 1D vs unstructured")

        m3d_full = reg.mask_3D(lon, lat, drop=False, edge_rule=edge_rule, as_numpy=True)
        m3d_drop = reg.mask_3D(lon, lat, drop=True, edge_rule=edge_rule, as_numpy=True)
        np.testing.assert_array_equal(m3d_full, m3d_drop, err_msg=f"{label} {edge_rule} 3D drop parity")
        np.testing.assert_array_equal(m3d_full[0], m1d >= 0, err_msg=f"{label} {edge_rule} 2D vs 3D")

        if edge_rule != "regionmask":
            np.testing.assert_array_equal(
                m1d[hole_mid_row],
                expected_hole_row,
                err_msg=f"{label} {edge_rule} hole interior row",
            )
            # Coastlines (rows 0 & -1) and horizontal hole walls (rows 2 & 4) are included everywhere.
            for row_idx in (0, 2, 4, lat.size - 1):
                np.testing.assert_array_equal(
                    m1d[row_idx],
                    np.zeros(lon.size, dtype=m1d.dtype),
                    err_msg=f"{label} {edge_rule} boundary row {row_idx} (lat={lat[row_idx]})",
                )


def test_hole_interior_grid_drops_inactive_region_under_all_edge_rules() -> None:
    cases = [
        ("south_cap", _south_cap_hole(), np.array([177.0, 180.0, 183.0]), np.array([-76.0, -74.0])),
        ("north_cap", _north_cap_hole(), np.array([177.0, 180.0, 183.0]), np.array([74.0, 76.0])),
        ("band_180", _band_180_hole(), np.array([177.0, 180.0, 183.0]), np.array([-3.0, 3.0])),
        ("band_360", _band_360_hole(), np.array([-3.0, 0.0, 3.0]), np.array([-3.0, 3.0])),
    ]
    for label, geom, lon, lat in cases:
        reg = rmx.Regions([geom], numbers=[0])
        for edge_rule in ("regionmask", "inclusive", "all_touched"):
            m2d = reg.mask(lon, lat, edge_rule=edge_rule, as_numpy=True)
            assert bool(np.all(m2d == -1)), f"{label} {edge_rule} expected all -1, got {m2d.tolist()}"
            m3d_full = reg.mask_3D(lon, lat, drop=False, edge_rule=edge_rule, as_numpy=True)
            m3d_drop = reg.mask_3D(lon, lat, drop=True, edge_rule=edge_rule, as_numpy=True)
            assert not bool(np.any(m3d_full)), f"{label} {edge_rule} mask_3D drop=False must be empty"
            assert m3d_drop.shape == (0, lat.size, lon.size), f"{label} {edge_rule} mask_3D drop=True shape"


def test_unpaired_vertical_cliff_and_notched_full_circle_non_regression() -> None:
    west_cliff_box = {
        "type": "Polygon",
        "coordinates": [[[-180.0, -20.0], [-100.0, -20.0], [-100.0, 20.0], [-180.0, 20.0], [-180.0, -20.0]]],
    }
    r_cliff = rmx.Regions([west_cliff_box], numbers=[0])
    lon_c = np.array([-180.0, -150.0, 175.0, 180.0])
    lat_c = np.array([0.0])
    for edge_rule in ("inclusive", "all_touched"):
        m1d = r_cliff.mask(lon_c, lat_c, edge_rule=edge_rule, as_numpy=True)
        m2d = r_cliff.mask(*np.meshgrid(lon_c, lat_c), edge_rule=edge_rule, as_numpy=True)
        np.testing.assert_array_equal(m1d[0], [0, 0, -1, 0], err_msg=f"west cliff {edge_rule}")
        np.testing.assert_array_equal(m1d, m2d, err_msg=f"west cliff 1D vs 2D {edge_rule}")

    # Full-360° band with a subdivided paired seam in [-20, 0] + [10, 20], an unpaired
    # real coastline cliff on (0, 10) at lon = ±180°, and a seam-crossing hole in [-16, -4].
    notched_band = {
        "type": "Polygon",
        "coordinates": [
            [
                [-180.0, -20.0],
                [0.0, -20.0],
                [180.0, -20.0],
                [180.0, -10.0],
                [180.0, 0.0],
                [170.0, 0.0],
                [170.0, 10.0],
                [180.0, 10.0],
                [180.0, 20.0],
                [0.0, 20.0],
                [-180.0, 20.0],
                [-180.0, -20.0],
            ],
            [[172.0, -16.0], [-172.0, -16.0], [-172.0, -4.0], [172.0, -4.0], [172.0, -16.0]],
        ],
    }
    r_notch = rmx.Regions([notched_band], numbers=[0])
    lon_n = np.array([-180.0, -176.0, -172.0, -168.0, 0.0, 166.0, 170.0, 172.0, 176.0, 180.0])
    lat_n = np.array([-16.0, -10.0, -4.0, 0.0, 5.0, 10.0])
    lon_n2d, lat_n2d = np.meshgrid(lon_n, lat_n)

    for edge_rule in ("inclusive", "all_touched"):
        m1d = r_notch.mask(lon_n, lat_n, edge_rule=edge_rule, as_numpy=True)
        m2d = r_notch.mask(lon_n2d, lat_n2d, edge_rule=edge_rule, as_numpy=True)
        np.testing.assert_array_equal(m1d, m2d, err_msg=f"notched band 1D vs 2D {edge_rule}")
        np.testing.assert_array_equal(
            m1d[1], [-1, -1, 0, 0, 0, 0, 0, 0, -1, -1], err_msg=f"notched hole {edge_rule}"
        )
        np.testing.assert_array_equal(
            m1d[4], [0, 0, 0, 0, 0, 0, 0, -1, -1, 0], err_msg=f"notched cliff {edge_rule}"
        )

    # Active-region consistency: hole-only grid drops region 0, cliff-touching grid keeps region 0.
    m_hole_drop = r_notch.mask_3D(
        np.array([178.0, 180.0, 182.0]),
        np.array([-12.0, -8.0]),
        drop=True,
        edge_rule="all_touched",
        as_numpy=True,
    )
    assert m_hole_drop.shape == (0, 2, 3)
    m_cliff_drop = r_notch.mask_3D(
        np.array([177.0, 179.0, 181.0]),
        np.array([4.0, 6.0]),
        drop=True,
        edge_rule="all_touched",
        as_numpy=True,
    )
    assert m_cliff_drop.shape == (1, 2, 3)
    assert bool(np.any(m_cliff_drop))
