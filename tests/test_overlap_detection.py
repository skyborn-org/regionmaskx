from __future__ import annotations

import numpy as np
import pytest

import regionmaskx as rmx


def _box(x0: float, y0: float, x1: float, y1: float) -> dict[str, object]:
    return {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]],
    }


def _donut(
    outer: tuple[float, float, float, float],
    hole: tuple[float, float, float, float],
) -> dict[str, object]:
    ox0, oy0, ox1, oy1 = outer
    hx0, hy0, hx1, hy1 = hole
    return {
        "type": "Polygon",
        "coordinates": [
            [[ox0, oy0], [ox1, oy0], [ox1, oy1], [ox0, oy1], [ox0, oy0]],
            [[hx0, hy0], [hx0, hy1], [hx1, hy1], [hx1, hy0], [hx0, hy0]],
        ],
    }


def test_lazy_overlap_detection_and_caching_on_overlapping_regions() -> None:
    regions = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(5.0, 5.0, 15.0, 15.0)],
        numbers=[0, 1],
    )
    # Construction is lazy: _overlap stays None until evaluated.
    assert regions._overlap is None
    # __repr__ and _repr_html_ do not trigger geometry scans.
    assert "overlap:  None" in repr(regions)
    assert "overlap=None" in regions._repr_html_()
    assert regions._overlap is None

    # First .overlap read computes in Rust and caches True.
    assert regions.overlap is True
    assert regions._overlap is True
    assert regions.prepared.has_overlap() is True

    lon = np.array([2.0, 7.5, 12.0], dtype=np.float64)
    lat = np.array([2.0, 7.5, 12.0], dtype=np.float64)

    with pytest.raises(ValueError, match="overlapping regions"):
        regions.mask(lon, lat, as_numpy=True)

    with pytest.raises(ValueError, match="overlapping regions"):
        regions.mask_healpix(nside=4, as_numpy=True)

    # Explicit overlap=False override succeeds for both mask() and mask_healpix().
    m2d = regions.mask(lon, lat, overlap=False, as_numpy=True)
    assert m2d.shape == (3, 3)

    mhp = regions.mask_healpix(nside=4, overlap=False, as_numpy=True)
    assert mhp.shape == (12 * 4 * 4,)


def test_explicit_overlap_false_skips_lazy_detection() -> None:
    regions = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(5.0, 5.0, 15.0, 15.0)],
        numbers=[0, 1],
    )
    lon = np.array([2.0, 7.5, 12.0], dtype=np.float64)
    lat = np.array([2.0, 7.5, 12.0], dtype=np.float64)

    m2d = regions.mask(lon, lat, overlap=False, as_numpy=True)
    assert m2d.shape == (3, 3)
    assert regions._overlap is None

    mhp = regions.mask_healpix(nside=4, overlap=False, as_numpy=True)
    assert mhp.shape == (12 * 4 * 4,)
    assert regions._overlap is None


def test_adjacent_shared_edge_and_vertex_regions_do_not_overlap() -> None:
    quads = rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(10.0, 0.0, 20.0, 10.0),
            _box(0.0, 10.0, 10.0, 20.0),
            _box(10.0, 10.0, 20.0, 20.0),
        ],
        numbers=[0, 1, 2, 3],
    )
    assert quads._overlap is None
    assert quads.overlap is False
    assert quads._overlap is False

    lon = np.array([5.0, 10.0, 15.0], dtype=np.float64)
    lat = np.array([5.0, 10.0, 15.0], dtype=np.float64)
    m2d = quads.mask(lon, lat, as_numpy=True)
    assert m2d.shape == (3, 3)
    assert m2d[1, 1] == 0


def test_hole_nested_vs_filled_interior_overlap() -> None:
    nested_in_hole = rmx.Regions(
        [
            _donut((0.0, 0.0, 10.0, 10.0), (2.0, 2.0, 8.0, 8.0)),
            _box(3.0, 3.0, 7.0, 7.0),
        ],
        numbers=[0, 1],
    )
    assert nested_in_hole.overlap is False

    nested_in_filled = rmx.Regions(
        [
            _donut((0.0, 0.0, 10.0, 10.0), (2.0, 2.0, 8.0, 8.0)),
            _box(0.5, 4.0, 1.5, 6.0),
        ],
        numbers=[0, 1],
    )
    assert nested_in_filled.overlap is True


def test_union_resets_overlap_for_lazy_reevaluation() -> None:
    r1 = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[0], overlap=False)
    r2_ov = rmx.Regions([_box(5.0, 5.0, 15.0, 15.0)], numbers=[1], overlap=False)
    r2_adj = rmx.Regions([_box(10.0, 0.0, 20.0, 10.0)], numbers=[1], overlap=False)

    merged_ov = r1.union(r2_ov)
    assert merged_ov._overlap is None
    assert merged_ov.overlap is True

    lon = np.array([2.0, 7.5, 12.0], dtype=np.float64)
    lat = np.array([2.0, 7.5, 12.0], dtype=np.float64)
    with pytest.raises(ValueError, match="overlapping regions"):
        merged_ov.mask(lon, lat, as_numpy=True)

    merged_adj = r1 + r2_adj
    assert merged_adj._overlap is None
    assert merged_adj.overlap is False
    assert merged_adj.mask(lon, lat, as_numpy=True).shape == (3, 3)

    # If either operand already has overlap=True, union preserves True eagerly.
    r_true = rmx.Regions([_box(0.0, 0.0, 10.0, 10.0)], numbers=[0], overlap=True)
    merged_true = r_true.union(r2_adj)
    assert merged_true._overlap is True
    assert merged_true.overlap is True


def test_explicit_init_and_setter_overrides_preserved() -> None:
    # Explicit overlap=False on overlapping polygons is respected.
    forced_false = rmx.Regions(
        [_box(0.0, 0.0, 10.0, 10.0), _box(5.0, 5.0, 15.0, 15.0)],
        numbers=[0, 1],
        overlap=False,
    )
    assert forced_false._overlap is False
    assert forced_false.overlap is False

    # Setter can reset to None to trigger lazy re-evaluation.
    forced_false.overlap = None
    assert forced_false._overlap is None
    assert forced_false.overlap is True

    # Setter can explicitly override back to False.
    forced_false.overlap = False
    assert forced_false.overlap is False


def test_antimeridian_overlapping_regions() -> None:
    anti = rmx.Regions(
        [
            {
                "type": "Polygon",
                "coordinates": [
                    [[170.0, -10.0], [-170.0, -10.0], [-170.0, 10.0], [170.0, 10.0], [170.0, -10.0]]
                ],
            },
            _box(-175.0, -5.0, -165.0, 5.0),
        ],
        numbers=[0, 1],
    )
    assert anti.prepared.has_overlap() is True
    assert anti.overlap is True


def test_mask_geopandas_raises_on_overlapping_polygons() -> None:
    gpd = pytest.importorskip("geopandas")
    shapely_geom = pytest.importorskip("shapely.geometry")

    gdf = gpd.GeoDataFrame(
        {"id": [0, 1]},
        geometry=[
            shapely_geom.box(0.0, 0.0, 10.0, 10.0),
            shapely_geom.box(5.0, 5.0, 15.0, 15.0),
        ],
    )
    lon = np.array([2.0, 7.5, 12.0], dtype=np.float64)
    lat = np.array([2.0, 7.5, 12.0], dtype=np.float64)

    with pytest.raises(ValueError, match="overlapping regions"):
        rmx.mask_geopandas(gdf, lon, lat, numbers="id", as_numpy=True)


def test_subset_and_to_crs_do_not_leak_stale_cached_overlap() -> None:
    regions = rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(5.0, 5.0, 15.0, 15.0),
            _box(30.0, 30.0, 40.0, 40.0),
        ],
        numbers=[0, 1, 2],
        crs="EPSG:4326",
    )
    assert regions.overlap is True
    assert regions._overlap is True

    lon = np.array([2.0, 7.5, 35.0], dtype=np.float64)
    lat = np.array([2.0, 7.5, 35.0], dtype=np.float64)

    # Single-region subset cannot overlap.
    single = regions[[0]]
    assert single._overlap is False
    assert single.overlap is False
    assert single.mask(lon, lat, as_numpy=True).shape == (3, 3)

    # _OneRegion.mask() goes through single-region subsetting and must succeed.
    assert regions[0].mask(lon, lat, as_numpy=True).shape == (3, 3)

    # Disjoint two-region subset resets stale True -> None and lazily recomputes False.
    disjoint_sub = regions[[0, 2]]
    assert disjoint_sub._overlap is None
    assert disjoint_sub.overlap is False
    assert disjoint_sub._overlap is False
    m_disjoint = disjoint_sub.mask(lon, lat, as_numpy=True)
    assert m_disjoint.shape == (3, 3)
    assert m_disjoint[0, 0] == 0
    assert m_disjoint[2, 2] == 2

    # Overlapping two-region subset resets stale True -> None and lazily recomputes True.
    ov_sub = regions[[0, 1]]
    assert ov_sub._overlap is None
    assert ov_sub.overlap is True

    # Non-overlapping parent preserves overlap=False on subsets without extra scans.
    non_ov = rmx.Regions(
        [
            _box(0.0, 0.0, 10.0, 10.0),
            _box(10.0, 0.0, 20.0, 10.0),
            _box(20.0, 0.0, 30.0, 10.0),
        ],
        numbers=[0, 1, 2],
        crs="EPSG:4326",
    )
    assert non_ov.overlap is False
    assert non_ov[[0, 2]]._overlap is False

    # Reprojection resets cached True -> None so overlap is lazily recomputed in target CRS.
    pytest.importorskip("pyproj")
    reproj_ov = regions.to_crs("EPSG:3857")
    assert reproj_ov._overlap is None
    assert reproj_ov.overlap is True

    reproj_single = single.to_crs("EPSG:3857")
    assert reproj_single._overlap is False
    assert reproj_single.overlap is False


def test_identical_notched_polar_caps_detect_overlap() -> None:
    def _notched_cap(pole_sign: float, base_lat: float, notch_lat: float) -> dict[str, object]:
        notch_lons = [-157.5, -112.5, -67.5, -22.5, 0.0, 22.5, 67.5, 112.5, 157.5]
        coords: list[list[float]] = []
        for m in notch_lons:
            coords.append([m - 1.5, pole_sign * base_lat])
            coords.append([m, pole_sign * notch_lat])
            coords.append([m + 1.5, pole_sign * base_lat])
        coords.append(coords[0])
        return {"type": "Polygon", "coordinates": [coords]}

    for pole_sign in (1.0, -1.0):
        for notch_lat in (89.999_999_5, 90.0):
            cap = _notched_cap(pole_sign, 70.0, notch_lat)
            r = rmx.Regions([cap, cap], numbers=[0, 1])
            assert r.prepared.has_overlap() is True
            assert r.overlap is True

            open_coords = cap["coordinates"][0][:-1]  # type: ignore[index]
            closed_coords = [
                [-180.0, pole_sign * 70.0],
                *open_coords,
                [180.0, pole_sign * 70.0],
                [180.0, pole_sign * 90.0],
                [-180.0, pole_sign * 90.0],
                [-180.0, pole_sign * 70.0],
            ]
            closed_cap = {"type": "Polygon", "coordinates": [closed_coords]}
            r_closed = rmx.Regions([closed_cap, closed_cap], numbers=[0, 1])
            assert r_closed.prepared.has_overlap() is True
            assert r_closed.overlap is True


def test_prime_meridian_360_crossing_polygon_overlap_and_mask() -> None:
    for ring in (
        [[350.0, -10.0], [10.0, -10.0], [10.0, 10.0], [350.0, 10.0], [350.0, -10.0]],
        [[350.0, -10.0], [355.0, -10.0], [10.0, -10.0], [10.0, 10.0], [350.0, 10.0], [350.0, -10.0]],
    ):
        pm_poly = {"type": "Polygon", "coordinates": [ring]}
        r_ov = rmx.Regions([pm_poly, _box(5.0, -5.0, 15.0, 5.0)], numbers=[0, 1])
        assert r_ov.prepared.has_overlap() is True
        assert r_ov.overlap is True

        r_disjoint = rmx.Regions([pm_poly, _box(20.0, -5.0, 30.0, 5.0)], numbers=[0, 1])
        assert r_disjoint.prepared.has_overlap() is False
        assert r_disjoint.overlap is False

        lon = np.array([355.0, 0.0, 5.0, 25.0], dtype=np.float64)
        lat = np.array([0.0], dtype=np.float64)
        m = r_disjoint.mask(lon, lat, as_numpy=True)
        np.testing.assert_array_equal(m[0], [0, 0, 0, 1])


def test_polar_and_global_cut_seam_crossing_holes() -> None:
    # 1. [-180, 180] global ocean with antimeridian-crossing hole and island strictly inside vs crossing hole wall.
    ocean_180 = {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, -90.0], [180.0, -90.0], [180.0, 90.0], [-180.0, 90.0], [-180.0, -90.0]],
            [[170.0, -20.0], [-170.0, -20.0], [-170.0, -10.0], [170.0, -10.0], [170.0, -20.0]],
        ],
    }
    fiji_inside = {
        "type": "Polygon",
        "coordinates": [[[175.0, -18.0], [-175.0, -18.0], [-175.0, -12.0], [175.0, -12.0], [175.0, -18.0]]],
    }
    fiji_hitting_wall = {
        "type": "Polygon",
        "coordinates": [[[165.0, -18.0], [-175.0, -18.0], [-175.0, -12.0], [165.0, -12.0], [165.0, -18.0]]],
    }

    r_180_in = rmx.Regions([ocean_180, fiji_inside], numbers=[0, 1])
    assert r_180_in.prepared.has_overlap() is False
    assert r_180_in.overlap is False
    m_180 = r_180_in.mask(
        np.array([165.0, 172.0, 178.0, 180.0, -178.0, -172.0, -165.0], dtype=np.float64),
        np.array([-15.0], dtype=np.float64),
        as_numpy=True,
    )
    np.testing.assert_array_equal(m_180[0], [0, -1, 1, 1, 1, -1, 0])

    r_180_hit = rmx.Regions([ocean_180, fiji_hitting_wall], numbers=[0, 1])
    assert r_180_hit.prepared.has_overlap() is True
    assert r_180_hit.overlap is True

    # 2. [0, 360] global ocean with Prime-Meridian-crossing hole and island strictly inside vs crossing hole wall.
    ocean_360 = {
        "type": "Polygon",
        "coordinates": [
            [[0.0, -90.0], [360.0, -90.0], [360.0, 90.0], [0.0, 90.0], [0.0, -90.0]],
            [[350.0, -20.0], [10.0, -20.0], [10.0, -10.0], [350.0, -10.0], [350.0, -20.0]],
        ],
    }
    prime_inside = {
        "type": "Polygon",
        "coordinates": [[[355.0, -18.0], [5.0, -18.0], [5.0, -12.0], [355.0, -12.0], [355.0, -18.0]]],
    }
    prime_hitting_wall = {
        "type": "Polygon",
        "coordinates": [[[355.0, -18.0], [15.0, -18.0], [15.0, -12.0], [355.0, -12.0], [355.0, -18.0]]],
    }

    r_360_in = rmx.Regions([ocean_360, prime_inside], numbers=[0, 1])
    assert r_360_in.prepared.has_overlap() is False
    assert r_360_in.overlap is False
    m_360 = r_360_in.mask(
        np.array([345.0, 352.0, 358.0, 0.0, 2.0, 8.0, 15.0], dtype=np.float64),
        np.array([-15.0], dtype=np.float64),
        as_numpy=True,
    )
    np.testing.assert_array_equal(m_360[0], [0, -1, 1, 1, 1, -1, 0])

    r_360_hit = rmx.Regions([ocean_360, prime_hitting_wall], numbers=[0, 1])
    assert r_360_hit.prepared.has_overlap() is True
    assert r_360_hit.overlap is True

    # 3. Explicitly closed North Polar cap [-180, 180] x [70, 90] with antimeridian hole.
    closed_cap = {
        "type": "Polygon",
        "coordinates": [
            [[-180.0, 70.0], [180.0, 70.0], [180.0, 90.0], [-180.0, 90.0], [-180.0, 70.0]],
            [[170.0, 75.0], [-170.0, 75.0], [-170.0, 85.0], [170.0, 85.0], [170.0, 75.0]],
        ],
    }
    cap_island_inside = {
        "type": "Polygon",
        "coordinates": [[[175.0, 78.0], [-175.0, 78.0], [-175.0, 82.0], [175.0, 82.0], [175.0, 78.0]]],
    }
    cap_island_hitting_wall = {
        "type": "Polygon",
        "coordinates": [[[175.0, 78.0], [-175.0, 78.0], [-175.0, 87.0], [175.0, 87.0], [175.0, 78.0]]],
    }

    r_cap_in = rmx.Regions([closed_cap, cap_island_inside], numbers=[0, 1])
    assert r_cap_in.prepared.has_overlap() is False
    assert r_cap_in.overlap is False

    r_cap_hit = rmx.Regions([closed_cap, cap_island_hitting_wall], numbers=[0, 1])
    assert r_cap_hit.prepared.has_overlap() is True
    assert r_cap_hit.overlap is True
