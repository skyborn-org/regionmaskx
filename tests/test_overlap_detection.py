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
