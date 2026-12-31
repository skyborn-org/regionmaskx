"""Tests for full regionmask Cartopy plotting API parity and multipolygon labeling."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import regionmaskx as rmx
from regionmaskx.plot import plot_regions_axes, plot_regions_cartopy


def _make_sample_regions() -> rmx.Regions:
    """Create a 2-region collection (one single polygon, one multi-part GeoJSON polygon) without Shapely."""
    box = {
        "type": "Polygon",
        "coordinates": [[[-20.0, 10.0], [0.0, 10.0], [0.0, 30.0], [-20.0, 30.0], [-20.0, 10.0]]],
    }
    multipoly = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[10.0, 0.0], [30.0, 0.0], [30.0, 20.0], [10.0, 20.0], [10.0, 0.0]]],
            [[[40.0, 0.0], [44.0, 0.0], [44.0, 4.0], [40.0, 4.0], [40.0, 0.0]]],
        ],
    }
    return rmx.Regions([box, multipoly], numbers=[1, 2], names=["West", "EastMulti"], abbrevs=["W", "EM"])


def test_cartopy_plot_signature_parity() -> None:
    expected_defaults: dict[str, Any] = {
        "projection": None,
        "ax": None,
        "add_label": True,
        "label": "number",
        "add_coastlines": True,
        "add_ocean": False,
        "line_kws": None,
        "text_kws": None,
        "resolution": "110m",
        "add_land": False,
        "coastline_kws": None,
        "ocean_kws": None,
        "land_kws": None,
        "label_multipolygon": "largest",
        "tolerance": "auto",
        "transform": None,
        "label_offset": None,
        "proj": None,
    }
    r = _make_sample_regions()
    targets = [
        ("plot_regions_cartopy", plot_regions_cartopy, "regions"),
        ("Regions.plot", rmx.Regions.plot, "self"),
        ("_OneRegion.plot", type(r[1]).plot, "self"),
    ]
    for label, fn, first_param in targets:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        assert params[0].name == first_param, label
        assert params[1].name == "projection", label
        assert params[1].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD, label
        for name, default in expected_defaults.items():
            assert name in sig.parameters, f"{label} missing {name}"
            assert sig.parameters[name].default == default, f"{label}.{name} default mismatch"


def test_cartopy_plot_canonical_calls_regions_and_oneregion() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()
    one = r[1]

    for obj in (r, one):
        ax1 = obj.plot()
        assert isinstance(ax1.projection, ccrs.PlateCarree)
        plt.close(ax1.figure)

        ax2 = obj.plot(ccrs.Robinson())
        assert isinstance(ax2.projection, ccrs.Robinson)
        plt.close(ax2.figure)

        ax3 = obj.plot(projection=ccrs.Robinson())
        assert isinstance(ax3.projection, ccrs.Robinson)
        plt.close(ax3.figure)

        ax4 = obj.plot(add_ocean=True, add_land=True, resolution="50m")
        assert isinstance(ax4.projection, ccrs.PlateCarree)
        plt.close(ax4.figure)


def test_cartopy_plot_deprecated_proj_and_conflicts() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    with pytest.warns(DeprecationWarning, match="proj"):
        ax = r.plot(proj=ccrs.PlateCarree(), add_coastlines=False)
    assert isinstance(ax.projection, ccrs.PlateCarree)
    plt.close(ax.figure)

    with pytest.raises(ValueError, match="Cannot pass both 'projection' and deprecated 'proj'"):
        r.plot(projection=ccrs.PlateCarree(), proj=ccrs.Robinson())

    fig, existing_ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    try:
        with pytest.raises(ValueError, match="Cannot pass both 'ax' and 'projection'"):
            r.plot(ax=existing_ax, projection=ccrs.Robinson())

        with pytest.warns(DeprecationWarning, match="proj"):
            with pytest.raises(ValueError, match="Cannot pass both 'ax' and 'projection'"):
                r.plot(ax=existing_ax, proj=ccrs.Robinson())
    finally:
        plt.close(fig)


def test_cartopy_plot_viewport_extent_behavior() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    # Newly created GeoAxes should have global extent set.
    ax_new = r.plot(add_coastlines=False)
    try:
        ext = ax_new.get_extent(crs=ccrs.PlateCarree())
        assert ext[0] == pytest.approx(-180.0, abs=1e-6)
        assert ext[1] == pytest.approx(180.0, abs=1e-6)
        assert ext[2] == pytest.approx(-90.0, abs=1e-6)
        assert ext[3] == pytest.approx(90.0, abs=1e-6)
    finally:
        plt.close(ax_new.figure)

    # Pre-existing GeoAxes must preserve its configured extent.
    fig, ax_existing = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    try:
        custom_extent = [-25.0, 50.0, -10.0, 40.0]
        ax_existing.set_extent(custom_extent, crs=ccrs.PlateCarree())
        before = ax_existing.get_extent(crs=ccrs.PlateCarree())
        r.plot(ax=ax_existing, add_coastlines=False)
        after = ax_existing.get_extent(crs=ccrs.PlateCarree())
        np.testing.assert_allclose(after, before, atol=1e-6)
    finally:
        plt.close(fig)


def test_cartopy_plot_feature_layers_and_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")
    cfeature = pytest.importorskip("cartopy.feature")

    r = _make_sample_regions()

    fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    coastline_calls: list[dict[str, Any]] = []
    added_features: list[Any] = []

    monkeypatch.setattr(ax, "coastlines", lambda **kw: coastline_calls.append(kw))
    monkeypatch.setattr(ax, "add_feature", lambda feat, **kw: added_features.append(feat))

    try:
        r.plot(
            ax=ax,
            resolution="50m",
            add_coastlines=True,
            coastline_kws={"linewidth": 1.25},
            add_ocean=True,
            ocean_kws={"facecolor": "lightblue", "alpha": 0.5},
            add_land=True,
            land_kws={"color": "0.85"},
        )
    finally:
        plt.close(fig)

    assert len(coastline_calls) == 1
    assert coastline_calls[0]["resolution"] == "50m"
    assert coastline_calls[0]["linewidth"] == 1.25
    assert coastline_calls[0]["color"] == "0.5"

    assert len(added_features) == 2
    ocean_feat, land_feat = added_features
    assert isinstance(ocean_feat, cfeature.NaturalEarthFeature)
    assert (ocean_feat.category, ocean_feat.name, ocean_feat.scale) == ("physical", "ocean", "50m")
    assert ocean_feat.kwargs["facecolor"] == "lightblue"
    assert ocean_feat.kwargs["alpha"] == 0.5
    assert ocean_feat.kwargs["zorder"] == -1

    assert isinstance(land_feat, cfeature.NaturalEarthFeature)
    assert (land_feat.category, land_feat.name, land_feat.scale) == ("physical", "land", "50m")
    assert land_feat.kwargs["color"] == "0.85"
    assert "facecolor" not in land_feat.kwargs
    assert "edgecolor" not in land_feat.kwargs
    assert land_feat.kwargs["zorder"] == -1


def test_cartopy_plot_validation_errors() -> None:
    pytest.importorskip("matplotlib")
    pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    with pytest.raises(ValueError, match="resolution"):
        r.plot(resolution="250m")

    with pytest.raises(ValueError, match="label"):
        r.plot(label="bad", add_label=False)

    with pytest.raises(ValueError, match="label_multipolygon"):
        r.plot(label_multipolygon="first", add_label=False)

    for bad_tol in ("invalid", 0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance"):
            r.plot(tolerance=bad_tol)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="label_multipolygon"):
        r.plot_regions(label_multipolygon="first", add_label=False)


def test_cartopy_plot_tolerance_densification_and_transform() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    # PlateCarree with tolerance="auto": no densification -> 5 ring vertices + CLOSEPOLY = 6.
    ax_pc_auto = r.plot(add_coastlines=False, add_label=False, tolerance="auto")
    try:
        pc = ax_pc_auto.collections[0]
        lengths = [len(p.vertices) for p in pc.get_paths()]
        assert lengths == [6, 6, 6]
        for p in pc.get_paths():
            np.testing.assert_allclose(p.vertices[0], p.vertices[-2])
    finally:
        plt.close(ax_pc_auto.figure)

    # Explicit tolerance=2.0 densifies the 20-degree edges.
    ax_pc_dense = r.plot(add_coastlines=False, add_label=False, tolerance=2.0)
    try:
        lengths = [len(p.vertices) for p in ax_pc_dense.collections[0].get_paths()]
        assert lengths[0] > 6
        assert lengths[1] > 6
    finally:
        plt.close(ax_pc_dense.figure)

    # Robinson with tolerance="auto" densifies; tolerance=None does not.
    ax_rob_auto = r.plot(ccrs.Robinson(), add_coastlines=False, add_label=False, tolerance="auto")
    try:
        lengths = [len(p.vertices) for p in ax_rob_auto.collections[0].get_paths()]
        assert lengths[0] > 6
        assert lengths[1] > 6
    finally:
        plt.close(ax_rob_auto.figure)

    ax_rob_none = r.plot(ccrs.Robinson(), add_coastlines=False, add_label=False, tolerance=None)
    try:
        lengths = [len(p.vertices) for p in ax_rob_none.collections[0].get_paths()]
        assert lengths == [6, 6, 6]
    finally:
        plt.close(ax_rob_none.figure)

    # Custom transform is preserved on PolyCollection and text artists.
    custom_crs = ccrs.PlateCarree(central_longitude=180.0)
    ax_tr = r.plot(add_coastlines=False, transform=custom_crs)
    try:
        assert len(ax_tr.collections) == 1
        assert len(ax_tr.texts) == 2
    finally:
        plt.close(ax_tr.figure)


@pytest.mark.parametrize("method", ["plot_regions", "plot"])
def test_multipolygon_labeling_largest_and_all(method: str) -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if method == "plot":
        pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()
    extra = {"add_coastlines": False} if method == "plot" else {}

    # Default: label_multipolygon="largest" -> 2 labels total (one per region, at largest part).
    ax_largest = getattr(r, method)(label="abbrev", **extra)
    try:
        assert len(ax_largest.texts) == 2
        assert [t.get_text() for t in ax_largest.texts] == ["W", "EM"]
        assert ax_largest.texts[0].get_position() == pytest.approx((-10.0, 20.0))
        assert ax_largest.texts[1].get_position() == pytest.approx((20.0, 10.0))
    finally:
        plt.close(ax_largest.figure)

    # label_multipolygon="all" -> 3 labels total (W + both parts of EM), with label_offset applied.
    ax_all = getattr(r, method)(
        label="abbrev",
        label_multipolygon="all",
        label_offset={"EM": (1.0, -0.5)},
        **extra,
    )
    try:
        assert len(ax_all.texts) == 3
        assert [t.get_text() for t in ax_all.texts] == ["W", "EM", "EM"]
        assert ax_all.texts[0].get_position() == pytest.approx((-10.0, 20.0))
        assert ax_all.texts[1].get_position() == pytest.approx((21.0, 9.5))
        assert ax_all.texts[2].get_position() == pytest.approx((43.0, 1.5))
    finally:
        plt.close(ax_all.figure)


def test_plot_regions_axes_does_not_require_shapely() -> None:
    """Verify plot_regions_axes and multipolygon labeling never import shapely."""
    pytest.importorskip("matplotlib")
    code = (
        "import json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        "import regionmaskx as rmx; "
        "mp = {'type': 'MultiPolygon', 'coordinates': ["
        "[[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]], "
        "[[[20.0, 0.0], [22.0, 0.0], [22.0, 2.0], [20.0, 2.0], [20.0, 0.0]]]"
        "]}; "
        "r = rmx.Regions([mp], names=['M'], abbrevs=['M']); "
        "ax = r.plot_regions(label='abbrev', label_multipolygon='all'); "
        "assert len(ax.texts) == 2; "
        "plt.close(ax.figure); "
        "print(json.dumps('shapely' in sys.modules))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout.strip()) is False


def test_plot_regions_signature_parity() -> None:
    expected_kwonly_defaults: dict[str, Any] = {
        "add_label": True,
        "label": "number",
        "line_kws": None,
        "text_kws": None,
        "label_multipolygon": "largest",
        "tolerance": "auto",
        "transform": None,
        "label_offset": None,
    }
    r = _make_sample_regions()
    targets = [
        ("plot_regions_axes", plot_regions_axes, "regions"),
        ("Regions.plot_regions", rmx.Regions.plot_regions, "self"),
        ("_OneRegion.plot_regions", type(r[1]).plot_regions, "self"),
    ]
    for label, fn, first_param in targets:
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        assert params[0].name == first_param, label
        assert params[1].name == "ax", label
        assert params[1].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD, label
        assert params[1].default is None, label
        for name, default in expected_kwonly_defaults.items():
            assert name in sig.parameters, f"{label} missing {name}"
            assert sig.parameters[name].kind == inspect.Parameter.KEYWORD_ONLY, (
                f"{label}.{name} kind mismatch"
            )
            assert sig.parameters[name].default == default, f"{label}.{name} default mismatch"


def test_plot_regions_positional_ax_and_geoaxes_transforms() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()
    one = r[1]

    # Positional ax on plain Axes for both Regions and _OneRegion.
    for obj, expected_texts in ((r, 2), (one, 1)):
        fig, plain_ax = plt.subplots()
        try:
            returned = obj.plot_regions(plain_ax)
            assert returned is plain_ax
            assert len(plain_ax.collections) == 1
            assert len(plain_ax.texts) == expected_texts
        finally:
            plt.close(fig)

    # Positional ax on projected GeoAxes applies ccrs.PlateCarree() automatically.
    for obj, expected_texts in ((r, 2), (one, 1)):
        fig, geo_ax = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
        try:
            returned = obj.plot_regions(geo_ax)
            assert returned is geo_ax
            assert len(geo_ax.collections) == 1
            assert len(geo_ax.texts) == expected_texts
            expected_tr = ccrs.PlateCarree()._as_mpl_transform(geo_ax)
            assert geo_ax.collections[0].get_transform() == expected_tr
            assert geo_ax.texts[0].get_transform() == expected_tr
        finally:
            plt.close(fig)

    # Explicit transform argument is preserved instead of forcing PlateCarree().
    custom_crs = ccrs.PlateCarree(central_longitude=180.0)
    fig, geo_ax_tr = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        r.plot_regions(geo_ax_tr, transform=custom_crs)
        expected_custom_tr = custom_crs._as_mpl_transform(geo_ax_tr)
        assert geo_ax_tr.collections[0].get_transform() == expected_custom_tr
        assert geo_ax_tr.texts[0].get_transform() == expected_custom_tr
    finally:
        plt.close(fig)

    # Explicit line_kws["transform"] override applies to both outlines and labels, while
    # explicit text_kws["transform"] still takes precedence for labels.
    fig, geo_ax_lk = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        r.plot_regions(geo_ax_lk, line_kws={"transform": custom_crs})
        expected_custom_tr = custom_crs._as_mpl_transform(geo_ax_lk)
        assert geo_ax_lk.collections[0].get_transform() == expected_custom_tr
        assert len(geo_ax_lk.texts) == 2
        for txt in geo_ax_lk.texts:
            assert txt.get_transform() == expected_custom_tr
    finally:
        plt.close(fig)

    other_crs = ccrs.PlateCarree(central_longitude=90.0)
    fig, geo_ax_split = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        r.plot_regions(
            geo_ax_split,
            line_kws={"transform": custom_crs},
            text_kws={"transform": other_crs},
        )
        assert geo_ax_split.collections[0].get_transform() == custom_crs._as_mpl_transform(geo_ax_split)
        for txt in geo_ax_split.texts:
            assert txt.get_transform() == other_crs._as_mpl_transform(geo_ax_split)
    finally:
        plt.close(fig)

    # Cartopy plot() also synchronizes line_kws["transform"] with label transforms.
    fig, geo_ax_plot_lk = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        r.plot(ax=geo_ax_plot_lk, add_coastlines=False, line_kws={"transform": custom_crs})
        expected_custom_tr = custom_crs._as_mpl_transform(geo_ax_plot_lk)
        assert geo_ax_plot_lk.collections[0].get_transform() == expected_custom_tr
        for txt in geo_ax_plot_lk.texts:
            assert txt.get_transform() == expected_custom_tr
    finally:
        plt.close(fig)


def test_plot_regions_tolerance_validation_and_densification() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    for bad_tol in ("invalid", 0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance"):
            r.plot_regions(tolerance=bad_tol)  # type: ignore[arg-type]

    # Plain Axes: tolerance="auto" does not densify; explicit float does.
    fig, ax_plain = plt.subplots()
    try:
        r.plot_regions(ax_plain, add_label=False, tolerance="auto")
        assert [len(p.vertices) for p in ax_plain.collections[0].get_paths()] == [6, 6, 6]
    finally:
        plt.close(fig)

    fig, ax_plain_dense = plt.subplots()
    try:
        r.plot_regions(ax_plain_dense, add_label=False, tolerance=2.0)
        lengths = [len(p.vertices) for p in ax_plain_dense.collections[0].get_paths()]
        assert lengths[0] > 6
        assert lengths[1] > 6
    finally:
        plt.close(fig)

    # PlateCarree GeoAxes: tolerance="auto" does not densify.
    fig, ax_pc = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    try:
        r.plot_regions(ax_pc, add_label=False, tolerance="auto")
        assert [len(p.vertices) for p in ax_pc.collections[0].get_paths()] == [6, 6, 6]
    finally:
        plt.close(fig)

    # Robinson GeoAxes: tolerance="auto" densifies; tolerance=None does not.
    fig, ax_rob_auto = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        r.plot_regions(ax_rob_auto, add_label=False, tolerance="auto")
        lengths = [len(p.vertices) for p in ax_rob_auto.collections[0].get_paths()]
        assert lengths[0] > 6
        assert lengths[1] > 6
    finally:
        plt.close(fig)

    fig, ax_rob_none = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        r.plot_regions(ax_rob_none, add_label=False, tolerance=None)
        assert [len(p.vertices) for p in ax_rob_none.collections[0].get_paths()] == [6, 6, 6]
    finally:
        plt.close(fig)


def test_plot_regions_preserves_geoaxes_extent_and_autoscales_plain_axes() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    # Pre-existing PlateCarree GeoAxes preserves its configured extent.
    fig, ax_pc = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    try:
        ax_pc.set_extent([-25.0, 50.0, -10.0, 40.0], crs=ccrs.PlateCarree())
        before = ax_pc.get_extent(crs=ccrs.PlateCarree())
        r.plot_regions(ax_pc, add_label=False)
        after = ax_pc.get_extent(crs=ccrs.PlateCarree())
        np.testing.assert_allclose(after, before, atol=1e-6)
    finally:
        plt.close(fig)

    # Pre-existing Robinson GeoAxes with global extent preserves its projected extent.
    fig, ax_rob = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
    try:
        ax_rob.set_global()
        before_xlim = ax_rob.get_xlim()
        before_ylim = ax_rob.get_ylim()
        r.plot_regions(ax_rob, add_label=False)
        np.testing.assert_allclose(ax_rob.get_xlim(), before_xlim, rtol=1e-6)
        np.testing.assert_allclose(ax_rob.get_ylim(), before_ylim, rtol=1e-6)
    finally:
        plt.close(fig)

    # Fresh Cartopy GeoAxes without prior set_extent/set_global autoscales to encompass regions.
    for proj in (
        ccrs.PlateCarree(),
        ccrs.Robinson(),
        ccrs.LambertConformal(central_longitude=10.0, central_latitude=15.0),
    ):
        fig, fresh_ax = plt.subplots(subplot_kw={"projection": proj})
        try:
            r.plot_regions(fresh_ax, add_label=False)
            xlim = fresh_ax.get_xlim()
            ylim = fresh_ax.get_ylim()
            assert not (np.allclose(xlim, (0.0, 1.0)) and np.allclose(ylim, (0.0, 1.0)))
            sample_lons = np.array([-20.0, 0.0, 10.0, 30.0, 44.0], dtype=np.float64)
            sample_lats = np.array([10.0, 30.0, 0.0, 20.0, 4.0], dtype=np.float64)
            pts = proj.transform_points(ccrs.PlateCarree(), sample_lons, sample_lats)
            assert xlim[0] <= float(np.min(pts[:, 0])) + 1e-6
            assert xlim[1] >= float(np.max(pts[:, 0])) - 1e-6
            assert ylim[0] <= float(np.min(pts[:, 1])) + 1e-6
            assert ylim[1] >= float(np.max(pts[:, 1])) - 1e-6
        finally:
            plt.close(fig)

    # Fresh Cartopy GeoAxes passed to plot(ax=..., add_coastlines=False) also autoscales cleanly.
    fig, fresh_plot_ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    try:
        r.plot(ax=fresh_plot_ax, add_coastlines=False, add_label=False)
        xlim = fresh_plot_ax.get_xlim()
        ylim = fresh_plot_ax.get_ylim()
        assert xlim[0] <= -20.0 and xlim[1] >= 44.0
        assert ylim[0] <= 0.0 and ylim[1] >= 30.0
    finally:
        plt.close(fig)

    # Plain Axes still calls autoscale_view() to fit the plotted polygons.
    fig, ax_plain = plt.subplots()
    try:
        r.plot_regions(ax_plain, add_label=False)
        xlim = ax_plain.get_xlim()
        ylim = ax_plain.get_ylim()
        assert xlim[0] <= -20.0 and xlim[1] >= 44.0
        assert ylim[0] <= 0.0 and ylim[1] >= 30.0
    finally:
        plt.close(fig)


def test_plot_regions_plain_axes_does_not_import_cartopy_or_shapely() -> None:
    """Verify plot_regions on plain Axes (explicit or active gca) never imports cartopy or shapely."""
    pytest.importorskip("matplotlib")
    code = (
        "import json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; "
        "import regionmaskx as rmx; "
        "box = {'type': 'Polygon', 'coordinates': [[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]]]}; "
        "r = rmx.Regions([box], names=['B'], abbrevs=['B']); "
        "fig, ax = plt.subplots(); "
        "assert r.plot_regions(ax, label='abbrev') is ax; "
        "assert r.plot_regions(label='abbrev') is ax; "
        "plt.close(fig); "
        "ax_new = r.plot_regions(label='abbrev'); "
        "plt.close(ax_new.figure); "
        "print(json.dumps({'cartopy': 'cartopy' in sys.modules, 'shapely': 'shapely' in sys.modules}))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
    loaded = json.loads(proc.stdout.strip())
    assert loaded == {"cartopy": False, "shapely": False}


def test_plot_regions_reuses_active_axes_plain_and_geoaxes() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()
    one = r[1]

    # Active plain Matplotlib Axes is reused by plot_regions() without creating a new figure.
    for obj, expected_texts in ((r, 2), (one, 1)):
        plt.close("all")
        fig, plain_ax = plt.subplots()
        try:
            fignums_before = list(plt.get_fignums())
            returned = obj.plot_regions()
            assert returned is plain_ax
            assert plt.get_fignums() == fignums_before
            assert len(plain_ax.collections) == 1
            assert len(plain_ax.texts) == expected_texts
        finally:
            plt.close(fig)

    # Active Cartopy GeoAxes is reused by plot_regions() and preserves its configured extent.
    for obj, expected_texts in ((r, 2), (one, 1)):
        plt.close("all")
        fig, geo_ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
        try:
            geo_ax.set_extent([-25.0, 50.0, -10.0, 40.0], crs=ccrs.PlateCarree())
            before = geo_ax.get_extent(crs=ccrs.PlateCarree())
            fignums_before = list(plt.get_fignums())
            returned = obj.plot_regions()
            assert returned is geo_ax
            assert plt.get_fignums() == fignums_before
            assert len(geo_ax.collections) == 1
            assert len(geo_ax.texts) == expected_texts
            after = geo_ax.get_extent(crs=ccrs.PlateCarree())
            np.testing.assert_allclose(after, before, atol=1e-6)
        finally:
            plt.close(fig)


def test_cartopy_plot_reuses_active_geoaxes_and_handles_explicit_projection() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()
    one = r[1]

    # Active GeoAxes is reused when ax=None and projection=None, preserving its extent.
    for obj, expected_texts in ((r, 2), (one, 1)):
        plt.close("all")
        fig, geo_ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
        try:
            geo_ax.set_extent([-25.0, 50.0, -10.0, 40.0], crs=ccrs.PlateCarree())
            before = geo_ax.get_extent(crs=ccrs.PlateCarree())
            fignums_before = list(plt.get_fignums())
            returned = obj.plot(add_coastlines=False)
            assert returned is geo_ax
            assert plt.get_fignums() == fignums_before
            assert len(geo_ax.collections) == 1
            assert len(geo_ax.texts) == expected_texts
            after = geo_ax.get_extent(crs=ccrs.PlateCarree())
            np.testing.assert_allclose(after, before, atol=1e-6)
        finally:
            plt.close(fig)

    # Explicit projection creates a new GeoAxes with global extent even when another axes is active.
    plt.close("all")
    fig_existing, existing_ax = plt.subplots()
    try:
        ax_proj = r.plot(projection=ccrs.Robinson(), add_coastlines=False)
        try:
            assert ax_proj is not existing_ax
            assert ax_proj.figure is not fig_existing
            assert isinstance(ax_proj.projection, ccrs.Robinson)
            ext = ax_proj.get_extent(crs=ccrs.PlateCarree())
            assert ext[0] == pytest.approx(-180.0, abs=1.0)
            assert ext[1] == pytest.approx(180.0, abs=1.0)
        finally:
            plt.close(ax_proj.figure)
    finally:
        plt.close(fig_existing)

    # An empty figure with no axes creates a new global GeoAxes instead of calling plt.gca().
    plt.close("all")
    empty_fig = plt.figure()
    try:
        ax_new = r.plot(add_coastlines=False)
        try:
            assert isinstance(ax_new.projection, ccrs.PlateCarree)
            ext = ax_new.get_extent(crs=ccrs.PlateCarree())
            assert ext[0] == pytest.approx(-180.0, abs=1e-6)
            assert ext[1] == pytest.approx(180.0, abs=1e-6)
            assert ext[2] == pytest.approx(-90.0, abs=1e-6)
            assert ext[3] == pytest.approx(90.0, abs=1e-6)
        finally:
            plt.close(ax_new.figure)
    finally:
        plt.close(empty_fig)


def test_cartopy_plot_rejects_non_geoaxes() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    # Explicit plain Matplotlib Axes raises TypeError with plot_regions() guidance.
    plt.close("all")
    fig, plain_ax = plt.subplots()
    try:
        with pytest.raises(TypeError, match=r"GeoAxes.*plot_regions\(\)"):
            r.plot(ax=plain_ax, add_coastlines=False)

        # Active plain Matplotlib Axes with ax=None and projection=None also raises TypeError.
        with pytest.raises(TypeError, match=r"GeoAxes.*plot_regions\(\)"):
            r.plot(add_coastlines=False)
    finally:
        plt.close(fig)

    # Arbitrary non-axes object also raises TypeError.
    with pytest.raises(TypeError, match="GeoAxes"):
        r.plot(ax=object(), add_coastlines=False)


def test_unused_kws_emit_runtime_warning() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pytest.importorskip("cartopy.crs")

    r = _make_sample_regions()

    # plot_regions(): unused text_kws (non-empty and empty dict) emits RuntimeWarning.
    for bad_text_kws in ({"fontsize": 10}, {}):
        plt.close("all")
        with pytest.warns(RuntimeWarning, match=r"'text_kws'.*'add_label'"):
            ax = r.plot_regions(add_label=False, text_kws=bad_text_kws)
        plt.close(ax.figure)

    # plot(): unused text_kws, coastline_kws, ocean_kws, land_kws emit RuntimeWarning.
    cases: list[tuple[dict[str, Any], str]] = [
        (
            {"add_label": False, "text_kws": {"fontsize": 10}, "add_coastlines": False},
            r"'text_kws'.*'add_label'",
        ),
        (
            {"add_coastlines": False, "coastline_kws": {"linewidth": 1.0}},
            r"'coastline_kws'.*'add_coastlines'",
        ),
        (
            {"add_ocean": False, "ocean_kws": {"facecolor": "blue"}, "add_coastlines": False},
            r"'ocean_kws'.*'add_ocean'",
        ),
        (
            {"add_land": False, "land_kws": {"facecolor": "green"}, "add_coastlines": False},
            r"'land_kws'.*'add_land'",
        ),
    ]
    for kwargs, pattern in cases:
        plt.close("all")
        with pytest.warns(RuntimeWarning, match=pattern):
            ax = r.plot(**kwargs)
        plt.close(ax.figure)

    # No RuntimeWarning when flags are enabled or keyword dicts are None.
    plt.close("all")
    import warnings as py_warnings

    with py_warnings.catch_warnings(record=True) as caught:
        py_warnings.simplefilter("always", RuntimeWarning)
        ax1 = r.plot_regions(add_label=True, text_kws={"fontsize": 9})
        plt.close(ax1.figure)
        ax2 = r.plot_regions(add_label=False, text_kws=None)
        plt.close(ax2.figure)
        ax3 = r.plot(add_label=True, text_kws={"fontsize": 9}, add_coastlines=False)
        plt.close(ax3.figure)
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
||||||| parent of c80d402 (Use draw-time axes locator and strict validation in add_mini_axes)


def test_add_mini_axes_tracks_geoaxes_draw_extent_resize_and_override() -> None:
    """Verify add_mini_axes stays inside the parent GeoAxes rendered box across draw, set_extent, and resize."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ccrs = pytest.importorskip("cartopy.crs")

    bounds = (0.76, 0.03, 0.22, 0.28)
    fig, ax = plt.subplots(figsize=(8, 4), subplot_kw={"projection": ccrs.PlateCarree()})
    try:
        ax.set_extent([70.0, 140.0, 15.0, 55.0], crs=ccrs.PlateCarree())
        mini = rmx.add_mini_axes(ax, bounds=bounds, extent=(105.0, 123.0, 2.0, 24.0))

        for size, extent in (
            ((8, 4), [70.0, 140.0, 15.0, 55.0]),
            ((8, 4), [73.0, 136.0, 18.0, 54.0]),
            ((10, 4), [73.0, 136.0, 18.0, 54.0]),
            ((4, 10), [73.0, 136.0, 18.0, 54.0]),
        ):
            ax.set_extent(extent, crs=ccrs.PlateCarree())
            fig.set_size_inches(*size)
            fig.canvas.draw()

            parent = ax.get_position(original=False)
            inset = mini.get_position(original=False)
            expected_x0 = parent.x0 + bounds[0] * parent.width
            expected_x1 = expected_x0 + bounds[2] * parent.width
            expected_y0 = parent.y0 + bounds[1] * parent.height
            expected_y1 = expected_y0 + bounds[3] * parent.height

            assert inset.x0 >= expected_x0 - 1e-6
            assert inset.x1 <= expected_x1 + 1e-6
            assert inset.y0 >= expected_y0 - 1e-6
            assert inset.y1 <= expected_y1 + 1e-6
            assert inset.x0 >= parent.x0 - 1e-6
            assert inset.x1 <= parent.x1 + 1e-6
            assert inset.y0 >= parent.y0 - 1e-6
            assert inset.y1 <= parent.y1 + 1e-6

        # Explicit set_position override should be respected across subsequent draws.
        mini.set_position([0.05, 0.05, 0.2, 0.2])
        fig.canvas.draw()
        overridden = mini.get_position(original=False)
        assert overridden.x0 >= 0.05 - 1e-6
        assert overridden.x1 <= 0.25 + 1e-6
        assert overridden.y0 >= 0.05 - 1e-6
        assert overridden.y1 <= 0.25 + 1e-6
    finally:
        plt.close(fig)


def test_add_mini_axes_validates_inputs() -> None:
    """Verify add_mini_axes rejects detached axes and invalid bounds, extent, or frame_lw."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with pytest.raises(TypeError, match="Axes"):
        rmx.add_mini_axes(object())

    fig, ax = plt.subplots()
    try:
        for bad_bounds in (
            (0.1, 0.1, 0.2),
            (0.1, 0.1, 0.0, 0.2),
            (0.1, 0.1, 0.2, -0.1),
            (float("nan"), 0.1, 0.2, 0.2),
            (0.1, float("inf"), 0.2, 0.2),
            (True, 0.1, 0.2, 0.2),
            "1234",
            np.zeros((2, 2)),
        ):
            with pytest.raises(ValueError, match="bounds"):
                rmx.add_mini_axes(ax, bounds=bad_bounds)  # type: ignore[arg-type]

        for bad_extent in (
            (105.0, 123.0, 2.0),
            (123.0, 105.0, 2.0, 24.0),
            (105.0, 105.0, 2.0, 24.0),
            (105.0, 123.0, 24.0, 2.0),
            (105.0, 123.0, 2.0, float("nan")),
            (105.0, float("inf"), 2.0, 24.0),
            (105.0, 123.0, False, 24.0),
        ):
            with pytest.raises(ValueError, match="extent"):
                rmx.add_mini_axes(ax, extent=bad_extent)  # type: ignore[arg-type]

        for bad_lw in (-0.5, float("nan"), float("inf"), float("-inf"), True, np.bool_(True)):
            with pytest.raises(ValueError, match="frame_lw"):
                rmx.add_mini_axes(ax, frame_lw=bad_lw)  # type: ignore[arg-type]

        ax.remove()
        with pytest.raises(ValueError, match="figure"):
            rmx.add_mini_axes(ax)
    finally:
        plt.close(fig)
