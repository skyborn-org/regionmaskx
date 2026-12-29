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
from regionmaskx.plot import plot_regions_cartopy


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
