"""Tests for escaped HTML and plain-text inspection views in regionmaskx."""

from __future__ import annotations

import numpy as np

import regionmaskx as rmx


def _make_sample_regions(
    n: int = 3,
    *,
    name: str = "sample",
    source: str | None = "unit-test",
    overlap: bool = False,
    crs: str | None = "EPSG:4326",
) -> rmx.Regions:
    outlines = []
    names = []
    abbrevs = []
    for i in range(n):
        x0 = float(i * 10)
        outlines.append(
            np.array(
                [[x0, 0.0], [x0 + 5.0, 0.0], [x0 + 5.0, 5.0], [x0, 5.0], [x0, 0.0]],
                dtype=np.float64,
            )
        )
        names.append(f"Region {i}")
        abbrevs.append(f"R{i}")
    return rmx.Regions(
        outlines,
        names=names,
        abbrevs=abbrevs,
        name=name,
        source=source,
        overlap=overlap,
        crs=crs,
    )


def test_regions_repr_html_metadata_and_escaping() -> None:
    xss = "<script>alert('x')</script>&\"quoted\""
    outlines = [
        np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 5.0], [0.0, 5.0], [0.0, 0.0]]),
    ]
    regs = rmx.Regions(
        outlines,
        names=[xss],
        abbrevs=["<b>A</b>"],
        name=xss,
        source="<img src=x onerror=1>",
        overlap=True,
        crs="EPSG:4326<evil>",
    )
    html_out = regs._repr_html_()
    text_out = repr(regs)

    assert "rmx-card" in html_out
    assert "<script>" not in html_out
    assert "<img src=x" not in html_out
    assert "<b>A</b>" not in html_out
    assert "<evil>" not in html_out
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;&amp;&quot;quoted&quot;" in html_out
    assert "&lt;b&gt;A&lt;/b&gt;" in html_out
    assert "&lt;img src=x onerror=1&gt;" in html_out
    assert "overlap=True" in html_out
    assert "EPSG:4326&lt;evil&gt;" in html_out

    assert "overlap:  True" in text_out
    assert "crs:      EPSG:4326<evil>" in text_out


def test_regions_repr_html_respects_display_max_rows() -> None:
    regs = _make_sample_regions(15)
    with rmx.set_options(display_max_rows=4):
        html_out = regs._repr_html_()
        text_out = repr(regs)

    assert "... 11 more regions" in html_out
    assert "... (11 more)" in text_out
    assert "R3" in html_out
    assert "R4" not in html_out


def test_one_region_repr_html_escaping() -> None:
    outlines = [
        np.array([[1.0, 2.0], [6.0, 2.0], [6.0, 7.0], [1.0, 7.0], [1.0, 2.0]]),
    ]
    regs = rmx.Regions(
        outlines,
        names=["North <Sea>"],
        abbrevs=["N&S"],
        name="ocean<1>",
        crs="EPSG:4326",
    )
    one = regs[0]
    html_out = one._repr_html_()

    assert "rmx-card" in html_out
    assert "regionmaskx._OneRegion" in html_out
    assert "<Sea>" not in html_out
    assert "North &lt;Sea&gt;" in html_out
    assert "N&amp;S" in html_out
    assert "EPSG:4326" in html_out


def test_region_groupby_repr_html() -> None:
    regs = _make_sample_regions(2, name="grp<test>", crs="EPSG:4326")
    lon = np.linspace(0.0, 20.0, 5)
    lat = np.linspace(0.0, 5.0, 4)
    data = np.ones((4, 5), dtype=np.float64)
    gb = regs.groupby(data, lon=lon, lat=lat)

    html_out = gb._repr_html_()
    assert "rmx-card" in html_out
    assert "regionmaskx.RegionGroupBy" in html_out
    assert "grp&lt;test&gt;" in html_out
    assert "(4, 5)" in html_out
    assert "2 regions" in html_out


def test_defined_regions_repr_html() -> None:
    html_out = rmx.defined_regions._repr_html_()
    assert "rmx-card" in html_out
    assert "regionmaskx.defined_regions" in html_out
    assert "giorgi" in html_out
    assert "ar6" in html_out
    assert "natural_earth" in html_out


def test_repr_html_contrast_tokens_and_scroll_wrapper() -> None:
    from regionmaskx._repr import render_html_card

    html_out = render_html_card(
        "regionmaskx.Regions",
        fields=[("crs", "EPSG:4326")],
        sections=[
            (
                "Regions (1)",
                ("#", "abbrev", "name"),
                [[(0, True), ("R0", True), ("Region 0", False)]],
                1,
                "regions",
            )
        ],
    )
    assert "color-scheme: light dark;" in html_out
    assert "rgba(128, 128, 128, 0.9)" not in html_out
    assert "rgba(128, 128, 128, 0.85)" not in html_out
    assert "light-dark(#525252, #b8b8b8)" in html_out
    assert "@media (prefers-color-scheme: dark)" in html_out
    assert ".rmx-table-wrap:focus-visible" in html_out
    assert (
        "<div class='rmx-table-wrap' tabindex='0' role='region' aria-label='Regions (1)'>"
        "<table class='rmx-table'><thead><tr>"
        "<th scope='col'>#</th><th scope='col'>abbrev</th><th scope='col'>name</th>"
        "</tr></thead>"
    ) in html_out
