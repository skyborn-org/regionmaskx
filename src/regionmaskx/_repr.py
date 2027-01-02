"""Shared escaped HTML inspection card helpers for regionmaskx containers."""

from __future__ import annotations

import html
from collections.abc import Iterable, Sequence
from typing import Any

_STYLE = """<style>
.rmx-card {
  color-scheme: light dark;
  --rmx-muted: #525252;
  font-family: var(--jp-ui-font-family, system-ui, -apple-system, sans-serif);
  font-size: 13px;
  line-height: 1.45;
  color: var(--jp-ui-font-color1, inherit);
  background: var(--jp-layout-color1, transparent);
  border: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.32));
  border-left: 3px solid var(--jp-brand-color1, #2b6cb0);
  border-radius: 6px;
  margin: 6px 0;
  max-width: 820px;
  overflow: hidden;
}
@media (prefers-color-scheme: dark) {
  .rmx-card {
    --rmx-muted: #b8b8b8;
  }
}
@supports (color: light-dark(#000, #fff)) {
  .rmx-card {
    --rmx-muted: light-dark(#525252, #b8b8b8);
  }
}
.rmx-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding: 8px 12px;
  background: var(--jp-layout-color2, rgba(128, 128, 128, 0.08));
  border-bottom: 1px solid var(--jp-border-color2, rgba(128, 128, 128, 0.24));
}
.rmx-title {
  font-weight: 600;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
}
.rmx-subtitle {
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  opacity: 0.92;
}
.rmx-badge {
  display: inline-block;
  padding: 1px 7px;
  border-radius: 10px;
  font-size: 11px;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  background: var(--jp-layout-color3, rgba(128, 128, 128, 0.16));
  color: var(--jp-ui-font-color1, inherit);
}
.rmx-body {
  padding: 8px 12px;
}
.rmx-kv {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: 3px 14px;
  margin: 0 0 6px 0;
}
.rmx-kv dt {
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--rmx-muted));
}
.rmx-kv dd {
  margin: 0;
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
  word-break: break-word;
}
.rmx-section {
  margin-top: 6px;
}
.rmx-section summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--rmx-muted));
  user-select: none;
}
.rmx-table-wrap {
  overflow-x: auto;
  max-width: 100%;
  margin-top: 4px;
}
.rmx-table-wrap:focus-visible {
  outline: 2px solid var(--jp-brand-color1, #2b6cb0);
  outline-offset: 2px;
  border-radius: 4px;
}
.rmx-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 0;
  font-size: 12px;
}
.rmx-table th,
.rmx-table td {
  text-align: left;
  padding: 3px 8px;
  border-bottom: 1px solid var(--jp-border-color3, rgba(128, 128, 128, 0.18));
}
.rmx-table th {
  font-weight: 600;
  color: var(--jp-ui-font-color2, var(--rmx-muted));
}
.rmx-code {
  font-family: var(--jp-code-font-family, ui-monospace, SFMono-Regular, monospace);
}
.rmx-muted {
  color: var(--jp-ui-font-color2, var(--rmx-muted));
  font-style: italic;
}
</style>"""


def esc(value: Any) -> str:
    """HTML-escape any value with quotes escaped."""
    return html.escape(str(value), quote=True)


def format_bounds(bounds: tuple[float, float, float, float]) -> str:
    """Format a 4-tuple bounding box concisely."""
    return f"({bounds[0]:.4g}, {bounds[1]:.4g}, {bounds[2]:.4g}, {bounds[3]:.4g})"


def render_html_card(
    title: str,
    *,
    subtitle: str | None = None,
    badges: Iterable[str] = (),
    fields: Sequence[tuple[str, Any]] = (),
    sections: Sequence[tuple[str, Sequence[str], Sequence[Sequence[tuple[Any, bool]]], int, str]] = (),
) -> str:
    """Render a scoped, theme-aware, HTML-escaped inspection card.

    Each item in *sections* is ``(heading, columns, rows, total_count, item_noun)``
    where each cell is ``(value, is_code)``.
    """
    badge_html = "".join(f"<span class='rmx-badge'>{esc(b)}</span>" for b in badges)
    sub_html = f"<span class='rmx-subtitle'>{esc(subtitle)}</span>" if subtitle is not None else ""
    parts = [
        _STYLE,
        "<div class='rmx-card'>",
        f"<div class='rmx-header'><span class='rmx-title'>{esc(title)}</span>{sub_html}{badge_html}</div>",
        "<div class='rmx-body'>",
    ]
    if fields:
        kv_items = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in fields)
        parts.append(f"<dl class='rmx-kv'>{kv_items}</dl>")
    for heading, cols, rows, total, noun in sections:
        parts.append(f"<details class='rmx-section' open><summary>{esc(heading)}</summary>")
        if not rows:
            parts.append("<div class='rmx-muted'>(empty)</div>")
        else:
            head_cells = "".join(f"<th scope='col'>{esc(c)}</th>" for c in cols)
            body_rows = []
            for row in rows:
                cells = []
                for val, is_code in row:
                    if is_code:
                        cells.append(f"<td><code class='rmx-code'>{esc(val)}</code></td>")
                    else:
                        cells.append(f"<td>{esc(val)}</td>")
                body_rows.append(f"<tr>{''.join(cells)}</tr>")
            if total > len(rows):
                body_rows.append(
                    f"<tr><td colspan='{len(cols)}' class='rmx-muted'>"
                    f"... {total - len(rows)} more {esc(noun)}</td></tr>"
                )
            parts.append(
                f"<div class='rmx-table-wrap' tabindex='0' role='region' aria-label='{esc(heading)}'>"
                f"<table class='rmx-table'><thead><tr>{head_cells}</tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table></div>"
            )
        parts.append("</details>")
    parts.append("</div></div>")
    return "".join(parts)
