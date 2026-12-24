"""Plotly defaults that match the figures in the README."""

from __future__ import annotations

import base64

import plotly.graph_objects as go

from ssvep_bench.labels import DENOISER, GRID, INK, MUTED, STYLE


def style(fig: go.Figure, height: int = 380, **layout) -> go.Figure:
    """White surface, hairline grid, legend above the plot."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=14),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None),
        hoverlabel=dict(font_size=13),
        **layout,
    )
    fig.update_xaxes(showgrid=False, linecolor=MUTED, ticks="outside", tickcolor=MUTED, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.22)", zeroline=False)
    return fig


BLUES = [[0.0, "#F2F7FE"], [0.5, "#84B9F3"], [1.0, "#0E3D7E"]]


def ink_on_blue(fraction: float) -> str:
    """Black or white for a number printed on `BLUES`, whichever is easier to read there."""

    def luminance(rgb) -> float:
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    def rgb(colour: str) -> list[float]:
        return [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]

    fraction = min(max(fraction, 0.0), 1.0)
    (_, low), (_, high) = (BLUES[0], BLUES[1]) if fraction < 0.5 else (BLUES[1], BLUES[2])
    share = 2 * (fraction % 0.5) if fraction < 1 else 1.0
    here = luminance([a + share * (b - a) for a, b in zip(rgb(low), rgb(high), strict=True)])
    ink = luminance(rgb(INK))
    return "#FFFFFF" if 1.05 / (here + 0.05) > (here + 0.05) / (ink + 0.05) else INK


def denoiser_line(name: str) -> dict:
    """Line and marker arguments for one denoiser."""
    s = STYLE[name]
    return dict(
        line=dict(color=s["color"], width=2, dash=s["pdash"]),
        marker=dict(color=s["color"], size=9, symbol=s["pmarker"], line=dict(color=s["color"], width=2)),
    )


_SVG_MARK = {
    "D": '<rect x="13" y="4" width="8" height="8" transform="rotate(45 17 8)" {f}/>',
    "^": '<path d="M17 2.5 L22 12.5 L12 12.5 Z" {f}/>',
    "s": '<rect x="13" y="4" width="8" height="8" {f}/>',
    "o": '<circle cx="17" cy="8" r="4.3" {f}/>',
}


def denoiser_legend(names: list[str]) -> str:
    """One line of HTML that explains the lines, so that side-by-side charts keep the same plot area.

    The symbols travel as image data, because Streamlit strips bare SVG tags.
    """
    items = []
    for name in names:
        s = STYLE[name]
        dash = {"dash": ' stroke-dasharray="6 4"', "dot": ' stroke-dasharray="3 3"'}.get(s["pdash"], "")
        fill = f'fill="{s["color"] if s["filled"] else "white"}" stroke="{s["color"]}" stroke-width="2"'
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="34" height="16">'
            f'<line x1="0" y1="8" x2="34" y2="8" stroke="{s["color"]}" stroke-width="2"{dash}/>'
            f"{_SVG_MARK[s['marker']].format(f=fill)}</svg>"
        )
        data = base64.b64encode(svg.encode()).decode()
        items.append(
            f'<span style="white-space:nowrap;margin-right:1.4em"><img src="data:image/svg+xml;base64,{data}" alt="" '
            f'style="vertical-align:-3px"> {DENOISER[name]}</span>'
        )
    return f'<div style="font-size:0.9rem;line-height:1.9">{"".join(items)}</div>'


__all__ = ["BLUES", "GRID", "INK", "MUTED", "denoiser_legend", "denoiser_line", "ink_on_blue", "style"]
