"""Display Matplotlib charts in either workspace palette."""

from __future__ import annotations

from base64 import b64encode
from html import escape
from io import BytesIO

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.text import Text
import streamlit as st


def _png(figure) -> str:
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight", pad_inches=0.2)
    return b64encode(buffer.getvalue()).decode("ascii")


def _darken(figure) -> None:
    """Restyle the figure surfaces and neutral ink while keeping series distinct."""
    figure.set_facecolor("#20222D")
    palette = {
        to_rgba("#1f77b4")[:3]: "#C4B5FD",
        to_rgba("#ff7f0e")[:3]: "#87B9F9",
        to_rgba("#2ca02c")[:3]: "#77D3C0",
    }
    for axis in figure.axes:
        axis.set_facecolor("#20222D")
        for spine in axis.spines.values():
            spine.set_color("#515674")
        for line in (*axis.get_xgridlines(), *axis.get_ygridlines()):
            line.set_color("#3B4059")
        for label in (*axis.xaxis.get_ticklines(), *axis.yaxis.get_ticklines()):
            label.set_color("#C5C5DA")
        legend = axis.get_legend()
        if legend:
            legend.get_frame().set_facecolor("#282B3B")
            legend.get_frame().set_edgecolor("#515674")
        for line in axis.lines:
            accent = palette.get(to_rgba(line.get_color())[:3])
            if accent:
                line.set_color(accent)
        for patch in axis.patches:
            accent = palette.get(patch.get_facecolor()[:3])
            if accent:
                patch.set_facecolor(accent)
        for collection in axis.collections:
            colors = collection.get_facecolors()
            if len(colors) == 1:
                accent = palette.get(tuple(colors[0, :3]))
                if accent:
                    collection.set_facecolor(accent)

    for text in figure.findobj(Text):
        red, green, blue, alpha = to_rgba(text.get_color())
        if max(red, green, blue) < 0.55:
            text.set_color((0.95, 0.94, 0.98, alpha))


def show_figure(figure, label: str) -> None:
    """Render paired PNGs so a theme change updates the chart immediately."""
    try:
        light = _png(figure)
        _darken(figure)
        dark = _png(figure)
    finally:
        plt.close(figure)

    alt = escape(label, quote=True)
    st.html(
        f'<div class="wb-figure">'
        f'<img class="wb-chart-light" src="data:image/png;base64,{light}" alt="{alt}">'
        f'<img class="wb-chart-dark" src="data:image/png;base64,{dark}" alt="{alt}">'
        '</div>'
    )
