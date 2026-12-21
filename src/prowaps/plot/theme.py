"""The house style, and the axis-label deduplication that goes with it.

White background, a black box on all four sides, no lines across the plotting
area, ticks on the bottom and left only (not mirrored onto the top/right --
``mirror=True`` closes the box without duplicating the tick marks onto the
far side, which ``mirror="ticks"`` would).

The dedup rule: a subplot that has a neighbour below it carrying the same
x-axis title is not the outermost one in its column, so it drops its own
title; if that neighbour also shares its tick values, it drops its tick
labels too. Left neighbours do the same for the y-axis. That keeps a grid of
identically-scaled panels from repeating "Time (ns)" six times.
"""

from __future__ import annotations

from typing import Any

from . import grid as G
from .model import PlotSpec, SubplotId

#: Applied to every axis of every subplot. ``ticks`` is deliberately absent --
#: whether tick marks show depends on whether this axis is the outermost of a
#: shared-scale group (see ``axis_visibility``), so it is decided per-axis in
#: ``figure._style_axes`` rather than fixed here.
AXIS_STYLE: dict[str, Any] = {
    "showgrid": False,
    "zeroline": False,
    "showline": True,
    "linecolor": "black",
    "linewidth": 1.75,
    "mirror": True,  # closes the box on all four sides without mirroring ticks
    "tickcolor": "black",
    "ticklen": 5,
    "tickwidth": 1.75,
    "title_standoff": 8,
}

#: Tick and title text for axes specifically -- a couple of points larger
#: than the figure's base font (13), and kept separate from it: bumping
#: FIGURE_STYLE's font would also enlarge the overall figure title, which
#: "thicker axis font" was never asking for.
AXIS_FONT: dict[str, Any] = {
    "tickfont": {"size": 14},
    "title_font": {"size": 15},
}

FIGURE_STYLE: dict[str, Any] = {
    "plot_bgcolor": "white",
    "paper_bgcolor": "white",
    "font": {"family": "Helvetica, Arial, sans-serif", "size": 13, "color": "black"},
    "margin": {"l": 70, "r": 20, "t": 40, "b": 60},
}

LEGEND_STYLE: dict[str, Any] = {
    "bgcolor": "rgba(255,255,255,0.75)",
    "bordercolor": "black",
    "borderwidth": 1,
    "font": {"size": 11},
    "itemsizing": "constant",
}


def axis_visibility(spec: PlotSpec, ranges: dict[SubplotId, tuple[tuple, tuple]]) -> dict[SubplotId, dict[str, bool]]:
    """Which subplots should show each axis title and tick labels.

    :param ranges: ``{subplot_id: ((x0, x1), (y0, y1))}`` -- the data extents,
        used to decide whether two neighbours really do share ticks.
    """
    out: dict[SubplotId, dict[str, bool]] = {}
    for sid in spec.subplot_ids():
        sub = spec.subplots[sid]
        below = G.neighbour(spec.layout, sid, "down")
        left = G.neighbour(spec.layout, sid, "left")

        if not spec.legacy_axes:
            if below is not None and any(
                getattr(spec.entries[eid], "pairing", None) for eid in spec.subplots[below].legend.entries
            ):
                below = None
            if left is not None and any(
                getattr(spec.entries[eid], "pairing", None) for eid in spec.subplots[left].legend.entries
            ):
                left = None
        same_x_title = below is not None and spec.subplots[below].x_title == sub.x_title
        same_y_title = left is not None and spec.subplots[left].y_title == sub.y_title
        same_x_ticks = same_x_title and _same(ranges, sid, below, 0)
        same_y_ticks = same_y_title and _same(ranges, sid, left, 1)

        out[sid] = {
            "x_title": not same_x_title,
            "y_title": not same_y_title,
            "x_ticklabels": not same_x_ticks,
            "y_ticklabels": not same_y_ticks,
        }
    return out


def _same(ranges: dict, a: SubplotId, b: SubplotId | None, axis: int) -> bool:
    if b is None or a not in ranges or b not in ranges:
        return False
    ra, rb = ranges[a][axis], ranges[b][axis]
    if ra is None or rb is None:
        return False
    return all(abs(p - q) <= 1e-9 * max(1.0, abs(p)) for p, q in zip(ra, rb))
