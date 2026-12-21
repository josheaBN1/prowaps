"""Turning a :class:`~prowaps.plot.model.PlotSpec` into a plotly figure.

Two stages, deliberately separate. :func:`resolve` reduces the spec to a flat,
ordered list of :class:`ResolvedTrace` -- every colour a literal hex string,
every fill and legend flag decided, the order fixed. :func:`build_figure` then
does nothing but hand that list to plotly.

The split is what makes ``.plotdata`` able to promise an exact reproduction.
It stores the resolved traces, so a later change to the shading maths, the
palette's contents, or the grouping rules cannot retroactively alter a saved
figure -- reloading replays what was drawn, it does not recompute it.

Trace order is load-bearing, not cosmetic: plotly's ``fill="tonexty"`` fills
to the *previous trace on that subplot*, so a band's lower bound has to be
emitted immediately before its upper bound.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from ..core import PlotError
from . import grid as G
from . import theme
from .derive import derive
from .model import (
    GroupEntry,
    MinMaxMeanFill,
    PlotSpec,
    Series,
    SeriesEntry,
    ShowAllGraded,
    ShowAllPlusMean,
    SubplotId,
    Variable,
)
from .palette import COLOUR_SCALES, rgba, shade
from .pairing import Mode, labels_for, mapped_values

log = logging.getLogger(__name__)

TraceRole = Literal["series", "member", "mean", "min", "max"]

#: Past this, an interactive HTML figure gets sluggish to pan and the file
#: gets large. A warning, not a refusal -- stride is the user's call.
POINT_BUDGET = 200_000


@dataclass(eq=False)
class ResolvedTrace:
    """One plotly trace, fully decided."""

    index: int
    subplot: SubplotId
    entry: str
    role: TraceRole
    data_key: str
    x: np.ndarray
    y: np.ndarray
    name: str
    colour: str
    width: float = 1.6
    dash: str = "solid"
    opacity: float = 1.0
    mode: str = "lines"
    fill: str | None = None
    fillcolor: str | None = None
    showlegend: bool = True
    legendgroup: str = ""
    legendrank: int = 1000
    paired_mode: Mode | None = None
    third: np.ndarray | None = None
    axis_labels: tuple[str, ...] = ()
    angle_unit: str = ""


    def to_json(self) -> dict[str, Any]:
        """Everything but the arrays, which live beside it in the archive."""
        return {
            "index": self.index, "subplot": self.subplot, "entry": self.entry,
            "role": self.role, "data": self.data_key, "name": self.name,
            "colour": self.colour, "width": self.width, "dash": self.dash,
            "opacity": self.opacity, "mode": self.mode, "fill": self.fill,
            "fillcolor": self.fillcolor, "showlegend": self.showlegend,
            "legendgroup": self.legendgroup, "legendrank": self.legendrank,
            **({
                "paired_mode": self.paired_mode, "axis_labels": list(self.axis_labels),
                "angle_unit": self.angle_unit,
            } if self.paired_mode else {}),
        }


# ----------------------------------------------------------------------
# Spec -> traces
# ----------------------------------------------------------------------
def resolve(spec: PlotSpec) -> list[ResolvedTrace]:
    """Flatten a spec into the exact traces that will be drawn, in order."""
    spec.validate()
    traces: list[ResolvedTrace] = []

    for sid in spec.subplot_ids():
        legend = spec.subplots[sid].legend
        for position, entry_id in enumerate(legend.entries):
            base = spec.colour_of(sid, position)
            rank = 1000 + position
            entry = spec.entries[entry_id]
            members = spec.series_of(entry_id)

            if isinstance(entry, SeriesEntry):
                traces.append(_trace(
                    len(traces), sid, entry_id, "series", members[0].id,
                    members[0].x, members[0].y, entry.label, base,
                    width=entry.style.width, dash=entry.style.dash,
                    opacity=entry.style.opacity, mode=entry.style.mode,
                    showlegend=True, legendrank=rank,
                ))
                continue

            if entry.pairing:
                traces.extend(_paired_traces(spec, sid, entry, rank, len(traces)))
            else:
                traces.extend(_group_traces(spec, sid, entry, members, base, rank, len(traces)))

    total = sum(len(t.x) for t in traces)
    if total > POINT_BUDGET:
        log.warning(
            "this figure plots %s points across %d traces; it will be large and slow to pan. "
            "A coarser stride would help.", f"{total:,}", len(traces),
        )
    return traces


def _paired_traces(spec, sid, entry: GroupEntry, rank: int, start: int) -> list[ResolvedTrace]:
    config = entry.pairing
    out = []
    colours = spec.group_member_colours(sid, entry.id)
    for i, pair in enumerate(config.pairs):
        first, second = (spec.series[member] for member in pair.members)
        label = f"{first.label} / {second.label}"
        pair_colour = (entry.member_colours.get(first.id) or entry.member_colours.get(second.id)
                       or colours[2 * i])
        for mean in (False, True) if isinstance(entry.representation, ShowAllPlusMean) else (False,):
            values, axes = mapped_values(config, first, second, mean=mean)
            if mean and any(not np.isfinite(value).all() for value in values):
                log.warning("Polar mean for %s is undefined because the angular directions cancel.", label)
                continue
            x, y, third = values
            out.append(_trace(
                start + len(out), sid, entry.id, "mean" if mean else "member",
                f"{entry.id}/pair-{i}{'-mean' if mean else ''}", x, y,
                f"{label} mean" if mean else label,
                entry.representation.mean_colour if mean else pair_colour,
                width=entry.style.width, dash=entry.style.dash, opacity=entry.style.opacity,
                mode="markers" if mean else entry.style.mode,
                legendgroup=entry.id, legendrank=rank, paired_mode=config.mode, third=third,
                axis_labels=labels_for(config, first, second), angle_unit=axes[1].unit,
            ))
    return out


def _group_traces(spec, sid, entry: GroupEntry, members: Sequence[Series], base: str, rank: int, start: int) -> list[ResolvedTrace]:
    rep = entry.representation
    out: list[ResolvedTrace] = []
    n = start

    def add(**kw) -> None:
        nonlocal n
        out.append(_trace(n, sid, entry.id, legendgroup=entry.id, legendrank=rank, **kw))
        n += 1

    if isinstance(rep, ShowAllGraded):
        # A continuous palette (heat) spreads its own gradient across the
        # members here; a discrete one gives each member its own genuinely
        # distinct pick instead -- group_member_colours handles both.
        member_colours = spec.group_member_colours(sid, entry.id)
        for member, colour in zip(members, member_colours):
            add(role="member", data_key=member.id, x=member.x, y=member.y,
                name=member.label, colour=colour,
                width=entry.style.width, dash=entry.style.dash,
                opacity=entry.style.opacity, mode=entry.style.mode,
                # Every member is its own legend row here -- unlike the
                # other two representations, show_all_graded draws each
                # member as a genuinely distinct trace, so each keeps its
                # own identity in the legend rather than riding along
                # under the group's one summary row.
                showlegend=True)
        return out

    stats = derive(entry.id, members, kinds=("mean", "min", "max"))

    if isinstance(rep, ShowAllPlusMean):
        member_colours = spec.group_member_colours(sid, entry.id)
        for member, colour in zip(members, member_colours):
            add(role="member", data_key=member.id, x=member.x, y=member.y,
                name=member.label, colour=colour, width=entry.style.width,
                dash=entry.style.dash, opacity=entry.style.opacity,
                # Shown individually, so named individually in the legend
                # too -- the same "if it's on screen, its name is right
                # there" rule show_all_graded already follows.
                mode=entry.style.mode, showlegend=True)
        mean = stats["mean"]
        add(role="mean", data_key=mean.id, x=mean.x, y=mean.y,
            name=f"{entry.label} mean", colour=rep.mean_colour, width=rep.mean_width,
            dash=entry.style.dash, opacity=entry.style.opacity,
            mode=entry.style.mode, showlegend=True)
        return out

    if isinstance(rep, MinMaxMeanFill):
        band = shade(base, rep.band_shade)
        lo, hi, mean = stats["min"], stats["max"], stats["mean"]
        # Lower bound first: `tonexty` on the upper bound fills back to
        # whichever trace preceded it on this subplot.
        add(role="min", data_key=lo.id, x=lo.x, y=lo.y, name=f"{entry.label} min",
            colour=band, width=entry.style.width if rep.show_bounds else 0.0,
            dash=entry.style.dash, opacity=entry.style.opacity,
            mode=entry.style.mode, showlegend=False)
        add(role="max", data_key=hi.id, x=hi.x, y=hi.y, name=f"{entry.label} max",
            colour=band, width=entry.style.width if rep.show_bounds else 0.0,
            dash=entry.style.dash, opacity=entry.style.opacity,
            mode=entry.style.mode, showlegend=False,
            fill="tonexty" if rep.fill else None,
            fillcolor=rgba(band, rep.fill_opacity) if rep.fill else None)
        add(role="mean", data_key=mean.id, x=mean.x, y=mean.y, name=f"{entry.label} mean",
            colour=base, width=rep.mean_width, dash=entry.style.dash,
            opacity=entry.style.opacity, mode=entry.style.mode, showlegend=True)
        return out

    raise PlotError(f"unknown group representation {rep!r}")


def _trace(index, subplot, entry, role, data_key, x, y, name, colour, **kw) -> ResolvedTrace:
    return ResolvedTrace(
        index=index, subplot=subplot, entry=entry, role=role, data_key=data_key,
        x=np.asarray(x, dtype=float), y=np.asarray(y, dtype=float),
        name=name, colour=colour, **kw,
    )


# ----------------------------------------------------------------------
# Traces -> plotly
# ----------------------------------------------------------------------
def build_figure(
    spec: PlotSpec,
    traces: Sequence[ResolvedTrace] | None = None,
    *,
    gridspec: G.GridSpec | None = None,
):
    """Assemble the plotly figure. Returns a ``plotly.graph_objects.Figure``.

    :param traces: Pre-resolved traces. A ``.plotdata`` passes its stored
        ones so reloading replays the figure rather than recomputing it.
    :param gridspec: A pre-derived grid, for the same reason -- a saved plot
        keeps its arrangement even if the tree-to-grid algorithm later
        changes.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise PlotError(
            "plotting needs plotly. Install the extra: pip install 'prowaps[plot]'"
        ) from exc

    traces = list(traces) if traces is not None else resolve(spec)
    gridspec = gridspec if gridspec is not None else G.to_grid(spec.layout)
    order = _reading_order(gridspec)

    specs = gridspec.specs()
    for sid, cell in gridspec.cells.items():
        sub = spec.subplots[sid]
        setting = specs[cell.row - 1][cell.col - 1]
        if sub.right_entries:
            setting["secondary_y"] = True
        if sub.geometry != "xy":
            setting["type"] = sub.geometry

    fig = make_subplots(
        rows=gridspec.rows,
        cols=gridspec.cols,
        specs=specs,
        row_heights=list(gridspec.row_heights),
        column_widths=list(gridspec.column_widths),
        horizontal_spacing=0.10 if gridspec.cols > 1 else 0.0,
        vertical_spacing=0.10 if gridspec.rows > 1 else 0.0,
    )

    legend_names = {sid: ("legend" if i == 0 else f"legend{i + 1}") for i, sid in enumerate(order)}

    right_names = {
        sid: f"legend{i + 1}"
        for i, sid in enumerate((sid for sid in order if spec.subplots[sid].right_entries), len(order))
    }
    colour_axes = {
        sid: ("coloraxis" if i == 0 else f"coloraxis{i + 1}")
        for i, sid in enumerate(sid for sid in order if any(
            t.subplot == sid and t.paired_mode in ("cartesian_colour", "polar_colour") for t in traces
        ))
    }
    for trace in traces:
        sid = trace.subplot
        cell = gridspec.cells[sid]
        sub = spec.subplots[sid]
        right = sub.side(trace.entry)
        if trace.paired_mode:
            colour_axis = colour_axes.get(sid)
            fig.add_trace(
                _paired_plotly_trace(go, trace, legend_names[sid], colour_axis),
                row=cell.row, col=cell.col,
            )
            continue
        x_unit = "" if sub.x_title == "Frame" else " ns"
        if sub.x_title != "Time (ns)" and sub.x_title != "Frame":
            unit = Variable.from_label(sub.x_title).unit
            x_unit = f" {unit}" if unit else ""
        fig.add_trace(
            go.Scatter(
                x=trace.x, y=trace.y, name=trace.name, mode=trace.mode,
                line={"color": trace.colour, "width": trace.width, "dash": trace.dash},
                opacity=trace.opacity,
                fill=trace.fill, fillcolor=trace.fillcolor,
                showlegend=trace.showlegend,
                legendgroup=trace.legendgroup or trace.entry,
                legendrank=trace.legendrank,
                legend=right_names[sid] if right else legend_names[sid],
                hovertemplate=f"{trace.name}<br>%{{x:.4g}}{x_unit}<br>%{{y:.4g}}<extra></extra>",
            ),
            row=cell.row, col=cell.col, secondary_y=right or None,
        )

    _style_axes(fig, spec, gridspec, traces)
    _link_axes(fig, spec, gridspec)
    _place_legends(fig, spec, gridspec, legend_names, right_names)
    _style_paired(fig, spec, gridspec, traces, colour_axes)
    style = theme.FIGURE_STYLE
    if colour_axes:
        style = {**theme.FIGURE_STYLE, "margin": {**theme.FIGURE_STYLE["margin"], "r": 100}}
    fig.update_layout(title=spec.title or None, width=spec.width, height=spec.height, **style)
    return fig


def _paired_plotly_trace(go, trace: ResolvedTrace, legend: str, colour_axis: str | None):
    third = trace.third
    common = dict(
        name=trace.name, legend=legend, legendgroup=trace.legendgroup,
        legendrank=trace.legendrank, mode=trace.mode, opacity=trace.opacity,
        line={"color": trace.colour, "width": trace.width, "dash": trace.dash},
        marker={"color": trace.colour, "size": 9 if trace.role == "mean" else 5},
        customdata=np.column_stack((trace.x, trace.y, third)),
        hovertemplate="<br>".join(
            f"{label}: %{{customdata[{i}]:.4g}}" for i, label in enumerate(trace.axis_labels)
        ) + "<extra>%{fullData.name}</extra>",
    )
    if colour_axis:
        common["marker"].update(color=third, coloraxis=colour_axis)
    if trace.paired_mode == "polar_colour":
        return go.Scatterpolar(r=trace.x, theta=trace.y, thetaunit=trace.angle_unit, **common)
    if trace.paired_mode == "polar_3d":
        theta, zeta = trace.y, third
        if trace.angle_unit == "degrees":
            theta, zeta = np.deg2rad(theta), np.deg2rad(zeta)
        radius = trace.x * np.sin(zeta)
        return go.Scatter3d(
            x=radius * np.cos(theta), y=radius * np.sin(theta),
            z=trace.x * np.cos(zeta), **common,
        )
    if trace.paired_mode == "cartesian_3d":
        return go.Scatter3d(x=trace.x, y=trace.y, z=third, **common)
    return go.Scatter(x=trace.x, y=trace.y, **common)


def _style_paired(fig, spec, grid, traces, colour_axes) -> None:
    for sid, cell in grid.cells.items():
        paired = [t for t in traces if t.subplot == sid and t.paired_mode]
        if not paired:
            continue
        trace = paired[0]
        first, second, third = trace.axis_labels
        axes = fig.get_subplot(cell.row, cell.col)
        if trace.paired_mode == "cartesian_colour":
            axes.xaxis.update(title_text=first, showticklabels=True, ticks="outside")
            axes.yaxis.update(title_text=second, showticklabels=True, ticks="outside")
        elif trace.paired_mode == "polar_colour":
            axes.radialaxis.angle = 0
            axes.angularaxis.thetaunit = trace.angle_unit
            fig.add_annotation(
                x=sum(axes.domain.x) / 2, y=axes.domain.y[0], xref="paper", yref="paper",
                text=f"r · {first} | θ · {second}", showarrow=False, yanchor="top",
            )
        elif trace.paired_mode == "polar_3d":
            radius = max(float(np.max(item.x)) for item in paired) or 1.0
            unit = Variable.from_label(first).unit
            axes.update(aspectmode="cube", **{
                f"{dimension}axis": {
                    "title": f"{dimension} ({unit})" if unit else dimension,
                    "range": [-radius, radius],
                }
                for dimension in "xyz"
            })
            fig.add_annotation(
                x=sum(axes.domain.x) / 2, y=axes.domain.y[0], xref="paper", yref="paper",
                text=f"r · {first} | θ · {second} | ζ · {third}", showarrow=False, yanchor="top",
            )
        else:
            axes.update(xaxis_title=first, yaxis_title=second, zaxis_title=third)
        if sid in colour_axes:
            scale = COLOUR_SCALES[spec.subplots[sid].colour_scale]
            domain = axes.domain.y if hasattr(axes, "domain") else axes.yaxis.domain
            x_domain = axes.domain.x if hasattr(axes, "domain") else axes.xaxis.domain
            values = np.concatenate([item.third for item in paired])
            fig.update_layout(**{
                colour_axes[sid]: {
                    "colorscale": [
                        [i / (len(scale.colours) - 1), value] for i, value in enumerate(scale.colours)
                    ],
                    "cmin": float(np.min(values)), "cmax": float(np.max(values)),
                    "colorbar": {
                        "title": {"text": third}, "len": (domain[1] - domain[0]) * 0.8,
                        "y": sum(domain) / 2, "x": x_domain[1], "thickness": 10,
                    },
                },
            })


def plotly_code(figure) -> str:
    """Return self-contained Plotly Python that rebuilds a figure."""
    return (
        "import json\nimport plotly.graph_objects as go\n\n"
        f"properties = json.loads({figure.to_json()!r})\n"
        "fig = go.Figure(properties)\n"
        'if properties.get("layout", {}).get("title") == {}:\n'
        "    fig.update_layout(title=None)\n"
        "fig\n"
    )


def _reading_order(gridspec: G.GridSpec) -> list[SubplotId]:
    return sorted(gridspec.cells, key=lambda s: (gridspec.cells[s].row, gridspec.cells[s].col))


def data_ranges(traces: Sequence[ResolvedTrace]) -> dict[SubplotId, tuple[tuple | None, tuple | None]]:
    """Data extents per subplot, for the axis-dedup decision."""
    acc: dict[SubplotId, list[list[float]]] = {}
    for t in traces:
        if not len(t.x):
            continue
        box = acc.setdefault(t.subplot, [[np.inf, -np.inf], [np.inf, -np.inf]])
        box[0][0] = min(box[0][0], float(np.nanmin(t.x)))
        box[0][1] = max(box[0][1], float(np.nanmax(t.x)))
        box[1][0] = min(box[1][0], float(np.nanmin(t.y)))
        box[1][1] = max(box[1][1], float(np.nanmax(t.y)))
    return {k: ((v[0][0], v[0][1]), (v[1][0], v[1][1])) for k, v in acc.items()}


def _style_axes(fig, spec: PlotSpec, gridspec: G.GridSpec, traces: Sequence[ResolvedTrace]) -> None:
    visibility = theme.axis_visibility(spec, data_ranges(traces))
    for sid, cell in gridspec.cells.items():
        sub = spec.subplots[sid]
        if sub.geometry != "xy":
            continue
        show = visibility[sid]
        # Ticks follow the same "outermost of a shared-scale group" rule as
        # the title and tick labels -- an inner axis that has neither shows
        # no marks either, or it would still look like its own axis.
        fig.update_xaxes(
            title_text=sub.x_title if show["x_title"] else None,
            showticklabels=show["x_ticklabels"],
            ticks="outside" if show["x_ticklabels"] else "",
            range=list(sub.x_range) if sub.x_range else None,
            row=cell.row, col=cell.col, **theme.AXIS_STYLE, **theme.AXIS_FONT,
        )
        fig.update_yaxes(
            title_text=sub.y_title if show["y_title"] else None,
            showticklabels=show["y_ticklabels"],
            ticks="outside" if show["y_ticklabels"] else "",
            range=list(sub.y_range) if sub.y_range else None,
            row=cell.row, col=cell.col, secondary_y=False if sub.right_entries else None,
            **theme.AXIS_STYLE, **theme.AXIS_FONT,
        )
        if sub.right_entries:
            fig.update_yaxes(
                title_text=sub.right_title, ticks="outside",
                row=cell.row, col=cell.col, secondary_y=True,
                **{**theme.AXIS_STYLE, "mirror": False}, **theme.AXIS_FONT,
            )


def _axis_overlap_groups(rects: dict[SubplotId, G.Rect], dim: str) -> list[list[SubplotId]]:
    """Connected components of subplots whose extent overlaps along
    ``dim`` (``"x"`` or ``"y"``) -- exactly the set of subplots a zoom on
    one of them should also apply to.

    Two subplots stacked on top of each other share the same x-extent (an
    overlap in x, none in y) -- zooming into an x *range* on one means the
    same thing on the other, so their x-axes link. Two side-by-side share
    the same y-extent instead, so their y-axes link. Computed from the
    layout tree's own ``Fraction`` rects rather than the row/col grid, since
    a guillotine split can carry row/col-spans that make "same column" or
    "same row" ambiguous; exact overlap of the actual drawn extent is not.
    """
    sids = list(rects)
    parent = {s: s for s in sids}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i, a in enumerate(sids):
        ra = rects[a]
        for b in sids[i + 1:]:
            rb = rects[b]
            overlap = (ra.x0 < rb.x1 and rb.x0 < ra.x1) if dim == "x" else (ra.y0 < rb.y1 and rb.y0 < ra.y1)
            if overlap:
                union(a, b)

    groups: dict[str, list[SubplotId]] = {}
    for s in sids:
        groups.setdefault(find(s), []).append(s)
    return [g for g in groups.values() if len(g) > 1]


def _link_axes(fig, spec: PlotSpec, gridspec: G.GridSpec) -> None:
    """Zooming an x range on one of a stack of subplots applies to the
    whole stack; zooming a y range on one of a side-by-side row applies to
    the whole row. Plotly's own ``matches`` does the work once every
    subplot in a linked group points at one anchor -- the first, in
    reading order.
    """
    rects = G.rects(spec.layout)
    for dim, update_axes, axis_attr in (("x", fig.update_xaxes, "xaxis"), ("y", fig.update_yaxes, "yaxis")):
        by_unit = {}
        for sid, rect in rects.items():
            sub = spec.subplots[sid]
            if sub.geometry != "xy" or any(
                getattr(spec.entries[eid], "pairing", None) for eid in sub.legend.entries
            ):
                continue
            title = sub.x_title if dim == "x" else sub.y_title
            unit = Variable.from_label(title).axis_key if not spec.legacy_axes else None
            by_unit.setdefault(unit, {})[sid] = rect
        for compatible in by_unit.values():
            for group in _axis_overlap_groups(compatible, dim):
                ordered = sorted(group, key=lambda sid: (gridspec.cells[sid].row, gridspec.cells[sid].col))
                anchor = gridspec.cells[ordered[0]]
                axis = getattr(fig.get_subplot(anchor.row, anchor.col), axis_attr)
                name = axis.plotly_name.replace("axis", "")
                for sid in ordered[1:]:
                    cell = gridspec.cells[sid]
                    side = {"secondary_y": False} if dim == "y" and spec.subplots[sid].right_entries else {}
                    update_axes(matches=name, row=cell.row, col=cell.col, **side)


def _place_legends(fig, spec: PlotSpec, gridspec: G.GridSpec, legend_names: dict[SubplotId, str], right_names: dict[SubplotId, str]) -> None:
    """One legend per subplot, sitting inside that subplot's own box.

    Read the domains back off the figure rather than recomputing them: plotly
    has already folded in the inter-subplot spacing, so this lands exactly on
    the axes rather than approximately.
    """
    for sid, name in legend_names.items():
        sub = spec.subplots[sid]
        cell = gridspec.cells[sid]
        try:
            axes = fig.get_subplot(cell.row, cell.col)
            if hasattr(axes, "domain"):
                x0, x1 = axes.domain.x
                y0, y1 = axes.domain.y
            else:
                x0, x1 = axes.xaxis.domain
                y0, y1 = axes.yaxis.domain
        except Exception:  # pragma: no cover - defensive; layout shape varies
            x0, x1, y0, y1 = 0.0, 1.0, 0.0, 1.0

        pad = 0.012
        fig.update_layout(**{name: {
            "visible": sub.legend.show,
            "xref": "paper", "yref": "paper",
            "x": x1 - pad, "xanchor": "right",
            "y": y1 - pad, "yanchor": "top",
            **theme.LEGEND_STYLE,
        }})

        if sid in right_names:
            left = Variable.from_label(sub.y_title).unit
            right = Variable.from_label(sub.right_title).unit
            fig.update_layout(**{
                name: {"x": x0 + pad, "xanchor": "left", "title": {"text": f"Y-Left ({left})"}},
                right_names[sid]: {
                    "visible": sub.legend.show, "xref": "paper", "yref": "paper",
                    "x": x0 + pad, "xanchor": "left", "y": (y0 + y1) / 2, "yanchor": "top",
                    "title": {"text": f"Y-Right ({right})"}, **theme.LEGEND_STYLE,
                },
            })
