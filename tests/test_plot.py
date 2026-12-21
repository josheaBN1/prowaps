"""Unit tests for the agnostic plotting layer. No I/O, no AmberTools."""

from __future__ import annotations

import importlib as _importlib
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from prowaps.core import PlotError
from prowaps.plot import catalogue, derive, figure, grid as G, palette, plotdata, stride
from prowaps.plot.model import (
    ColourSlot, GroupEntry, Legend, MinMaxMeanFill, NcRef, PlotSpec, Series, SeriesEntry,
    ShowAllGraded, ShowAllPlusMean, SourceRef, StrideSpec,
)
from prowaps.plot.tui.state import Screen

# `prowaps.plot.tui`'s own __init__ does `from .render import render`, which
# rebinds the *package's* `render` attribute to that function -- shadowing
# the submodule even for a dotted `import prowaps.plot.tui.render as x`.
# `sys.modules` still holds the real submodule; fetch it from there.
render_module = _importlib.import_module("prowaps.plot.tui.render")


def _shape(tree) -> tuple[int, int, dict]:
    g = G.to_grid(tree)
    return g.rows, g.cols, {k: (v.row, v.col, v.rowspan, v.colspan) for k, v in g.cells.items()}


def test_grid_reachable_shapes() -> None:
    one = G.Leaf("sp1")
    assert _shape(one) == (1, 1, {"sp1": (1, 1, 1, 1)})

    side = G.grow(one, "sp1", "right", "sp2")
    assert _shape(side) == (1, 2, {"sp1": (1, 1, 1, 1), "sp2": (1, 2, 1, 1)})

    stack = G.grow(one, "sp1", "down", "sp2")
    assert _shape(stack) == (2, 1, {"sp1": (1, 1, 1, 1), "sp2": (2, 1, 1, 1)})

    # Growing right from the top of a stack must NOT span both rows: the new
    # subplot takes the grower's cross extent, out of the grower's band only.
    ell = G.grow(stack, "sp1", "right", "sp3")
    assert _shape(ell) == (2, 2, {
        "sp1": (1, 1, 1, 1), "sp3": (1, 2, 1, 1), "sp2": (2, 1, 1, 2),
    }), _shape(ell)

    # ...and the bottom row is still one wide subplot, not two.
    assert G.to_grid(ell).cells["sp2"].colspan == 2

    # A --down--> B, --right from B--> C, --right from A--> D  ==  2x2
    quad = G.grow(G.grow(G.grow(one, "sp1", "down", "sp2"), "sp2", "right", "sp3"),
                  "sp1", "right", "sp4")
    assert _shape(quad) == (2, 2, {
        "sp1": (1, 1, 1, 1), "sp4": (1, 2, 1, 1),
        "sp2": (2, 1, 1, 1), "sp3": (2, 2, 1, 1),
    }), _shape(quad)

    # Three side by side is one flat split, not nested pairs.
    three = G.grow(G.grow(one, "sp1", "right", "sp2"), "sp2", "right", "sp3")
    assert isinstance(three, G.Split) and len(three.children) == 3
    assert three.weights == (Fraction(1, 3),) * 3
    assert _shape(three)[:2] == (1, 3)
    print("OK: grow reaches 1x2, 2x1, L, 2x2 and 1x3 with the stated cross-extent rule.")


def test_grid_neighbour_matches_the_figure_edge() -> None:
    """In a guillotine tree "no neighbour" and "on the figure edge" agree."""
    ell = G.grow(G.grow(G.Leaf("sp1"), "sp1", "down", "sp2"), "sp1", "right", "sp3")
    boxes = G.rects(ell)
    for name, box in boxes.items():
        for direction, on_edge in (
            ("left", box.x0 == 0), ("right", box.x1 == 1),
            ("up", box.y0 == 0), ("down", box.y1 == 1),
        ):
            has_none = G.neighbour(ell, name, direction) is None
            assert has_none == on_edge, (name, direction, has_none, on_edge)
            assert G.can_grow(ell, name, direction) == on_edge

    assert G.neighbour(ell, "sp1", "right") == "sp3"
    assert G.neighbour(ell, "sp3", "left") == "sp1"
    assert G.neighbour(ell, "sp1", "down") == "sp2"
    print("OK: neighbour(d) is None exactly when that edge is the figure's edge.")


def test_grid_reverse_arrow_restores_the_tree() -> None:
    """Growing then vacating is a round trip, weights included."""
    starts = [
        G.Leaf("sp1"),
        G.grow(G.Leaf("sp1"), "sp1", "right", "sp2"),
        G.grow(G.grow(G.Leaf("sp1"), "sp1", "down", "sp2"), "sp2", "right", "sp3"),
    ]
    for tree in starts:
        for subplot in G.leaves(tree):
            for direction in ("up", "down", "left", "right"):
                if not G.can_grow(tree, subplot, direction):
                    continue
                grown = G.grow(tree, subplot, direction, "tmp")
                # The newcomer sits exactly where the arrow pointed...
                assert G.neighbour(grown, subplot, direction) == "tmp"
                # ...and the opposite arrow leads straight back.
                assert G.neighbour(grown, "tmp", G.OPPOSITE[direction]) == subplot
                # Vacating it restores the tree structurally, not just visually.
                assert G.remove(grown, "tmp") == tree, (subplot, direction)
    print("OK: grow -> remove is an exact round trip for every legal arrow.")


def test_grid_limits_and_errors() -> None:
    ell = G.grow(G.grow(G.Leaf("sp1"), "sp1", "down", "sp2"), "sp1", "right", "sp3")

    for bad, kwargs in (
        (lambda: G.grow(ell, "sp1", "right", "sp9"), "occupied direction"),
        (lambda: G.grow(ell, "sp1", "left", "sp2"), "duplicate id"),
        (lambda: G.neighbour(ell, "nope", "left"), "unknown subplot"),
    ):
        try:
            bad()
        except PlotError:
            pass
        else:
            raise AssertionError(f"expected PlotError for {kwargs}")

    # The pinwheel (AAB / CEB / CDD) is a non-slicing dissection: no sequence
    # of grows reaches it, and its defining property is having no full-width
    # or full-height cut line at all. At five subplots that top-level check
    # is exactly sufficient -- a non-slicing *subregion* would itself need
    # five subplots, so it cannot hide inside a smaller one.
    def has_top_level_cut(g: G.GridSpec) -> bool:
        if g.rows == 1 and g.cols == 1:
            return True
        cells = list(g.cells.values())
        def clear_row(row):
            return all(not (cell.row <= row < cell.row + cell.rowspan - 1) for cell in cells)

        def clear_col(column):
            return all(
                not (cell.col <= column < cell.col + cell.colspan - 1)
                for cell in cells
            )
        return (any(clear_row(r) for r in range(1, g.rows))
                or any(clear_col(k) for k in range(1, g.cols)))

    seen, frontier = set(), [G.Leaf("sp1")]
    for step in range(4):
        nxt = []
        for tree in frontier:
            for subplot in G.leaves(tree):
                for direction in ("up", "down", "left", "right"):
                    if G.can_grow(tree, subplot, direction):
                        grown = G.grow(tree, subplot, direction, f"n{step}{subplot}{direction}")
                        g = G.to_grid(grown)
                        assert has_top_level_cut(g), f"non-slicing layout reached: {g.cells}"
                        seen.add((g.rows, g.cols))
                        nxt.append(grown)
        frontier = nxt[:40]  # breadth is enough; this is a property check
    assert (2, 2) in seen and (1, 3) in seen and (3, 1) in seen
    print(f"OK: errors raise; every reachable 5-subplot layout is a slicing dissection "
          f"({len(seen)} grid shapes checked).")


def test_grid_json_round_trip() -> None:
    tree = G.grow(G.grow(G.grow(G.Leaf("sp1"), "sp1", "down", "sp2"),
                         "sp2", "right", "sp3"), "sp1", "right", "sp4")
    assert G.from_json(G.to_json(tree)) == tree
    # Fractions survive as exact strings, so a reloaded layout derives the
    # identical grid rather than a sliver-ridden float approximation.
    assert G.to_json(tree)["weights"] == ["1/2", "1/2"]
    print("OK: layout tree round-trips through JSON with exact weights.")


# ----------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------
def test_palette_never_clips_and_never_runs_out() -> None:
    # A naive "multiply every channel" would saturate here and shift hue.
    assert palette.shade("#FFFFFF", 0.9) == "#FFFFFF"
    assert palette.shade("#000000", -0.9) == "#000000"
    assert palette.shade("#FF0000", 1.0) == "#FFFFFF"
    assert palette.shade("#FF0000", -1.0) == "#000000"
    assert palette.shade("#0072B2", 0.0) == "#0072B2"

    pal = palette.get_palette("rainbow")
    assert len(pal) == 8
    seen = [pal.at(i) for i in range(24)]
    assert len(set(seen)) == 24, "cycling must stay distinguishable, not repeat"
    assert seen[:8] == list(pal.colours), "the first cycle is the palette itself"
    assert pal.at(9) == pal.at(9), "deterministic"

    g = palette.grade("#0072B2", 5)
    assert len(g) == 5 and g[2] == "#0072B2", "odd-sized groups centre on the base"
    assert palette.grade("#0072B2", 1) == ["#0072B2"]
    assert palette.rgba("#0072B2", 0.2) == "rgba(0,114,178,0.2)"

    for name in ("crayons", "rainbow", "heat"):
        assert all(len(c) == 7 and c.startswith("#") for c in palette.PALETTES[name].colours)
    print("OK: shading never clips; palettes cycle deterministically without repeating.")


def test_crayons_is_the_default_palette_and_rainbow_stays_available() -> None:
    """crayons is the new quiet default for a fresh trace; rainbow remains a
    fully-supported second option, not deprecated or hidden."""
    assert palette.DEFAULT_PALETTE == "crayons"
    assert palette.get_palette() is palette.CRAYONS
    assert list(palette.PALETTES) == ["crayons", "rainbow", "heat"], \
        "crayons first so it is the colour picker's own default choice"
    assert PlotSpec().palette == "crayons"
    assert len(palette.CRAYONS) == 10 and palette.CRAYONS.kind == "discrete"
    print("OK: crayons is the default palette; rainbow is still there as a second option.")


def test_continuous_palette_sampling() -> None:
    """heat is continuous: assigned to a group, it interpolates across its
    own gradient for however many members there are. rainbow stays discrete
    -- indexed, never interpolated, since blending between two arbitrary
    qualitative swatches would pass through a meaningless intermediate."""
    heat, rainbow = palette.get_palette("heat"), palette.get_palette("rainbow")
    assert heat.kind == "continuous" and rainbow.kind == "discrete"

    # A lone sample isn't "spread across" anything -- the midpoint, not an
    # arbitrary endpoint, and stable across repeated calls.
    mid = palette.sample(heat, 1)
    assert mid == palette.sample(heat, 1)
    assert mid[0] not in heat.colours, "the midpoint of 6 stops is not one of them"

    # n=2 lands exactly on the two ends; n=6 exactly reproduces the anchors;
    # values in between are monotonically interpolated, not just any colour.
    assert palette.sample(heat, 2) == [heat.colours[0], heat.colours[-1]]
    assert palette.sample(heat, 6) == list(heat.colours)
    ten = palette.sample(heat, 10)
    assert len(ten) == 10 and len(set(ten)) == 10
    assert ten[0] == heat.colours[0] and ten[-1] == heat.colours[-1]

    # A discrete palette never interpolates -- sample() degrades to at(i),
    # so callers never need to branch on `kind` themselves.
    assert palette.sample(rainbow, 4) == [rainbow.at(i) for i in range(4)]

    try:
        palette.sample(heat, 0)
    except PlotError:
        pass
    else:
        raise AssertionError("sample() needs at least one colour")
    print("OK: heat interpolates its gradient; rainbow stays a plain indexed lookup.")


# ----------------------------------------------------------------------
# Legend: two permutations over one index space
# ----------------------------------------------------------------------
def test_legend_colour_coupling() -> None:
    lg = Legend()
    for e in ("e1", "e2", "e3"):
        lg.append(e)
    assert lg.is_default_coupling
    assert [c.palette_index for c in lg.colours] == [0, 1, 2]

    # Move the item alone: it takes on the colour pinned to its new position.
    lg.move_entry(2, 0)
    assert lg.entries == ["e3", "e1", "e2"]
    assert [c.palette_index for c in lg.colours] == [0, 1, 2]

    # Move both: the item keeps its own colour to the new position.
    lg.move_both(0, 2)
    assert lg.entries == ["e1", "e2", "e3"]
    assert [c.palette_index for c in lg.colours] == [1, 2, 0]
    assert not lg.is_default_coupling

    # Move the colour alone: items stay put, two of them swap colour.
    before = list(lg.entries)
    lg.move_colour(0, 1)
    assert lg.entries == before
    assert [c.palette_index for c in lg.colours] == [2, 1, 0]

    # Deleting from a still-default legend re-closes the gap; a customised
    # one is left exactly as the user arranged it.
    plain = Legend()
    for e in ("a", "b", "c"):
        plain.append(e)
    plain.remove("b")
    assert [c.palette_index for c in plain.colours] == [0, 1]
    lg.remove("e2")
    assert [c.palette_index for c in lg.colours] == [2, 0]
    print("OK: item/colour/both moves behave, and the default coupling is an invariant not a flag.")


# ----------------------------------------------------------------------
# Stride
# ----------------------------------------------------------------------
def _series(label, n=10, npf=0.02, frames=1, t0=0.0, value=1.0, y_label="RMSD (A)"):
    src = SourceRef(dat=Path(f"/tmp/{label}.dat"), ns_per_frame=npf, value_column="rmsd_calc", kind="rmsd")
    x = t0 + np.arange(1, n + 1) * npf * frames
    return Series(id=label, label=label, source=src, stride=StrideSpec.of(frames, npf),
                  x=x, y=np.full(n, float(value)), y_label=y_label)


def test_stride_matching_matrix() -> None:
    axis = [_series("a", frames=5, npf=0.02)]  # 0.10 ns stride

    exact = stride.match_stride(axis, 0.02)
    assert exact.severity == "exact" and exact.frames == 5

    # Same physical stride reached from a different ntwx -- the whole point
    # of matching on ns rather than on row count.
    info = stride.match_stride(axis, 0.05)
    assert info.severity == "info" and info.frames == 2 and info.achieved_ns == 0.1

    # Natively coarser than the axis: matching would mean inventing samples.
    block = stride.match_stride(axis, 0.2)
    assert block.severity == "block" and not block.ok
    assert "inventing data" in block.reason
    assert any(a.harmonise_axis_to_ns == 0.2 for a in block.alternatives)

    warn = stride.match_stride(axis, 0.03)
    assert warn.severity == "warn" and warn.needs_confirmation
    assert warn.frames == 3 and abs(warn.error_pct - 10.0) < 1e-9
    assert any(a.harmonise_axis_to_ns for a in warn.alternatives)

    # Two different strides already present: never silently pick one.
    mixed = stride.match_stride([_series("a", frames=5), _series("b", frames=10)], 0.02)
    assert mixed.severity == "block" and len(mixed.alternatives) == 3

    assert stride.match_stride([], 0.02).severity == "block"
    print("OK: stride matching blocks, warns and informs exactly per the matrix.")


def test_addition_warnings() -> None:
    axis = [_series("a", n=500)]
    assert stride.addition_warnings(_series("b", n=500), axis) == []
    assert any("does not overlap" in w for w in stride.addition_warnings(_series("late", n=50, t0=900.0), axis))
    assert any("point(s) after striding" in w for w in stride.addition_warnings(_series("tiny", n=5), axis))
    assert any("different quantities" in w
               for w in stride.addition_warnings(_series("deg", n=500, y_label="Dihedral (deg)"), axis))
    print("OK: non-blocking additions still say what is odd about them.")


# ----------------------------------------------------------------------
# Derived statistics
# ----------------------------------------------------------------------
def test_derive_stops_at_the_shortest_member() -> None:
    members = [_series("a", n=10, value=1.0), _series("b", n=6, value=3.0), _series("c", n=8, value=2.0)]
    stats = derive.derive("e1", members)
    assert len(stats["mean"].x) == 6, "the mean is defined only where every member has data"
    assert stats["mean"].y[0] == 2.0 and stats["min"].y[0] == 1.0 and stats["max"].y[0] == 3.0
    assert derive.truncated_by(members) == "b"

    # Equal stride_ns from different ntwx must still align.
    grid, _ = derive.align([_series("p", n=5, npf=0.02, frames=5), _series("q", n=5, npf=0.05, frames=2)])
    assert np.allclose(grid, [0.1, 0.2, 0.3, 0.4, 0.5])

    for bad, why in (
        ([_series("p", n=5), _series("q", n=5, t0=0.01)], "out of phase"),
        ([_series("p", n=5, frames=1), _series("q", n=5, frames=2)], "different strides"),
        ([_series("p", n=5), _series("q", n=5, t0=100.0)], "never overlap"),
    ):
        try:
            derive.derive("e1", bad)
        except PlotError:
            pass
        else:
            raise AssertionError(f"expected PlotError: {why}")
    print("OK: statistics align on physical time and never fabricate a value.")


# ----------------------------------------------------------------------
# Figure resolution
# ----------------------------------------------------------------------
def _demo_spec(n: int = 20) -> PlotSpec:
    spec = PlotSpec(title="demo")
    sp1 = spec.first_subplot
    spec.subplots[sp1].y_title = "RMSD (A)"

    def add(label, value):
        s = _series(label, n=n, value=value)
        s.id = spec.new_id("s")
        spec.series[s.id] = s
        return s

    members = [add(f"rep {i}", 1.0 + i) for i in (1, 2, 3)]
    spec.add_entry(sp1, GroupEntry(id=spec.new_id("e"), label="ensemble",
                                   members=[m.id for m in members],
                                   representation=MinMaxMeanFill()))
    solo = add("2ndp", 5.0)
    spec.add_entry(sp1, SeriesEntry(id=spec.new_id("e"), label=solo.label, series=solo.id))
    first = add("reference", 0.5)
    spec.add_entry(sp1, SeriesEntry(id=spec.new_id("e"), label=first.label, series=first.id), position=0)

    sp2 = spec.add_subplot(sp1, "down")
    spec.subplots[sp2].y_title = "RMSD (A)"
    tail = add("stripped", 2.5)
    spec.add_entry(sp2, SeriesEntry(id=spec.new_id("e"), label=tail.label, series=tail.id))
    return spec


def test_resolve_colours_and_group_traces() -> None:
    spec = _demo_spec()
    traces = figure.resolve(spec)
    pal = palette.get_palette("crayons")

    # Colour follows legend position; a group takes ONE position and one colour.
    by_entry = {}
    for t in traces:
        by_entry.setdefault(t.entry, []).append(t)
    order = spec.subplots["sp1"].legend.entries
    assert [t.colour for t in by_entry[order[0]]] == [pal.at(0)]
    assert by_entry[order[1]][-1].colour == pal.at(1), "the group's mean carries the base colour"
    assert [t.colour for t in by_entry[order[2]]] == [pal.at(2)]

    # Exactly one legend row per entry, group included.
    assert sum(t.showlegend for t in traces) == 4

    group = by_entry[order[1]]
    assert [t.role for t in group] == ["min", "max", "mean"]
    # `tonexty` fills to the PREVIOUS trace, so min must immediately precede max.
    assert group[1].fill == "tonexty" and group[1].index == group[0].index + 1

    for rep, roles in (
        (ShowAllGraded(), ["member", "member", "member"]),
        (ShowAllPlusMean(), ["member", "member", "member", "mean"]),
    ):
        spec.entries[order[1]].representation = rep
        got = [t.role for t in figure.resolve(spec) if t.entry == order[1]]
        assert got == roles, (rep, got)
    print("OK: a group is one legend row and one colour, and band traces stay in fill order.")


def test_show_all_graded_gives_every_member_its_own_legend_row() -> None:
    """Unlike the other two representations, show_all_graded draws every
    member as a genuinely distinct trace -- each keeps its own name and its
    own legend row, rather than the group riding under one summary entry."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    members = spec.series_of(group_id)
    spec.entries[group_id].representation = ShowAllGraded()

    traces = [t for t in figure.resolve(spec) if t.entry == group_id]
    assert all(t.showlegend for t in traces), "every member must show in the legend, not just the first"
    assert [t.name for t in traces] == [m.label for m in members], "each keeps its own label, not the group's"
    print("OK: show_all_graded keeps every member as its own separate legend entry.")


def test_show_all_graded_defaults_to_a_real_gradient() -> None:
    """No shading between the lines by default: a continuous palette gives
    genuinely different colours, at full opacity -- not one base colour
    shaded into near-identical lightness steps, which reads as a solid blob
    once several overlapping traces are drawn on top of each other. This is
    what a still-uncustomised colour slot resolves to once show_all_graded
    is chosen -- see _h_group_repr's own defaulting, exercised separately
    at the TUI level below."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    spec.entries[group_id].representation = ShowAllGraded()
    position = spec.subplots["sp1"].legend.index_of(group_id)
    spec.subplots["sp1"].legend.colours[position] = ColourSlot(continuous_palette="heat")

    traces = [t for t in figure.resolve(spec) if t.entry == group_id]
    colours = [t.colour for t in traces]
    assert len(set(colours)) == len(colours), colours
    assert all(t.opacity == 1.0 for t in traces)
    assert all(t.fill is None for t in traces)
    print("OK: show_all_graded's default (a continuous palette) gives every member a genuinely distinct colour.")


def test_show_all_graded_shades_one_colour_when_explicitly_picked() -> None:
    """Picking a plain colour from a non-continuous palette is different
    from the default: show_all_graded's whole point there is one colour,
    shaded lighter/darker across its members -- the graded look is what
    was explicitly asked for by picking a single colour instead of a
    gradient, so it is not "shading between the lines" in the way an
    accidentally-repeated or accidentally-faded colour was."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    spec.entries[group_id].representation = ShowAllGraded()
    position = spec.subplots["sp1"].legend.index_of(group_id)
    spec.subplots["sp1"].legend.colours[position] = ColourSlot(override="#0072B2")

    members = spec.series_of(group_id)
    colours = spec.group_member_colours("sp1", group_id)
    assert len(set(colours)) == len(members), colours
    expected = palette.grade("#0072B2", len(members), span=0.8)
    assert colours == expected, (colours, expected)
    assert "#0072B2" in colours, "an odd member count must include the picked colour itself, unshaded"
    print("OK: show_all_graded shades one explicitly-picked colour +/-40% across its members.")


def test_show_all_graded_continuous_anchor_shades_the_topmost_colour() -> None:
    """The actual mechanism `_h_group_repr` uses to default an uncustomised
    slot: `continuous_anchor` shades *that one colour* +/-40% across the
    members, same span as an explicit discrete pick -- and the group's own
    displayed colour (its REVIEW/schematic swatch) is the anchor itself,
    exactly, not some derived sample."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    spec.entries[group_id].representation = ShowAllGraded()
    position = spec.subplots["sp1"].legend.index_of(group_id)
    anchor = "#8DD3C7"
    spec.subplots["sp1"].legend.colours[position] = ColourSlot(continuous_anchor=anchor)

    assert spec.colour_of("sp1", position) == anchor, "the group's own swatch is the anchor colour, unchanged"
    members = spec.series_of(group_id)
    colours = spec.group_member_colours("sp1", group_id)
    assert colours == palette.grade(anchor, len(members), span=0.8)
    assert len(set(colours)) == len(members), colours
    assert anchor in colours, "an odd member count must include the anchor itself, unshaded, in the middle"
    print("OK: a continuous anchor shades the topmost trace's own colour +/-40% across the members.")


def test_show_all_plus_mean_also_keeps_individual_legend_rows() -> None:
    """Same rule, same reason: if a member is drawn on screen, its name
    must be discoverable in the legend -- show_all_plus_mean's members were
    the one representation still hiding behind showlegend=False."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    members = spec.series_of(group_id)
    spec.entries[group_id].representation = ShowAllPlusMean()

    traces = [t for t in figure.resolve(spec) if t.entry == group_id]
    member_traces = [t for t in traces if t.role == "member"]
    assert len(member_traces) == len(members) and all(t.showlegend for t in member_traces)
    assert [t.name for t in member_traces] == [m.label for m in members]
    mean = next(t for t in traces if t.role == "mean")
    assert mean.showlegend and mean.name == f"{spec.entries[group_id].label} mean"
    print("OK: show_all_plus_mean also keeps every member as its own separate legend entry.")


def test_show_all_plus_mean_gives_distinct_colours_and_a_neutral_mean() -> None:
    """No shading between the lines here either: members must be distinct,
    full-opacity colours (not one faded, translucent shade shared by all of
    them, which is exactly what alpha-blends into a shaded band wherever
    they overlap); the mean is a neutral colour, not the group's own base,
    so it reads as a reference line rather than competing for identity."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    spec.entries[group_id].representation = ShowAllPlusMean()

    traces = [t for t in figure.resolve(spec) if t.entry == group_id]
    members = [t for t in traces if t.role == "member"]
    member_colours = [t.colour for t in members]
    assert len(set(member_colours)) == len(member_colours), member_colours
    assert all(t.opacity == 1.0 and t.fill is None for t in members)
    mean = next(t for t in traces if t.role == "mean")
    assert mean.colour == ShowAllPlusMean().mean_colour == "#000000"
    assert mean.colour not in member_colours
    print("OK: show_all_plus_mean gives every member a distinct colour and the mean a neutral one.")


def test_group_member_colours_can_be_overridden_individually() -> None:
    """An explicit per-member colour override wins over the algorithmic
    sequence for exactly that one member, and nothing else -- the whole
    point of separating "which colours exist" from "which trace wears
    which one" enough to let a user tweak a single line."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]
    entry = spec.entries[group_id]
    entry.representation = ShowAllGraded()
    default_colours = spec.group_member_colours("sp1", group_id)

    overridden_member = entry.members[1]
    entry.member_colours[overridden_member] = "#123456"
    colours = spec.group_member_colours("sp1", group_id)
    assert colours[1] == "#123456"
    assert colours[0] == default_colours[0] and colours[2] == default_colours[2]

    del entry.member_colours[overridden_member]
    assert spec.group_member_colours("sp1", group_id) == default_colours, "removing the override restores the default"
    print("OK: a member colour override changes exactly that one member, and clearing it restores the default.")


def test_continuous_palette_assigned_to_a_group() -> None:
    """heat assigned to a group: show_all_graded spreads members across the
    full gradient; the other two representations pick the midpoint as their
    one base/mean colour, exactly as if a single discrete colour had been
    chosen instead -- a continuous palette is just another way to pick a
    colour for those two, not a different rendering path."""
    spec = _demo_spec()
    order = spec.subplots["sp1"].legend.entries
    group_id = order[1]  # the 3-member group in _demo_spec
    position = spec.subplots["sp1"].legend.index_of(group_id)
    spec.subplots["sp1"].legend.colours[position] = ColourSlot(continuous_palette="heat")

    n = len(spec.entries[group_id].members)
    expected = palette.sample(palette.get_palette("heat"), n)
    assert spec.group_member_colours("sp1", group_id) == expected
    assert spec.colour_of("sp1", position) == palette.sample(palette.get_palette("heat"), 1)[0]

    spec.entries[group_id].representation = ShowAllGraded()
    traces = figure.resolve(spec)
    members = [t for t in traces if t.entry == group_id and t.role == "member"]
    assert [t.colour for t in members] == expected, "show_all_graded must spread across the gradient"
    assert len(set(t.colour for t in members)) == n, "every member gets a genuinely distinct colour"

    spec.entries[group_id].representation = MinMaxMeanFill()
    traces = figure.resolve(spec)
    mean = next(t for t in traces if t.entry == group_id and t.role == "mean")
    assert mean.colour == palette.sample(palette.get_palette("heat"), 1)[0], (
        "min/max/mean has one base colour, not N -- continuous palette picks its midpoint")
    print("OK: a continuous palette spreads across show_all_graded, and picks a midpoint elsewhere.")


def test_figure_axis_dedup_and_theme() -> None:
    spec = _demo_spec()
    fig = figure.build_figure(spec)

    titles = {k: fig.layout[k].title.text for k in fig.layout if k.startswith("xaxis")}
    assert sorted(titles.values(), key=str) == [None, "Time (ns)"], titles
    ys = {k: fig.layout[k].title.text for k in fig.layout if k.startswith("yaxis")}
    assert all(v == "RMSD (A)" for v in ys.values()), ys

    ax = fig.layout.xaxis
    assert ax.showgrid is False and ax.showline is True
    assert ax.mirror is True, "the box is closed on all sides without mirroring ticks"
    assert ax.linewidth == 1.75 and ax.tickwidth == 1.75
    assert fig.layout.plot_bgcolor == "white" and fig.layout.paper_bgcolor == "white"
    assert len([k for k in fig.layout if k.startswith("legend")]) == 2, "one legend per subplot"

    # The inner axis of the shared-scale pair (sp1, on top) has no title, no
    # tick labels and -- the actual point of this fix -- no tick marks either;
    # an axis with nothing to say should not still draw ticks that imply it
    # has something of its own to show.
    assert ax.showticklabels is False and ax.ticks == "", (
        "an axis whose title and labels are deduped away must lose its tick marks too")
    outer = fig.layout.xaxis2
    assert outer.showticklabels is True and outer.ticks == "outside", (
        "the outermost axis of the shared-scale group must keep its ticks")

    # sp1/sp2 are stacked -- zooming an x range on either must apply to
    # both. They are not side-by-side, so y stays independent.
    assert fig.layout.xaxis2.matches == "x", "stacked subplots must have their x-axes linked"
    assert fig.layout.yaxis.matches is None and fig.layout.yaxis2.matches is None
    print("OK: house style applied; stacked subplots share one x title, ticks included.")


def test_side_by_side_subplots_link_the_y_axis_not_x() -> None:
    """The mirror image of the stacked case above: side-by-side subplots
    link y (a zoomed y range means the same thing on both), and leave x
    independent since they are not stacked."""
    spec = PlotSpec()
    sp1 = spec.first_subplot
    sp2 = spec.add_subplot(sp1, "right")
    for sid, value in ((sp1, 1.0), (sp2, 2.0)):
        s = _series(f"s-{sid}", n=10, value=value)
        s.id = spec.new_id("s")
        spec.series[s.id] = s
        spec.add_entry(sid, SeriesEntry(id=spec.new_id("e"), label=s.label, series=s.id))

    fig = figure.build_figure(spec)
    assert fig.layout.yaxis2.matches == "y", "side-by-side subplots must have their y-axes linked"
    assert fig.layout.xaxis.matches is None and fig.layout.xaxis2.matches is None
    print("OK: side-by-side subplots link y, not x.")


def test_a_single_subplot_links_nothing() -> None:
    """No other subplot to link to -- must not raise or set a self-match."""
    spec = PlotSpec()
    s = _series("solo", n=10, value=1.0)
    s.id = spec.new_id("s")
    spec.series[s.id] = s
    spec.add_entry(spec.first_subplot, SeriesEntry(id=spec.new_id("e"), label=s.label, series=s.id))
    fig = figure.build_figure(spec)
    assert fig.layout.xaxis.matches is None and fig.layout.yaxis.matches is None
    print("OK: a single subplot links nothing, and building it does not raise.")


def test_empty_plot_raises() -> None:
    try:
        figure.resolve(PlotSpec())
    except PlotError as exc:
        assert "nothing to plot" in str(exc)
    else:
        raise AssertionError("an empty spec must raise, not return a blank figure")

    spec = _demo_spec()
    spec.entries[spec.subplots["sp1"].legend.entries[1]].representation = MinMaxMeanFill()
    spec.series[list(spec.series)[0]].stride = StrideSpec(frames=9, ns=0.9)
    try:
        spec.validate()
    except PlotError as exc:
        assert "Harmonise" in str(exc)
    else:
        raise AssertionError("a mean over mixed strides must raise")
    print("OK: empty figures and incoherent groups raise instead of rendering.")


# ----------------------------------------------------------------------
# .plotdata
# ----------------------------------------------------------------------
def test_plotdata_round_trip(tmp: Path) -> None:
    spec = _demo_spec(n=500)  # a realistic trace length: the size claim below
                              # is about data, not about fixed header overhead
    traces = figure.resolve(spec)
    archive = plotdata.save_plotdata(spec, tmp / "demo.plotdata", traces)
    tsv = plotdata.write_data_tsv(spec, tmp / "demo.data.tsv", traces)

    # Replays the stored traces; verify=True also re-derives and compares.
    fig = plotdata.load_plotdata(archive, verify=True)
    assert len(fig.data) == len(traces)

    reopened = plotdata.open_for_edit(archive)
    assert sorted(reopened.series) == sorted(spec.series), "group members are kept even when undrawn"
    for sid, original in spec.series.items():
        assert np.array_equal(reopened.series[sid].x, original.x), "float64 must be exact"
        assert np.array_equal(reopened.series[sid].y, original.y)
    assert reopened.subplots["sp1"].legend.entries == spec.subplots["sp1"].legend.entries
    replayed = figure.resolve(reopened)
    band = [t for t in replayed if t.role == "max"]
    assert band and band[0].fill == "tonexty", "the reopened group still fills its envelope"

    # A tampered archive is caught, not silently half-loaded.
    import zipfile
    broken = tmp / "broken.plotdata"
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(broken, "w") as dst:
        for item in src.namelist():
            data = src.read(item)
            dst.writestr(item, b'{"schema_version": 1}' if item == "figure.json" else data)
    try:
        plotdata.load_plotdata(broken)
    except PlotError as exc:
        assert "checksum" in str(exc)
    else:
        raise AssertionError("a tampered archive must raise")

    import pandas as pd
    df = pd.read_csv(tsv, sep="\t", comment="#")
    assert list(df.columns) == ["subplot", "entry", "series", "label", "role", "x_ns", "y"]
    assert df.x_ns.dtype == float and len(df) == sum(len(t.x) for t in traces)
    assert archive.stat().st_size < tsv.stat().st_size, "the archive should be the compact one"
    print(f"OK: .plotdata round-trips exactly ({archive.stat().st_size:,} B vs "
          f"{tsv.stat().st_size:,} B of readable TSV) and detects tampering.")


# ----------------------------------------------------------------------
# Loading a bare .dat -- the agnostic door
# ----------------------------------------------------------------------
def test_load_series_from_a_bare_dat(tmp: Path) -> None:
    dat = tmp / "sim_10ns_1_@CA_self1.dat"
    dat.write_text("#Frame      rmsd_calc     other\n" +
                   "".join(f"{i:8d} {i * 0.1:14.4f} {i:10d}\n" for i in range(1, 101)))

    assert catalogue.value_columns(dat) == ["rmsd_calc", "other"]

    s = catalogue.load_series(dat, ns_per_frame=0.02, series_id="s1")
    assert s.label == dat.stem and s.y_label == "rmsd_calc"
    assert len(s.x) == 100 and abs(s.x[0] - 0.02) < 1e-12
    assert s.stride.frames == 1 and abs(s.stride.ns - 0.02) < 1e-12

    strided = catalogue.load_series(dat, ns_per_frame=0.02, series_id="s2", stride=10)
    assert len(strided.x) == 10 and abs(strided.stride.ns - 0.2) < 1e-12
    assert strided.source.n_frames_full == 100, "the full length is remembered even when thinned"

    # t0_ns is what stops an extension-only .dat overlaying production at ~0 ns.
    shifted = catalogue.load_series(dat, ns_per_frame=0.02, series_id="s3", t0_ns=10.0)
    assert abs(shifted.x[0] - 10.02) < 1e-12 and abs(shifted.x[-1] - 12.0) < 1e-12

    picked = catalogue.load_series(dat, ns_per_frame=0.02, series_id="s4", value_column="other")
    assert picked.y_label == "other" and picked.y[0] == 1.0

    for kwargs in ({"ns_per_frame": 0}, {"ns_per_frame": 0.02, "stride": 0}):
        try:
            catalogue.load_series(dat, series_id="x", **kwargs)
        except PlotError:
            pass
        else:
            raise AssertionError(f"expected PlotError for {kwargs}")

    cat = catalogue.catalogue_from_dats([dat], ns_per_frame=0.02)
    only = cat.all_dats()[0]
    assert only.columns == ("rmsd_calc", "other") and only.ns_per_frame_source == "user"
    print("OK: any bare .dat plots, with ns_per_frame required and t0_ns honoured.")


# ----------------------------------------------------------------------
# The interactive builder, driven entirely by key presses
# ----------------------------------------------------------------------
def _fake_catalogue(tmp: Path, subjects=("1qys", "2ndp"), replicates=3):
    """A experiment's worth of real .dat files, with the metadata a log supplies."""
    from prowaps.plot.catalogue import CatalogueDat, CatalogueNc, CatalogueExperiment, CatalogueSystem, TrajectoryRole

    out = []
    for si, system in enumerate(subjects):
        ncs = []
        for r in range(1, replicates + 1):
            dat = tmp / f"{system}_sim_2ns_{r}.dat"
            dat.write_text("#Frame      rmsd_calc\n" + "".join(
                f"{i:8d} {1.0 + si + 0.1 * r + 0.01 * i:14.4f}\n" for i in range(1, 101)))
            nc = f"{system}/sim_2ns_{r}/prod.nc"
            ncs.append(CatalogueNc(
                path=tmp / nc, role=TrajectoryRole.PROD, ns_per_frame=0.02, t0_ns=0.0,
                present=False, display_path=f"demo/{nc}",
                dats=(CatalogueDat(
                    path=dat, ns_per_frame=0.02, kind="rmsd",
                    params={"sele": "@CA", "ref_frame": 1}, columns=("rmsd_calc",),
                    inputs_nc=(NcRef(nc, "prod", False),), n_rows=100, system=system,
                ),),
            ))
        out.append(CatalogueSystem(name=system, ncs=tuple(ncs)))
    return CatalogueExperiment(name="demo", root=tmp, systems=tuple(out))


def _runner(tmp: Path):
    from prowaps.plot.tui.machine import initial_state
    from prowaps.plot.tui.run import Runner

    cat = _fake_catalogue(tmp)
    return Runner(state=initial_state([cat]), load_catalogue=lambda p: cat, out_dir=tmp / "plots")


def test_tui_worked_example(tmp: Path) -> None:
    """The whole described walkthrough, as key presses: 5 series in one
    subplot (a group of three between two singles) and a sixth below."""
    r = _runner(tmp)

    r.feed("<enter><enter><enter><enter>")                        # 1: no placing to do
    assert len(r.state.spec.series) == 1
    assert r.state.spec.subplots["sp1"].y_title == "RMSD (\u00c5)", (
        "the axis label comes from the analysis kind, not the raw column name")

    r.feed("<enter><enter><enter>")                               # 2: nc, dat, label
    assert r.state.screen is Screen.SUBPLOT_PLACE, "the 2nd dataset must be placed"
    r.feed("<enter>")
    assert r.state.screen is Screen.STRIDE_MATCH, "joining an occupied axis asks about stride"
    r.feed("<enter><up><enter>")                                  # match, ladder onto entry 0
    assert r.state.screen is Screen.GROUP_LABEL, "landing on an entry forms a group"
    r.feed("<enter><down><down><enter>")                          # name it, min/max/mean + fill

    r.feed("<enter><enter><enter><enter><enter><up><enter>")      # 3: joins the same group
    r.feed("<enter><enter><enter><enter><enter><enter>")          # 4: bottom, ungrouped
    r.feed("<enter><enter><enter><enter><enter><up><up><up><up><enter>")   # 5: top, ungrouped

    spec = r.state.spec
    legend = spec.subplots["sp1"].legend
    assert len(legend.entries) == 3, [spec.entries[e].label for e in legend.entries]
    top, middle, bottom = (spec.entries[e] for e in legend.entries)
    assert not top.is_group and not bottom.is_group
    assert middle.is_group and len(middle.members) == 3
    assert middle.representation.kind == "minmax_mean_fill"

    pal = palette.get_palette("crayons")
    assert [spec.colour_of("sp1", i) for i in range(3)] == [pal.at(0), pal.at(1), pal.at(2)]

    r.feed("<enter><enter><enter><down><enter><enter>")           # 6: a new subplot below
    assert spec.subplot_ids() == ["sp1", "sp2"]
    grid = G.to_grid(spec.layout)
    assert (grid.rows, grid.cols) == (2, 1)
    assert len(spec.series) == 6

    r.feed("d")
    assert r.state.screen is Screen.REVIEW
    r.feed("gworked<enter>")
    assert r.state.screen is Screen.DONE
    names = sorted(p.name for p in r.written)
    assert {"worked.data.tsv", "worked.html", "worked.plotdata"} <= set(names)
    assert set(names) <= {
        "worked.data.tsv", "worked.html", "worked.plotdata", "worked.png", "worked.svg"
    }
    assert r.figure is not None and len(r.figure.data) == 6, "3 singles + min/max/mean"
    print("OK: the described walkthrough runs end to end on key presses alone.")


def test_tui_ladder_maps_ordering_and_grouping_to_one_axis(tmp: Path) -> None:
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter>")                 # 2nd, up to the ladder
    assert r.state.screen is Screen.LEGEND_PLACE
    p = r.state.placement
    assert p.ladder_slot == 2, "new data starts un-grouped at the bottom"

    r.feed("<up>")
    assert p.ladder_slot == 1, "one up lands ON the entry above -- i.e. groups with it"
    r.feed("<up>")
    assert p.ladder_slot == 0, "one more steps past it, into the gap above"
    r.feed("<down><down>")
    assert p.ladder_slot == 2, "and back down to where it started"
    r.feed("<up><up>")

    r.feed("<enter>")                                             # commit at the top gap
    legend = r.state.spec.subplots["sp1"].legend
    assert len(legend.entries) == 2 and not r.state.spec.entries[legend.entries[0]].is_group
    print("OK: the gap/onto ladder expresses ordering and grouping with no extra key.")


def test_tui_grow_is_reversible_by_the_opposite_arrow(tmp: Path) -> None:
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter>")                               # to placement
    assert r.state.screen is Screen.SUBPLOT_PLACE

    r.feed("<down>")
    assert r.state.spec.subplot_ids() == ["sp1", "sp2"], "down grows a subplot below"
    r.feed("<up>")
    assert r.state.spec.subplot_ids() == ["sp1"], "coming back collects the empty one"
    r.feed("<right>")
    assert len(r.state.spec.subplot_ids()) == 2
    r.feed("<esc>")
    assert r.state.spec.subplot_ids() == ["sp1"], "backing out rolls the layout back too"
    assert r.state.screen is Screen.LABEL_PROMPT
    print("OK: growing a subplot is undone by the opposite arrow, and by backing out.")


def test_tui_backspace_is_delete_in_a_field_and_back_everywhere_else(tmp: Path) -> None:
    r = _runner(tmp)
    r.feed("<enter><enter>")                                      # -> label prompt, prefilled
    assert r.state.screen is Screen.LABEL_PROMPT and r.state.text_prefilled
    prefilled = r.state.text

    r.feed("<back>")
    assert r.state.screen is Screen.LABEL_PROMPT, "backspace must not leave a text field"
    assert r.state.text == prefilled[:-1]

    r.feed("<esc>")
    assert r.state.screen is Screen.DAT_LIST, "esc is the universal back"

    r.feed("<back>")
    assert r.state.screen is Screen.SOURCE_BROWSER, "off a text field, backspace IS back"

    # Typing over a suggestion replaces it rather than appending to it.
    r.feed("<enter><enter>")
    r.feed("mine")
    assert r.state.text == "mine"
    print("OK: backspace deletes in a field, goes back outside one; typing replaces a suggestion.")


def test_tui_notebook_hands_back_a_live_handle(tmp: Path) -> None:
    """A notebook cell returns long before the plot exists.

    Returning `runner.figure` there would hand back None with no way to reach
    the figure once it did exist -- so the non-blocking displays return the
    runner itself, and `press()` drives it.
    """
    from prowaps.plot.tui.run import build_plot

    cat = _fake_catalogue(tmp, subjects=("1qys",), replicates=2)
    handle = build_plot([cat], load_catalogue=lambda p: cat,
                        out_dir=tmp / "plots", backend="html")
    assert handle.figure is None, "nothing has been built yet"
    assert hasattr(handle, "press"), "the handle must be drivable"

    painted = []
    handle.on_change = lambda r: painted.append(r.state.screen.value)
    handle.press("<enter><enter><enter><enter>")
    assert painted, "press() must repaint the display"
    assert len(handle.state.spec.series) == 1

    handle.press("<enter><enter><enter><enter><enter><up><enter>")
    handle.press("<enter><down><down><enter>")
    handle.press("dgnb<enter>")
    assert handle.figure is not None, "the figure appears on the handle once generated"
    assert {path.suffix for path in handle.written} >= {".html", ".plotdata", ".tsv"}

    # The blocking path is unchanged: a replayed key sequence returns the figure.
    fig = build_plot([cat], load_catalogue=lambda p: cat, out_dir=tmp / "p2",
                     keys="<enter><enter><enter><enter>dgk<enter>")
    assert fig is not None and hasattr(fig, "data")
    print("OK: the notebook handle stays reachable; the finished paths still return a Figure.")


def test_tui_web_backend_serves_real_keystrokes(tmp: Path) -> None:
    """The localhost display: real browser key names, no widget machinery.

    This is the path that works where the ipywidgets model-registration
    handshake does not, so it is driven here exactly as a browser drives it
    -- over HTTP, with `KeyboardEvent.key` names.
    """
    import json
    import urllib.error
    import urllib.request

    from prowaps.plot.tui.machine import initial_state
    from prowaps.plot.tui.run import Runner
    from prowaps._builder.webapp import BuilderServer

    cat = _fake_catalogue(tmp, subjects=("1qys",), replicates=3)
    runner = Runner(state=initial_state([cat]), load_catalogue=lambda p: cat,
                    out_dir=tmp / "plots")
    try:
        server = BuilderServer(runner).start()
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost test socket")
    try:
        page = urllib.request.urlopen(server.url).read().decode()
        assert "addEventListener('keydown'" in page, "the page must capture keys itself"
        assert "ipywidgets" not in page and "anywidget" not in page, (
            "the whole point is that this path needs no widget machinery")

        def press(key: str) -> dict:
            request = urllib.request.Request(
                server.url.replace("/?", "/key?"), method="POST",
                data=json.dumps({"key": key, "shift": False}).encode(),
                headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(request).read())

        # Real KeyboardEvent.key names, as a browser sends them.
        sequence = (["Enter"] * 4                                  # 1st series
                    + ["Enter"] * 5 + ["ArrowUp", "Enter"]          # 2nd, grouped with it
                    + list("ens") + ["Enter"]                       # name the group
                    + ["ArrowDown", "ArrowDown", "Enter"]           # min/max/mean + fill
                    + ["d", "g"] + list("web") + ["Enter"])         # review, generate
        for key in sequence:
            out = press(key)

        assert runner.figure is not None, "generating must fill in .figure"
        assert len(runner.state.spec.series) == 2
        assert sorted(Path(p).name for p in out["written"]) == [
            "web.data.tsv", "web.html", "web.plotdata", "web.png", "web.svg"]

        # It can write files, so it must not answer anything but its own page.
        try:
            urllib.request.urlopen(server.url.split("?")[0] + "?token=wrong")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403
        else:
            raise AssertionError("a bad token must be rejected")
    finally:
        server.stop()
    print("OK: the web display drives the builder over HTTP with real browser keys.")


def test_web_quit_button_stops_the_session(tmp: Path) -> None:
    """Regression: pressing "quit" on DONE looked like it did nothing.

    The server already returned ``"running": false`` -- the page's own JS
    just never read that field, so nothing visible happened. Confirmed here
    from both sides: the server-side flag actually flips, and the static
    page ships the client-side handling that reacts to it (verifying the
    page *behaves* correctly would need a real browser; this pins the two
    halves that make it possible).
    """
    import json
    import urllib.request

    from prowaps.plot.tui.machine import initial_state
    from prowaps.plot.tui.run import Runner
    from prowaps._builder.webapp import BuilderServer

    cat = _fake_catalogue(tmp, subjects=("1qys",), replicates=1)
    runner = Runner(state=initial_state([cat]), load_catalogue=lambda p: cat,
                    out_dir=tmp / "plots")
    try:
        server = BuilderServer(runner).start()
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost test socket")
    try:
        page = urllib.request.urlopen(server.url).read().decode()
        assert "data.running === false" in page, "the page must react to the running flag"
        assert "Session ended" in page

        def press(key: str) -> dict:
            request = urllib.request.Request(
                server.url.replace("/?", "/key?"), method="POST",
                data=json.dumps({"key": key, "shift": False}).encode(),
                headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(request).read())

        for key in (["Enter"] * 4 + ["d"]):
            press(key)
        assert runner.state.screen is Screen.REVIEW
        press("g")
        for ch in "quit_test":
            press(ch)
        press("Enter")
        assert runner.state.screen is Screen.DONE

        assert runner.state.running is True, "must not quit on its own"
        press("ArrowDown")  # -> the "quit" row (past "back")
        assert runner.state.row.key == "quit"
        result = press("Enter")
        assert result["running"] is False
        assert runner.state.running is False
    finally:
        server.stop()
    print("OK: quitting on the web backend actually flips running, and the page reacts to it.")


def test_web_backend_survives_a_broken_handler(tmp: Path) -> None:
    """A bug in a screen's handler must not look like a dropped connection.

    Uncaught, an exception here would propagate into the HTTP server's
    request thread, which drops the connection rather than answering it --
    the page then reports "lost contact with the kernel", indistinguishable
    from a real network fault and with the actual traceback thrown away.
    `press()` must always return a usable response instead.
    """
    from prowaps.plot.tui.machine import initial_state
    from prowaps.plot.tui.run import Runner
    from prowaps._builder.webapp import BuilderServer

    cat = _fake_catalogue(tmp, subjects=("1qys",), replicates=1)
    runner = Runner(state=initial_state([cat]), load_catalogue=lambda p: cat)
    try:
        server = BuilderServer(runner)
    except PermissionError:
        pytest.skip("sandbox does not permit binding a localhost test socket")

    def raises(event):
        raise RuntimeError("deliberate failure for this test")

    runner.send = raises
    result = server.press("Enter", False)
    assert "html" in result and result["html"], "must still return renderable HTML"
    assert runner.state.message_kind == "error"
    assert "internal error" in runner.state.message

    # And the case where rendering itself is what breaks.
    runner.send = lambda event: None
    original = runner.frame
    runner.frame = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        result = server.press("Enter", False)
        assert "Something went wrong rendering" in result["html"]
    finally:
        runner.frame = original
    print("OK: a broken handler or a broken render both stay recoverable, not a dropped connection.")


def test_render_never_overflows_its_width(tmp: Path) -> None:
    """Every line is exactly `width` columns, on every screen, at every width.

    One character too many and the terminal soft-wraps that line, which
    shifts everything below it -- so the display goes ragged as a whole, not
    just on the line that overran.
    """
    from prowaps.plot.tui.machine import initial_state
    from prowaps.plot.tui.render import MIN_WIDTH
    from prowaps.plot.tui.run import Runner

    cat = _fake_catalogue(tmp, subjects=("1qys",), replicates=3)

    def at(keys: str) -> Runner:
        r = Runner(state=initial_state([cat]), load_catalogue=lambda p: cat)
        return r.feed(keys) if keys else r

    walks = {
        "browser": "", "dat_list": "<enter>", "label": "<enter><enter>",
        "stride": "<enter><enter><enter>", "browser+1": "<enter><enter><enter><enter>",
        "place": "<enter><enter><enter><enter><enter><enter><enter>",
        "review": "<enter><enter><enter><enter>d",
    }
    for name, keys in walks.items():
        runner = at(keys)
        for width in (20, 40, 55, 71, 72, 80, 92, 120, 200):
            canvas = runner.frame(width, 18)
            expected = max(MIN_WIDTH, width)
            for i, line in enumerate(canvas.lines):
                got = len("".join(s.text for s in line))
                assert got == expected, f"{name} at width {width}, line {i}: {got} != {expected}"
            for text in (canvas.title, canvas.subtitle, *canvas.footer):
                assert len(text) <= expected, f"{name} at width {width}: {text!r} overflows"
    print("OK: every screen renders to exactly its width, from 20 columns to 200.")


def test_group_repr_screen_actually_renders_its_menu(tmp: Path) -> None:
    """Regression: GROUP_REPR used to be in render.FULL_WIDTH, which routes
    to the schematic only -- its own row list (the representation choices)
    was never drawn, so the cursor moved internally but nothing on screen
    ever changed. Confirmed by rendering the real canvas, not just state."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><up><enter><enter>")  # -> GROUP_REPR
    assert r.state.screen is Screen.GROUP_REPR

    before = r.frame(92, 14).plain()
    assert any("show all, graded" in line for line in before), (
        "the representation choices must actually be drawn, not just exist in state.rows")
    cursor_before = r.state.cursor

    r.feed("<down>")
    after = r.frame(92, 14).plain()
    assert r.state.cursor != cursor_before
    assert before != after, "moving the cursor must change what is rendered"

    r.feed("<enter>")
    group = next(e for e in r.state.spec.entries.values() if e.is_group)
    assert group.representation.kind == "show_all_plus_mean"
    print("OK: GROUP_REPR's menu actually renders, and arrow keys visibly move it.")


def test_choosing_show_all_graded_defaults_the_slot_to_continuous(tmp: Path) -> None:
    """Picking show_all_graded (from GROUP_REPR) assigns a continuous
    anchor to a still-uncustomised colour slot automatically -- anchored on
    whatever colour the slot already had (the target trace's own, from
    before the group even formed), not some unrelated fixed palette, so
    the group's colour identity does not jump the instant this
    representation gets picked. Only the first time: an explicit pick, or
    the fact this was already done once, must never be silently
    overwritten just because the representation gets chosen again."""
    r = _runner(tmp)
    original_colour = None

    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><up><enter>")  # 2nd, onto 1st -> forms a group -> GROUP_LABEL
    original_colour = r.state.spec.colour_of("sp1", 0)  # the group's colour, inherited from the target trace
    r.feed("<enter>")  # name it -> GROUP_REPR
    r.feed("<enter>")  # show all, graded (1st option) -> commits, back to the hub
    slot = r.state.spec.subplots["sp1"].legend.colours[0]
    assert slot.continuous_anchor == original_colour and slot.override is None and slot.continuous_palette is None

    # Explicitly pick a discrete colour instead.
    r.feed("d")
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key.startswith("entry:"))
    r.feed("<enter><down><enter>")  # -> ENTRY_DETAIL -> colour -> COLOUR_PALETTE_LIST
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "pal:rainbow")
    r.feed("<enter><enter>")  # rainbow, its first colour
    slot = r.state.spec.subplots["sp1"].legend.colours[0]
    assert slot.override == palette.RAINBOW.colours[0] and slot.continuous_anchor is None

    # Re-selecting show_all_graded (e.g. via GROUP_REPR again) must not
    # silently replace the colour the user just explicitly picked.
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "prop:representation")
    r.feed("<enter>")
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "rep:show_all_graded")
    r.feed("<enter>")
    slot = r.state.spec.subplots["sp1"].legend.colours[0]
    assert slot.override == palette.RAINBOW.colours[0] and slot.continuous_anchor is None, \
        "an explicit pick must survive re-choosing the same representation"
    print("OK: show_all_graded defaults an uncustomised slot to a continuous anchor, once, without overwriting a pick.")


def test_group_repr_previews_colours_and_label_before_committing(tmp: Path) -> None:
    """Cycling the cursor through GROUP_REPR's own options must update the
    schematic live -- the group's label and every row's colour reflect
    whatever is currently highlighted, not whatever is still actually
    committed. Confirmed both forming a brand-new group and reviewing an
    already-existing one, since both reach GROUP_REPR the same way."""
    def right_pane_swatch(line) -> str | None:
        """The first swatch colour at or after the pane divider -- REVIEW's
        own left-pane list has swatches of its own, so a bare "any ██ in
        this line" search risks picking up the wrong pane's colour."""
        full_text = "".join(s.text for s in line)
        if " | " not in full_text:
            return None
        divider_pos = full_text.index(" | ") + 3
        pos = 0
        for s in line:
            if pos >= divider_pos and "██" in s.text:
                return s.colour
            pos += len(s.text)
        return None

    def is_member_row(line) -> bool:
        # Member rows are "1qys_sim_2ns_1"/"..._2", ending in "_1"/"_2" --
        # a bare substring check would also match the GROUP's own label,
        # "1qys_sim_2ns", which contains "_2" itself (from "sim_2ns").
        right_text = "".join(s.text for s in line).split(" | ", 1)[-1].rstrip(" |")
        return right_text.endswith("_1") or right_text.endswith("_2")

    def dump(r):
        canvas = r.frame(140, 16)
        label_line = next(line for line in canvas.lines if "┌" in "".join(s.text for s in line))
        label = "".join(s.text for s in label_line).split(" | ", 1)[-1].split("┌")[0].strip(" |")
        member_colours = [right_pane_swatch(line) for line in canvas.lines if is_member_row(line)]
        return label, [c for c in member_colours if c is not None]

    r, group_id = _grouped_pair(tmp)  # currently min/max/mean + fill
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><enter>")  # -> ENTRY_DETAIL -> representation -> GROUP_REPR
    assert r.state.screen is Screen.GROUP_REPR

    label, colours = dump(r)
    assert label == "show all, graded"
    assert len(set(colours)) == 2, "graded defaults to a continuous gradient -- two distinct member colours"
    assert r.state.spec.entries[group_id].representation.kind == "minmax_mean_fill", \
        "previewing must not touch the actually-committed representation"

    r.feed("<down>")
    label, colours = dump(r)
    assert label == "show all + mean"
    assert len(set(colours)) == 2, "distinct member colours, not one shared band colour"

    r.feed("<down>")
    label, colours = dump(r)
    assert label == "min/max/mean + fill"
    assert len(set(colours)) == 1, "back to the shared band colour every member shows here"
    print("OK: GROUP_REPR previews the label and every row's colour live as the cursor moves.")


def test_group_colour_is_the_mean_colour_for_show_all_plus_mean(tmp: Path) -> None:
    """A show_all_plus_mean group's own "colour" -- the top row's swatch in
    REVIEW, the schematic, and ENTRY_DETAIL's "colour" property -- must be
    the mean line's own colour, not the (now otherwise-unused) legend slot
    every member's own colour is independently derived from."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><up><enter><enter>")  # 2nd, onto 1st -> GROUP_REPR
    r.feed("<down><enter>")  # show all + mean -> commits, back to the hub
    assert r.state.screen is Screen.SOURCE_BROWSER
    group_id = next(eid for eid, e in r.state.spec.entries.items() if e.is_group)
    mean_colour = r.state.spec.entries[group_id].representation.mean_colour
    assert mean_colour == "#000000"

    r.feed("d")  # -> REVIEW
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key.startswith("entry:"))
    review_swatch = r.state.rows[r.state.cursor].swatch
    assert review_swatch == mean_colour, "REVIEW's own row swatch must be the mean colour"

    assert r.state.spec.colour_of("sp1", 0) == mean_colour

    r.feed("<enter>")  # -> ENTRY_DETAIL
    colour_row = next(row for row in r.state.rows if row.key == "prop:colour")
    assert colour_row.swatch == mean_colour, "ENTRY_DETAIL's 'colour' property must show the mean colour too"

    canvas = r.frame(140, 14)
    # "show all + mean" (the representation's own left-margin label) is
    # unique to the group's own top row in the schematic -- the group's
    # plain label is a substring of its members' own labels too
    # ("1qys_sim_2ns" vs "1qys_sim_2ns_1"), so searching by that instead
    # would risk matching a member's row by accident.
    top_row = next(line for line in canvas.lines if "show all + mean" in "".join(s.text for s in line))
    schematic_swatch = next(s.colour for s in top_row if "██" in s.text)
    assert schematic_swatch == mean_colour, "the schematic's own top-row swatch must match too"
    print("OK: a show_all_plus_mean group's own displayed colour is the mean line's colour, everywhere.")


def test_schematic_and_review_show_individual_member_colours(tmp: Path) -> None:
    """A group's member rows -- in both REVIEW's own list and the
    schematic -- must show each member's OWN resolved colour for
    show_all_graded/show_all_plus_mean (genuinely distinct per member), but
    the group's one shared colour for min/max/mean, which never draws an
    individual member's own colour at all."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><up><enter><enter>")  # -> GROUP_REPR
    r.feed("<enter>")  # show all, graded (1st option) -> commits, back to the hub
    assert r.state.screen is Screen.SOURCE_BROWSER
    r.feed("d")  # -> REVIEW
    group_id = next(eid for eid, e in r.state.spec.entries.items() if e.is_group)
    member_colours = r.state.spec.group_member_colours("sp1", group_id)
    assert len(set(member_colours)) == 2, "the two members must have genuinely distinct colours"

    member_rows = [row for row in r.state.rows if row.key.startswith("member:")]
    assert [row.swatch for row in member_rows] == member_colours, \
        "REVIEW's own member rows must show each member's own colour, not the group's shared one"

    canvas = r.frame(140, 14)
    schematic_member_colours = []
    for line in canvas.lines:
        text = "".join(s.text for s in line)
        right_pane = text.split(" | ", 1)[-1]  # the schematic sits after the pane divider
        if "sim_2ns_1" in right_pane or "sim_2ns_2" in right_pane:
            schematic_member_colours.append(next(s.colour for s in line if "██" in s.text))
    assert schematic_member_colours == member_colours

    # min/max/mean: members share the one group colour, since it never
    # draws any member's own colour individually.
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key.startswith("entry:"))
    r.feed("<enter><down><down><enter>")  # name -> colour -> representation -> GROUP_REPR
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "rep:minmax_mean_fill")
    r.feed("<enter>")  # commits -> ENTRY_DETAIL (rename_target is set this time)
    r.feed("<esc>")     # -> REVIEW
    group_colour = r.state.spec.colour_of("sp1", 0)
    member_rows = [row for row in r.state.rows if row.key.startswith("member:")]
    assert [row.swatch for row in member_rows] == [group_colour, group_colour]
    print("OK: member rows show each member's own colour for graded/plus_mean, the shared one for min/max/mean.")


def test_review_shows_focus_and_colour_swatches(tmp: Path) -> None:
    """Regression: REVIEW was also in FULL_WIDTH, so its editable row list
    never rendered either -- "nothing changes to show what is focussed"."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><up><enter><enter><down><down><enter>")
    r.feed("<enter><enter><enter><enter><enter><enter>")  # a 2nd, ungrouped entry
    r.feed("d")
    assert r.state.screen is Screen.REVIEW

    canvas = r.frame(96, 14)
    plain = canvas.plain()
    assert any("┌" in line for line in plain), "a group's bracket must be visible"
    assert any("██" in line for line in plain), "a filled swatch, not dashes, must be visible"
    assert not any(re.search(r"\[#[0-9A-Fa-f]{6}\]", line) for line in plain), (
        "a raw hex code in brackets must not leak into the rendered row")

    # Moving the cursor changes which row is drawn selected/inverted.
    first = [(s.text, s.invert) for line in canvas.lines for s in line if s.invert]
    r.feed("<down><down><down>")
    second_canvas = r.frame(96, 14)
    second = [(s.text, s.invert) for line in second_canvas.lines for s in line if s.invert]
    assert first != second, "the rendered cursor position must move, not just state.cursor"
    print("OK: REVIEW renders its list, a real swatch, a bracket, and a moving cursor.")


def test_entry_detail_rename_commits_and_back_returns_one_level(tmp: Path) -> None:
    """Renaming: REVIEW -> (enter) -> ENTRY_DETAIL -> "name" -> GROUP_LABEL.

    Regression covered here: backing out of GROUP_LABEL must return to
    ENTRY_DETAIL (one level up), not skip past it to REVIEW, and must not
    fall into the *other* pre-existing bug where GROUP_LABEL assumed it was
    always reached while forming a brand-new group and sent Back to
    LEGEND_PLACE regardless."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>d")
    assert r.state.screen is Screen.REVIEW
    entry_id = r.state.rows[r.state.cursor].payload

    r.feed("<enter>")
    assert r.state.screen is Screen.ENTRY_DETAIL
    assert r.state.row.key == "prop:name", "cursor starts on the first property"
    r.feed("<enter>")
    assert r.state.screen is Screen.GROUP_LABEL
    assert r.state.text_prefilled and r.state.text == r.state.spec.entries[entry_id].label

    r.feed("Renamed<enter>")
    assert r.state.screen is Screen.ENTRY_DETAIL, "enter must commit and return one level up"
    assert r.state.spec.entries[entry_id].label == "Renamed"
    r.feed("<esc>")
    assert r.state.screen is Screen.REVIEW
    assert any("Renamed" in line for line in r.frame(92, 12).plain()), (
        "the rename must be visible on screen, not just in the model")

    # Rename again, but back out of GROUP_LABEL itself this time.
    r.feed("<enter><enter>")
    assert r.state.screen is Screen.GROUP_LABEL
    r.feed("<esc>")
    assert r.state.screen is Screen.ENTRY_DETAIL, "back from GROUP_LABEL goes one level up, not to REVIEW"
    assert r.state.spec.entries[entry_id].label == "Renamed", "backing out must not change the label"
    print("OK: renaming drills two levels deep, commits, and Back unwinds one level at a time.")


def test_subplot_place_shows_the_pending_name_in_an_occupied_box(tmp: Path) -> None:
    """Regression: the pending trace's name only appeared while landing in
    an EMPTY subplot; a box that already had entries showed nothing to
    indicate a new trace was being considered for it at all."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")           # one entry already in sp1
    r.feed("<enter><enter><enter>")                  # a 2nd dataset -> SUBPLOT_PLACE
    assert r.state.screen is Screen.SUBPLOT_PLACE
    pending_label = r.state.placement.label

    canvas = r.frame(70, 12)
    plain = canvas.plain()
    assert any(pending_label in line for line in plain), (
        "the pending trace's name must show even though this box is not empty")

    marked = [s for line in canvas.lines for s in line if pending_label in s.text]
    assert marked and all(s.bold for s in marked), "it must be visually distinct (bold)"
    assert any("[" in s.text and "]" in s.text for s in marked), (
        "and bracketed, per the fallback the user asked for")
    print("OK: the pending trace's name shows, bold and bracketed, even in an occupied subplot.")


def test_subplot_place_also_shows_a_relocation_in_progress(tmp: Path) -> None:
    """The same fix, for the other payload SUBPLOT_PLACE/LEGEND_PLACE can
    carry: a "change grouping"/"legend order" relocation. `_legend_rows`
    reads `state.placement or state.placement` -- catch a regression where
    someone edits one path and not the other."""
    r, group_id = _grouped_pair(tmp)
    r.feed("<enter><down><down><down><enter>")   # -> members
    r.feed("<enter>")                             # pick one -> relocation begins
    assert r.state.screen is Screen.SUBPLOT_PLACE and r.state.placement is not None

    canvas = r.frame(90, 14)
    label = r.state.placement.label
    marked = [s for line in canvas.lines for s in line if label in s.text]
    assert marked, "a relocation's own label must show in the schematic too, not just a fresh add's"
    assert all(s.bold for s in marked) and any("[" in s.text for s in marked)
    print("OK: a relocation in progress gets the same bold+bracketed preview as a fresh add.")


def test_adjacent_groups_do_not_visually_merge() -> None:
    """A plain '|' per row was rejected: two groups back to back with no
    blank line between them would look like one bracket spanning both.
    Confirm the actual glyphs used give each group a distinct top and
    bottom cap rather than a continuous run of the same character.

    Built directly as a PlotSpec -- this is a rendering property, not a
    question about how the interactive flow reaches this state (that is
    covered by test_tui_worked_example and friends), and the exact key
    sequence to land two groups back to back is an incidental detail of
    the machine, not something this test should depend on.
    """
    from prowaps.plot.model import GroupEntry, MinMaxMeanFill
    from prowaps.plot.tui.machine import goto, initial_state
    from prowaps.plot.tui.render import render
    from prowaps.plot.tui.state import Screen as _Screen

    # A single subplot, two 2-member groups back to back, and a generous
    # height -- the point here is the glyphs, not whether they fit. Built
    # directly rather than via _demo_spec, which splits its height across
    # two subplots and would starve either group of room to render fully.
    spec = PlotSpec()
    sp1 = spec.first_subplot

    def add(label):
        s = _series(label, n=5, value=1.0)
        s.id = spec.new_id("s")
        spec.series[s.id] = s
        return s.id

    first_group = GroupEntry(id=spec.new_id("e"), label="first",
                             members=[add("a1"), add("a2")], representation=MinMaxMeanFill())
    second_group = GroupEntry(id=spec.new_id("e"), label="second",
                              members=[add("b1"), add("b2")], representation=MinMaxMeanFill())
    spec.add_entry(sp1, first_group)
    spec.add_entry(sp1, second_group)

    state = initial_state()
    state.spec = spec
    goto(state, _Screen.REVIEW)
    # Generous height: the point is the glyph choice, not whether it fits.
    canvas = render(state, 80, 24)

    # Read only the schematic (right of the " | " divider) so the left
    # pane's own, differently-positioned brackets cannot leak into this.
    schematic = ["".join(s.text for s in line).split(" | ", 1)[-1] for line in canvas.lines]
    sequence = [ch for line in schematic for ch in line if ch in "┌│└"]
    assert sequence == ["┌", "│", "└", "┌", "│", "└"], sequence
    # The failure mode this guards against: a plain "|" for every member row
    # of both groups would render as an indistinguishable run, e.g.
    # ["│","│","│","│"] with no way to tell where one group ends and the
    # next begins. Distinct caps make that impossible by construction.
    rows = sequence
    tops = [i for i, g in enumerate(rows) if g == "┌"]
    bottoms = [i for i, g in enumerate(rows) if g == "└"]
    assert all(t < b for t, b in zip(tops, bottoms)), (
        "each group's bracket must open before it closes, in order")
    print("OK: two adjacent groups get distinct top/bottom caps, never one continuous run.")


# ----------------------------------------------------------------------
# The review redesign: drill-down properties, relocation, continuous colour
# ----------------------------------------------------------------------
def _grouped_pair(tmp: Path):
    """Two replicates in sp1, already folded into one min/max/mean+fill
    group -- the common starting point for the drill-down tests below."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><up><enter><enter><down><down><enter>")
    r.feed("d")
    assert r.state.screen is Screen.REVIEW
    entry_id = next(iter(r.state.spec.subplots["sp1"].legend.entries))
    return r, entry_id


def test_drill_down_screens_keep_the_entry_highlighted(tmp: Path) -> None:
    """Drilling into an entry's properties must leave that entry visibly
    marked in the schematic the whole time -- ENTRY_DETAIL and every screen
    it opens (colour palette/pick, members, legend order), not just while
    sitting on REVIEW's own list. Regression: editing used to leave nothing
    on screen showing what was actually being edited."""
    r, group_id = _grouped_pair(tmp)
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")

    def bold_member_found() -> bool:
        canvas = r.frame(120, 20)
        return any(s.bold for line in canvas.lines for s in line if s.text == "1qys_sim_2ns_1")

    r.feed("<enter>")
    assert r.state.screen is Screen.ENTRY_DETAIL and bold_member_found()

    r.feed("<down><enter>")   # -> colour -> COLOUR_PALETTE_LIST
    assert r.state.screen is Screen.COLOUR_PALETTE_LIST and bold_member_found()

    r.feed("<enter>")         # -> a palette's swatches -> COLOUR_PICK
    assert r.state.screen is Screen.COLOUR_PICK and bold_member_found()

    r.feed("<esc><esc>")      # back to ENTRY_DETAIL -- cursor resets to "name"
    r.feed("<down><down><down><enter>")   # name -> colour -> representation -> members
    assert r.state.screen is Screen.MEMBER_LIST and bold_member_found()

    r.feed("<esc>")           # back to ENTRY_DETAIL -- cursor resets to "name" again
    r.feed("<down><down><down><down><enter>")   # -> ... -> legend order
    assert r.state.screen is Screen.LEGEND_ORDER_CHOICE and bold_member_found()
    print("OK: every drill-down screen keeps the entry it is editing visibly highlighted.")


def test_entry_detail_lists_the_right_properties(tmp: Path) -> None:
    """A group gets name/colour/representation/members/legend order; a plain
    trace gets name/colour/legend order -- no "members" or "representation"
    for something that cannot have either."""
    r, group_id = _grouped_pair(tmp)
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter>")
    props = [row.key.split(":", 1)[1] for row in r.state.rows if row.key.startswith("prop:")]
    assert props == ["name", "colour", "representation", "members", "legend_order"]

    r.feed("<esc>")           # -> REVIEW
    r.feed("a")               # -> SOURCE_BROWSER: add a 3rd, standalone dataset
    r.feed("<enter><enter><enter><enter>")    # nc, dat, label, place-in-sp1 -> STRIDE_MATCH
    r.feed("<enter><enter>")                  # match stride -> LEGEND_PLACE; commit at the bottom gap
    r.feed("d")               # a fresh add returns to the hub, not REVIEW -- go back
    single_id = r.state.spec.subplots["sp1"].legend.entries[-1]
    assert not r.state.spec.entries[single_id].is_group
    r.state.cursor = next(i for i, row in enumerate(r.state.rows)
                          if row.key.startswith("entry:") and row.payload == single_id)
    r.feed("<enter>")
    props = [row.key.split(":", 1)[1] for row in r.state.rows if row.key.startswith("prop:")]
    assert props == ["name", "colour", "legend_order"], "a single trace has no group-only properties"
    print("OK: ENTRY_DETAIL offers exactly the properties an entry actually has.")


def test_colour_picker_discrete_and_continuous(tmp: Path) -> None:
    """A discrete pick sets an explicit override; a continuous palette on a
    group offers an extra "use this gradient" action a discrete one does
    not, and picking it stores the palette choice, not one sampled colour --
    see model.ColourSlot.continuous_palette and PlotSpec.colour_of/
    group_member_colours for why that distinction has to survive at all."""
    r, group_id = _grouped_pair(tmp)
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter>")                     # -> ENTRY_DETAIL, cursor on "name"
    r.feed("<down><enter>")               # -> "colour" -> COLOUR_PALETTE_LIST

    assert [row.key for row in r.state.rows if row.key.startswith("pal:")] == \
        ["pal:crayons", "pal:rainbow", "pal:heat"]
    r.feed("<enter>")                     # crayons (discrete): no "gradient" action
    assert not any(row.key == "gradient" for row in r.state.rows)
    r.feed("<enter>")                     # pick its first colour
    slot = r.state.spec.subplots["sp1"].legend.colours[0]
    assert slot.override == palette.CRAYONS.colours[0] and slot.continuous_palette is None
    assert r.state.screen is Screen.ENTRY_DETAIL

    r.feed("<down><enter>")               # colour -> COLOUR_PALETTE_LIST again
    r.feed("<down><down><enter>")         # heat (continuous): "gradient" IS offered
    assert r.state.rows[1].key == "gradient"
    r.feed("<enter>")
    slot = r.state.spec.subplots["sp1"].legend.colours[0]
    assert slot.continuous_palette == "heat" and slot.override is None
    assert r.state.spec.colour_of("sp1", 0) == palette.sample(palette.HEAT, 1)[0]

    r.feed("<esc>")
    assert r.state.screen is Screen.REVIEW, "Esc from COLOUR_PALETTE_LIST/PICK unwinds to ENTRY_DETAIL, then REVIEW"
    print("OK: the colour picker offers a gradient only where one makes sense, and stores it distinctly.")


def test_member_colour_and_mean_colour_editable_from_member_list(tmp: Path) -> None:
    """"c" on a member row overrides just that member's own colour;
    ENTRY_DETAIL's "mean colour" property (show_all_plus_mean only)
    overrides the mean line's; "auto" clears a member override back to the
    algorithmic default. min/max/mean groups get neither -- they never draw
    a member's own colour, so there is nothing for either to change."""
    r, group_id = _grouped_pair(tmp)
    spec = r.state.spec
    entry = spec.entries[group_id]
    entry.representation = ShowAllPlusMean()
    m0, m1 = entry.members
    default_colours = spec.group_member_colours("sp1", group_id)

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter>")
    assert [row.key for row in r.state.rows] == \
        ["h", "prop:name", "prop:colour", "prop:representation", "prop:mean_colour",
         "prop:members", "prop:legend_order"], "mean colour only appears for show_all_plus_mean"

    r.feed("<down><down><down><down><enter>")  # name->colour->representation->mean_colour->members
    assert r.state.screen is Screen.MEMBER_LIST
    assert [row.swatch for row in r.state.rows if row.key.startswith("member:")] == default_colours

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == f"member:{m0}")
    r.feed("c")
    assert r.state.screen is Screen.COLOUR_PALETTE_LIST and r.state.colour_target_member == m0
    r.feed("<enter><down><enter>")  # crayons, its 2nd colour
    assert r.state.screen is Screen.MEMBER_LIST, "a member colour edit returns to MEMBER_LIST, not ENTRY_DETAIL"
    picked = entry.member_colours[m0]
    assert picked == palette.CRAYONS.colours[1]
    assert spec.group_member_colours("sp1", group_id) == [picked, default_colours[1]]

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == f"member:{m0}")
    r.feed("c")
    assert r.state.rows[1].key == "auto", "an existing override offers a way back to the default"
    r.feed("<enter>")
    assert m0 not in entry.member_colours
    assert spec.group_member_colours("sp1", group_id) == default_colours

    r.feed("<esc><down><down><down><enter>")  # back to ENTRY_DETAIL, down to "mean colour"
    assert r.state.screen is Screen.COLOUR_PALETTE_LIST and r.state.colour_target_mean
    assert not any(row.key == "gradient" for row in r.state.rows), "no gradient action for a single colour target"
    r.feed("<enter><enter>")  # crayons, its 1st colour
    assert r.state.screen is Screen.ENTRY_DETAIL, "a mean colour edit returns to ENTRY_DETAIL"
    assert entry.representation.mean_colour == palette.CRAYONS.colours[0]

    entry.representation = MinMaxMeanFill()
    r.feed("<esc>")  # back to REVIEW
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter>")
    assert not any(row.key == "prop:mean_colour" for row in r.state.rows)
    r.feed("<down><down><down><enter>")  # name->colour->representation->members (no mean_colour now)
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key.startswith("member:"))
    r.feed("c")
    assert r.state.screen is Screen.MEMBER_LIST, "min/max/mean never draws a member's own colour -- 'c' does nothing"
    print("OK: individual member colours and a show_all_plus_mean's own mean colour are editable in review.")


def test_change_grouping_relocates_one_member_and_auto_demotes(tmp: Path) -> None:
    """"Members" -> enter on one -> "change grouping": pulls that single
    series out and re-places it via the ordinary subplot+ladder flow. Left
    with one member, the origin group is not a group any more."""
    r, group_id = _grouped_pair(tmp)
    members_before = list(r.state.spec.entries[group_id].members)
    assert len(members_before) == 2

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><down><enter>")   # -> ENTRY_DETAIL -> members -> MEMBER_LIST
    assert r.state.screen is Screen.MEMBER_LIST
    assert [row.payload for row in r.state.rows if row.key.startswith("member:")] == members_before

    r.feed("<enter>")   # pick the first member -> begins relocation
    assert r.state.screen is Screen.SUBPLOT_PLACE
    assert r.state.placement is not None and r.state.placement.series_ids == [members_before[0]]
    assert r.state.placement.colour_follows is False, "restructuring never asks about colour"
    assert isinstance(r.state.spec.entries[group_id], SeriesEntry), (
        "one member left behind is not a group any more")
    assert r.state.spec.entries[group_id].series == members_before[1]

    r.feed("<down>")    # grow a new subplot for the relocated member
    r.feed("<enter>")   # commit (lands alone -> straight in, no ladder needed)
    assert r.state.screen is Screen.REVIEW
    assert r.state.placement is None
    new_sid = next(sid for sid in r.state.spec.subplot_ids()
                   if any(r.state.spec.entries[e].series == members_before[0]
                          for e in r.state.spec.subplots[sid].legend.entries
                          if not r.state.spec.entries[e].is_group))
    assert new_sid != "sp1"
    print("OK: change grouping relocates one member and demotes a one-member group.")


def test_change_grouping_can_be_backed_out(tmp: Path) -> None:
    """Esc from SUBPLOT_PLACE mid-relocation must restore the origin --
    same placement-transaction snapshot the add-a-trace flow already uses."""
    r, group_id = _grouped_pair(tmp)
    members_before = list(r.state.spec.entries[group_id].members)

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><down><enter><enter>")
    assert r.state.screen is Screen.SUBPLOT_PLACE
    r.feed("<esc>")
    assert r.state.screen is Screen.MEMBER_LIST, "back returns to where the relocation started"
    assert r.state.placement is None
    assert r.state.spec.entries[group_id].members == members_before, "the origin group must be restored exactly"
    print("OK: backing out of change grouping restores the origin group untouched.")


def test_legend_order_colour_follows_or_not(tmp: Path) -> None:
    """"legend order" relocates a whole entry to a *different* subplot.
    "keep colour" and "leave colour" are deliberately the same thing there
    -- "leave colour" only has a distinct meaning within the same subplot
    (Legend.move_entry's position-pinning, see
    test_legend_order_leave_colour_same_subplot_pins_to_position);
    manufacturing some other colour for a cross-subplot move was tried and
    rejected as needless complexity, so both simply keep what it had."""
    def relocate(colour_follows_row: str) -> str:
        r = _runner(tmp)
        r.feed("<enter><enter><enter><enter>")
        r.feed("<enter><enter><enter><enter><enter><enter>")  # 2nd, standalone
        r.feed("d")
        e2 = r.state.spec.subplots["sp1"].legend.entries[1]
        original = r.state.spec.colour_of("sp1", 1)
        assert original != r.state.spec.colour_of("sp1", 0), "the two colours must actually differ"

        r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:1")
        r.feed("<enter><down><down><enter>")   # -> ENTRY_DETAIL -> legend_order -> LEGEND_ORDER_CHOICE
        assert r.state.screen is Screen.LEGEND_ORDER_CHOICE
        r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == colour_follows_row)
        r.feed("<enter>")
        assert r.state.screen is Screen.LEGEND_PLACE, "sp1 still has one entry left -- straight to its own ladder"
        assert e2 not in r.state.spec.subplots["sp1"].legend.entries, "extracted from the origin immediately"

        r.feed("<back>")         # step up to choose a different subplot
        assert r.state.screen is Screen.SUBPLOT_PLACE
        r.feed("<down><enter>")  # grow a new subplot, commit into it (empty -> direct)
        new_sid = next(sid for sid in r.state.spec.subplot_ids() if e2 in r.state.spec.subplots[sid].legend.entries)
        position = r.state.spec.subplots[new_sid].legend.index_of(e2)
        return r.state.spec.colour_of(new_sid, position), original

    with_colour, original = relocate("with_colour")
    without_colour, _ = relocate("without_colour")
    assert with_colour == original, "colour_follows=True must keep the exact original colour"
    assert without_colour == original, "leaving colour into a DIFFERENT subplot still just keeps it"
    print("OK: legend order's colour choice is the same, simple thing across subplots -- keep what it had.")


def test_legend_order_can_relocate_a_whole_group(tmp: Path) -> None:
    """legend order on a GROUP entry moves every member together as one
    unit -- reusing the popped GroupEntry object itself (same id, same
    representation), not rebuilding it as loose singles."""
    r, group_id = _grouped_pair(tmp)
    members_before = list(r.state.spec.entries[group_id].members)
    rep_before = r.state.spec.entries[group_id].representation

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><down><down><enter>")  # group: legend_order is the 5th property
    assert r.state.screen is Screen.LEGEND_ORDER_CHOICE
    r.feed("<enter>")   # with_colour (first row)
    assert r.state.placement.entry is not None and r.state.placement.entry.id == group_id
    assert r.state.placement.series_ids == members_before

    r.feed("<down><enter>")  # relocate the whole group to a new subplot
    new_sid = next(sid for sid in r.state.spec.subplot_ids() if group_id in r.state.spec.subplots[sid].legend.entries)
    assert new_sid != "sp1"
    moved = r.state.spec.entries[group_id]
    assert moved.is_group and moved.members == members_before, "all members travel together"
    assert moved.representation == rep_before, "the group keeps its own representation, not a fresh default"
    print("OK: legend order relocates a whole group as one unit, identity intact.")


def _three_stacked_subplots_one_trace_each(tmp: Path):
    """sp1/sp2/sp4 stacked, exactly one standalone trace in each -- the
    setup the "emptying the middle subplot" tests below share."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")             # sp1: 1st trace
    r.feed("<enter><enter><enter>")                    # 2nd: nc, dat, label -> SUBPLOT_PLACE
    r.feed("<down><enter><enter>")                     # grow sp2 below, place, commit (empty -> direct)
    r.feed("<enter><enter><enter>")                    # 3rd: nc, dat, label -> SUBPLOT_PLACE
    r.feed("<down><down><enter><enter>")               # grow a 3rd subplot below sp2, place, commit
    r.feed("d")
    subplot_ids = r.state.spec.subplot_ids()
    assert len(subplot_ids) == 3
    return r, subplot_ids[1]


def test_emptying_a_flanked_subplot_warns_and_can_be_recovered(tmp: Path) -> None:
    """Taking the only trace out of a subplot flanked by others (via legend
    order) must not silently delete that subplot the moment the cursor
    wanders elsewhere -- it stays, with a warning, until the user actually
    confirms the trace lands somewhere else. Moving the cursor back onto
    it clears the warning; committing there instead of elsewhere leaves it
    fully intact."""
    r, middle_sid = _three_stacked_subplots_one_trace_each(tmp)
    middle_entry = r.state.spec.subplots[middle_sid].legend.entries[0]

    r.state.cursor = next(i for i, row in enumerate(r.state.rows)
                          if row.key.startswith("entry:") and row.payload == middle_entry)
    r.feed("<enter><down><down><enter>")  # name -> colour -> legend_order
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "with_colour")
    r.feed("<enter>")
    assert middle_sid in r.state.spec.subplot_ids(), "the origin must not vanish the instant it empties"
    assert r.state.message == "", "sitting on its own origin is not yet a risk of losing anything"

    r.feed("<up>")
    assert middle_sid in r.state.spec.subplot_ids(), "must still survive once the cursor wanders off"
    assert "Warning" in r.state.message and "empty" in r.state.message

    r.feed("<down>")  # back onto the origin
    assert r.state.message == "", "moving back onto it clears the warning"

    r.feed("<up>")  # away again, then actually commit elsewhere
    r.feed("<enter>")   # sp1 has another entry -- lands in its ladder, not a direct commit
    r.feed("<enter>")   # confirm the ladder placement
    assert middle_sid not in r.state.spec.subplot_ids(), \
        "confirming the placement elsewhere is what finally loses the now-empty subplot"
    print("OK: a flanked subplot emptied by legend order survives with a warning until actually confirmed elsewhere.")


def test_moving_the_trace_back_into_its_own_subplot_keeps_it(tmp: Path) -> None:
    """The other half of the same story: if the user changes their mind
    and commits the trace back into the subplot it came from, that
    subplot must come through with its trace restored, not pruned."""
    r, middle_sid = _three_stacked_subplots_one_trace_each(tmp)
    middle_entry = r.state.spec.subplots[middle_sid].legend.entries[0]

    r.state.cursor = next(i for i, row in enumerate(r.state.rows)
                          if row.key.startswith("entry:") and row.payload == middle_entry)
    r.feed("<enter><down><down><enter>")
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "with_colour")
    r.feed("<enter>")
    r.feed("<up><down>")  # wander away, then back onto the origin
    r.feed("<enter>")     # commit -- straight back into it (was empty -> direct)
    assert r.state.screen is Screen.REVIEW
    assert middle_sid in r.state.spec.subplot_ids()
    assert r.state.spec.subplots[middle_sid].legend.entries == [middle_entry]
    print("OK: committing the trace back into its own subplot keeps that subplot, trace and all.")


def test_legend_order_row_labels_are_short(tmp: Path) -> None:
    """The with/without-colour options must actually fit on screen -- the
    original prose ("take its current colour with it, wherever it goes")
    did not. Detail text can be longer; the label itself must stay short."""
    r, group_id = _grouped_pair(tmp)
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><down><down><enter>")
    assert r.state.screen is Screen.LEGEND_ORDER_CHOICE
    labels = [row.label for row in r.state.rows if row.key in ("with_colour", "without_colour")]
    assert labels and all(len(label) <= 20 for label in labels), labels
    print("OK: the legend-order choice's own labels are short enough to actually fit.")


def test_legend_order_starts_in_its_own_subplot_reordering_in_place(tmp: Path) -> None:
    """Enter on "legend order" must land back exactly where the entry
    already was -- up/down from there reorders within that same subplot;
    backspace is what steps up to choose a different one. No visible
    reordering happens until the user actually moves something."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><enter>")  # 2nd, standalone
    r.feed("d")
    before = list(r.state.spec.subplots["sp1"].legend.entries)

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><enter>")            # -> ENTRY_DETAIL -> LEGEND_ORDER_CHOICE
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "with_colour")
    r.feed("<enter>")
    assert r.state.screen is Screen.LEGEND_PLACE, "straight to its own subplot's ladder, not SUBPLOT_PLACE first"
    r.feed("<enter>")                               # commit with no movement at all
    assert list(r.state.spec.subplots["sp1"].legend.entries) == before, \
        "pressing enter immediately must reproduce the original order exactly"

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><enter><enter>")     # legend order, with_colour
    assert r.state.screen is Screen.LEGEND_PLACE
    r.feed("<back>")
    assert r.state.screen is Screen.SUBPLOT_PLACE, "backspace is what steps up to pick a different subplot"
    print("OK: legend order starts already in its own subplot; backspace is the only way out of it.")


def test_legend_place_previews_the_colour_it_will_actually_commit() -> None:
    """The schematic's swatch on the "<- here" row must show, live, exactly
    the colour a commit at that ladder position would produce -- checked at
    every gap along a same-subplot "leave colour" reorder, since that is
    the one case where the naive answer (the slot _commit inserts into) and
    the true answer (where the moving entry actually ends up) differ.

    Each gap is its own fresh run (rather than probing and undoing one live
    session) so the preview and the commit it is being checked against are
    never contaminated by an earlier iteration's state."""
    import tempfile

    def preview_and_actual(gap: int) -> tuple[str, str]:
        with tempfile.TemporaryDirectory() as td:
            r = _runner(Path(td))
            r.feed("<enter><enter><enter><enter>")
            r.feed("<enter><enter><enter><enter><enter><enter>")  # 2nd, standalone
            r.feed("<enter><enter><enter><enter><enter><enter>")  # 3rd, standalone
            r.feed("d")
            spec = r.state.spec
            e1 = spec.subplots["sp1"].legend.entries[0]

            r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
            r.feed("<enter><down><down><enter>")
            r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "without_colour")
            r.feed("<enter>")
            r.feed("<down>" * (gap * 2))  # gaps sit at even ladder slots; odd slots are "onto"
            canvas = r.frame(90, 14)
            previewed = next(s.colour for line in canvas.lines for s in line
                              if "<- here" in "".join(x.text for x in line) and "██" in s.text)
            r.feed("<enter>")
            actual = spec.colour_of("sp1", spec.subplots["sp1"].legend.index_of(e1))
            return previewed, actual

    for gap in (0, 1, 2):  # the 3 gaps once e1 is pulled out of a 3-entry legend
        previewed, actual = preview_and_actual(gap)
        assert previewed == actual, (gap, previewed, actual)
    print("OK: LEGEND_PLACE's swatch preview always matches what committing right now would actually produce.")


def test_legend_place_preview_updates_stationary_rows_too() -> None:
    """A same-subplot "leave colour" reorder pins colours to array
    position (Legend.move_entry's own contract), so an entry the mover
    passes on its way legitimately ends up showing a colour it did not
    have a moment ago -- that must be visible live, on every row, not just
    revealed once the move commits."""
    import tempfile

    def preview_and_actual(gap: int) -> tuple[dict, dict]:
        with tempfile.TemporaryDirectory() as td:
            r = _runner(Path(td))
            r.feed("<enter><enter><enter><enter>")
            r.feed("<enter><enter><enter><enter><enter><enter>")  # 2nd, standalone
            r.feed("<enter><enter><enter><enter><enter><enter>")  # 3rd, standalone
            r.feed("d")
            spec = r.state.spec
            e1, e2, e3 = spec.subplots["sp1"].legend.entries

            r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
            r.feed("<enter><down><down><enter>")
            r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "without_colour")
            r.feed("<enter>")
            r.feed("<down>" * (gap * 2))
            canvas = r.frame(90, 14)
            previewed = {}
            for line in canvas.lines:
                text = "".join(x.text for x in line)
                for label in ("1qys_sim_2ns_1", "1qys_sim_2ns_2", "1qys_sim_2ns_3"):
                    if label in text:
                        previewed[label] = next(s.colour for s in line if "██" in s.text)

            r.feed("<enter>")
            actual = {
                spec.series[spec.entries[eid].series].label: spec.colour_of("sp1", pos)
                for pos, eid in enumerate(spec.subplots["sp1"].legend.entries)
            }
            return previewed, actual

    for gap in (0, 1, 2):
        previewed, actual = preview_and_actual(gap)
        assert previewed == actual, (gap, previewed, actual)
    print("OK: every row's swatch in the schematic updates live, not just the one being moved.")


def test_legend_order_leave_colour_same_subplot_pins_to_position(tmp: Path) -> None:
    """"Leave colour" reordering *within the same subplot* is exactly
    Legend.move_entry: colours stay fixed to their array position and only
    the traces occupying each position change -- so a neighbour an entry
    passes on its way down legitimately ends up showing a colour it did not
    have before, because the POSITION kept its own colour and the neighbour
    is simply the one now sitting there."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><enter>")  # 2nd, standalone
    r.feed("<enter><enter><enter><enter><enter><enter>")  # 3rd, standalone
    r.feed("d")
    spec = r.state.spec
    e1, e2, e3 = spec.subplots["sp1"].legend.entries
    before = [spec.colour_of("sp1", i) for i in range(3)]

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:0")
    r.feed("<enter><down><down><enter>")     # a single trace: name -> colour -> legend_order
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "without_colour")
    r.feed("<enter>")
    assert r.state.placement.ladder_slot == 0, "starts at its own old gap"
    r.feed("<down><down><down><down>")       # walk all the way to the bottom, same subplot
    r.feed("<enter>")

    assert spec.subplots["sp1"].legend.entries == [e2, e3, e1], "e1 landed at the very bottom"
    after = [spec.colour_of("sp1", i) for i in range(3)]
    assert after == before, "positions 0/1/2 show exactly the same colours as before -- untouched by the reorder"
    print("OK: leave-colour reordering within one subplot pins colours to positions, Legend.move_entry-style.")


def test_legend_order_leave_colour_cross_subplot_preserves_the_origin(tmp: Path) -> None:
    """"Leave colour" *to a different subplot*: every entry left behind
    keeps its own historical colour untouched (a raw removal, not a
    reindex), and the moved entry simply keeps its own colour too -- "leave
    colour" only means something different from "keep colour" within the
    same subplot; manufacturing some other colour for a cross-subplot move
    was tried and rejected as needless complexity."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter><enter><enter><enter>")  # 2nd, standalone
    r.feed("<enter><enter><enter><enter><enter><enter>")  # 3rd, standalone
    r.feed("d")
    spec = r.state.spec
    e1, e2, e3 = spec.subplots["sp1"].legend.entries
    e2_colour_before = spec.colour_of("sp1", 1)

    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "entry:sp1:1")
    r.feed("<enter><down><down><enter>")
    r.state.cursor = next(i for i, row in enumerate(r.state.rows) if row.key == "without_colour")
    r.feed("<enter>")
    mid = [spec.colour_of("sp1", i) for i in range(2)]  # e1, e3's own colours, right after extraction

    r.feed("<back>")          # step up to choose a different subplot
    assert r.state.screen is Screen.SUBPLOT_PLACE
    r.feed("<down><enter>")   # grow a new, empty subplot and commit into it

    assert [spec.colour_of("sp1", i) for i in range(2)] == mid, \
        "e1 and e3 must keep exactly the colours they had while e2 was still there"
    new_sid = next(sid for sid in spec.subplot_ids() if e2 in spec.subplots[sid].legend.entries)
    assert new_sid != "sp1"
    e2_colour_after = spec.colour_of(new_sid, 0)
    assert e2_colour_after == e2_colour_before, "moving to a different subplot still just keeps its own colour"
    print("OK: leave-colour across subplots preserves the origin exactly and keeps the mover's own colour too.")


def test_subplot_place_defaults_to_wherever_data_was_last_added(tmp: Path) -> None:
    """SUBPLOT_PLACE starts the cursor on whichever subplot the previous
    add actually landed in, not always the first one -- the next dataset is
    most often meant to join what was just added."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")   # 1st add: only one subplot exists, no decision to make
    assert r.state.spec.subplot_ids() == ["sp1"] and r.state.last_added_subplot == "sp1"

    r.feed("<enter><enter><enter>")          # 2nd: nc, dat, label -> SUBPLOT_PLACE
    assert r.state.screen is Screen.SUBPLOT_PLACE and r.state.placement.subplot == "sp1"
    r.feed("<down>")                         # grow a 2nd subplot
    r.feed("<enter><enter>")                 # place in sp2 (empty -> commits directly), match/commit
    assert r.state.spec.subplot_ids() == ["sp1", "sp2"] and r.state.last_added_subplot == "sp2"

    r.feed("<enter><enter><enter>")          # 3rd: nc, dat, label -> SUBPLOT_PLACE again
    assert r.state.screen is Screen.SUBPLOT_PLACE
    assert r.state.placement.subplot == "sp2", "must start on sp2, the one just added to -- not sp1, the first"
    print("OK: SUBPLOT_PLACE's cursor starts on the subplot data was most recently added to.")


def test_subplot_display_names_never_show_a_gap(tmp: Path) -> None:
    """Regression: SubplotIds ("sp1", "sp8", ...) are a monotonic counter,
    deliberately never reused -- but that must never leak into what a
    person sees. Grow, back out, grow again, and the *displayed* names stay
    "Subplot 1/2/3", even though the underlying ids skip."""
    r = _runner(tmp)
    r.feed("<enter><enter><enter><enter>")
    r.feed("<enter><enter><enter>")
    assert r.state.screen is Screen.SUBPLOT_PLACE
    r.feed("<down>")             # grow sp2
    r.feed("<up>")               # back out -- sp2 is GC'd, but the counter does not reset
    r.feed("<down>")             # grow again -- a fresh, HIGHER-numbered id
    r.feed("<enter><enter>")     # place and finish
    r.feed("<enter><enter><enter>")
    r.feed("<right><enter><enter>")  # a 3rd subplot
    r.feed("d")

    ids = r.state.spec.subplot_ids()
    assert len(ids) == 3 and len(set(ids)) == 3
    names = [render_module.subplot_display_name(r.state.spec, sid) for sid in
             sorted(ids, key=lambda s: (G.to_grid(r.state.spec.layout).cells[s].row,
                                        G.to_grid(r.state.spec.layout).cells[s].col))]
    assert names == ["Subplot 1", "Subplot 2", "Subplot 3"], names
    print(f"OK: display names are always Subplot 1/2/3 in reading order, regardless of the underlying ids {ids}.")


def test_plot_builder_browses_persisted_analyses_by_simulation(tmp: Path) -> None:
    from conftest import populated_experiment
    from prowaps.experiment import catalogue_from_experiment, plot_builder

    experiment, _, _ = populated_experiment(tmp / "with spaces", repeats=2)
    experiment.extend(subjects={"protein": [1]}, ns=0.1)
    experiment.rmsd()
    experiment.distance(sele_list=["@1", "@2"])
    experiment.dihedral(sele_list=["@1", "@2", "@3", "@4"], angle_type="radians")

    cat = catalogue_from_experiment(experiment.layout.root)
    first, second = cat.systems[0].visible()
    assert [nc.path.parent.name for nc in (first, second)] == ["sim01", "sim02"]
    for nc in (first, second):
        assert [dat.kind for dat in nc.dats] == ["dihedral", "distance", "rmsd"]
        assert nc.dats[-1].params["ref"] == "prod.nc:1"
        for dat in nc.dats:
            assert dat.inputs_nc[0].path == str(nc.path)
            assert dat.inputs_nc[0].present
    assert Path(first.dats[0].inputs_nc[1].path).name == "ext1.nc"
    assert len(second.dats[0].inputs_nc) == 1

    fig = plot_builder(
        experiment,
        keys="<enter><enter><enter><enter>"  # sim01 dihedral
             "<enter><down><enter><enter>"  # sim02 distance
             "<down><enter><enter>"         # place in a new subplot
             "dgmeasurements<enter>",
    )
    assert fig is not None
    assert [trace.yaxis for trace in fig.data] == ["y", "y2"]
    assert fig.layout.yaxis.title.text == "Dihedral (radians)"
    assert fig.layout.yaxis2.title.text == "Distance (Å)"


def test_tui_agnostic_door_needs_no_experiment(tmp: Path) -> None:
    """Bare .dat files, no log, no layout -- the interface still works."""
    from prowaps.plot.tui.run import build_plot

    loose = tmp / "loose"
    loose.mkdir()
    for name in ("alpha", "beta"):
        (loose / f"{name}.dat").write_text(
            "#Frame      rmsd_calc\n" + "".join(f"{i:8d} {i * 0.01:14.4f}\n" for i in range(1, 51)))

    fig = build_plot(
        ns_per_frame=0.02, out_dir=tmp / "loose_plots",
        keys=f"<enter>{loose}<enter>"        # browse -> type the path
             "<enter><enter><enter><enter>"  # 1st series
             # 2nd: same .nc holder, so step down past the .dat already added
             "<enter><down><enter><enter><enter><enter><enter>"
             "dgloose<enter>",
    )
    assert fig is not None and len(fig.data) == 2
    assert (tmp / "loose_plots" / "loose.plotdata").exists()

    try:
        build_plot(keys="")
    except PlotError as exc:
        assert "ns_per_frame is required" in str(exc)
    else:
        raise AssertionError("with no experiment to read sampling rates from, this must raise")
    print("OK: any pile of .dat files plots, with ns_per_frame supplied by hand.")


if __name__ == "__main__":
    test_grid_reachable_shapes()
    test_grid_neighbour_matches_the_figure_edge()
    test_grid_reverse_arrow_restores_the_tree()
    test_grid_limits_and_errors()
    test_grid_json_round_trip()
    test_palette_never_clips_and_never_runs_out()
    test_crayons_is_the_default_palette_and_rainbow_stays_available()
    test_continuous_palette_sampling()
    test_legend_colour_coupling()
    test_stride_matching_matrix()
    test_addition_warnings()
    test_derive_stops_at_the_shortest_member()
    test_resolve_colours_and_group_traces()
    test_show_all_graded_gives_every_member_its_own_legend_row()
    test_show_all_graded_defaults_to_a_real_gradient()
    test_show_all_graded_shades_one_colour_when_explicitly_picked()
    test_show_all_graded_continuous_anchor_shades_the_topmost_colour()
    test_show_all_plus_mean_also_keeps_individual_legend_rows()
    test_show_all_plus_mean_gives_distinct_colours_and_a_neutral_mean()
    test_group_member_colours_can_be_overridden_individually()
    test_legend_place_previews_the_colour_it_will_actually_commit()
    test_legend_place_preview_updates_stationary_rows_too()
    test_continuous_palette_assigned_to_a_group()
    test_figure_axis_dedup_and_theme()
    test_side_by_side_subplots_link_the_y_axis_not_x()
    test_a_single_subplot_links_nothing()
    test_empty_plot_raises()
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        test_plotdata_round_trip(Path(td))
    with tempfile.TemporaryDirectory() as td:
        test_load_series_from_a_bare_dat(Path(td))
    test_adjacent_groups_do_not_visually_merge()
    for test in (test_tui_worked_example, test_tui_notebook_hands_back_a_live_handle,
                 test_tui_web_backend_serves_real_keystrokes,
                 test_web_quit_button_stops_the_session,
                 test_web_backend_survives_a_broken_handler,
                 test_render_never_overflows_its_width,
                 test_group_repr_screen_actually_renders_its_menu,
                 test_choosing_show_all_graded_defaults_the_slot_to_continuous,
                 test_group_repr_previews_colours_and_label_before_committing,
                 test_group_colour_is_the_mean_colour_for_show_all_plus_mean,
                 test_schematic_and_review_show_individual_member_colours,
                 test_review_shows_focus_and_colour_swatches,
                 test_entry_detail_rename_commits_and_back_returns_one_level,
                 test_subplot_place_shows_the_pending_name_in_an_occupied_box,
                 test_subplot_place_also_shows_a_relocation_in_progress,
                 test_tui_ladder_maps_ordering_and_grouping_to_one_axis,
                 test_tui_grow_is_reversible_by_the_opposite_arrow,
                 test_tui_backspace_is_delete_in_a_field_and_back_everywhere_else,
                 test_drill_down_screens_keep_the_entry_highlighted,
                 test_entry_detail_lists_the_right_properties,
                 test_colour_picker_discrete_and_continuous,
                 test_member_colour_and_mean_colour_editable_from_member_list,
                 test_change_grouping_relocates_one_member_and_auto_demotes,
                 test_change_grouping_can_be_backed_out,
                 test_legend_order_colour_follows_or_not,
                 test_legend_order_can_relocate_a_whole_group,
                 test_emptying_a_flanked_subplot_warns_and_can_be_recovered,
                 test_moving_the_trace_back_into_its_own_subplot_keeps_it,
                 test_legend_order_row_labels_are_short,
                 test_legend_order_starts_in_its_own_subplot_reordering_in_place,
                 test_legend_order_leave_colour_same_subplot_pins_to_position,
                 test_legend_order_leave_colour_cross_subplot_preserves_the_origin,
                 test_subplot_place_defaults_to_wherever_data_was_last_added,
                 test_subplot_display_names_never_show_a_gap,
                 test_tui_agnostic_door_needs_no_experiment):
        with tempfile.TemporaryDirectory() as td:
            test(Path(td))
    print("\nAll plot tests passed.")
