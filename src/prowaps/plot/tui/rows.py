"""Pure row construction for the plot-builder state machine."""

from __future__ import annotations

from typing import Callable, Sequence

from ..catalogue import CatalogueDat
from ..model import GROUP_REPR_LABELS, GroupEntry, MinMaxMeanFill, Series, ShowAllPlusMean, Variable
from ..palette import COLOUR_SCALES, PALETTES, get_palette
from ..pairing import MODE_LABELS, SLOTS, available_modes, cross_simulation, variables
from .mixed import draft_side, matching_drafts
from ..stride import match_stride
from .render import subplot_display_name
from .state import BuilderState, Row, Screen

def _rows_for(state: BuilderState, screen: Screen) -> list[Row]:
    builder = _ROWS.get(screen)
    return builder(state) if builder else []


def _experiment_rows(state: BuilderState) -> list[Row]:
    rows = [Row("h", "experiments found nearby", kind="header")]
    if not state.discovered:
        rows.append(Row("none", "(none found)", kind="note"))
    loaded = {str(p.root) for p in state.experiments}
    for path in state.discovered:
        rows.append(Row(
            f"open:{path}", str(path),
            detail="already loaded" if str(path) in loaded else "",
            kind="disabled" if str(path) in loaded else "item",
        ))
    rows.append(Row("browse", "type a path...", kind="action"))
    if state.experiments:
        rows.append(Row("continue", f"continue with {len(state.experiments)} experiment(s)", kind="action"))
    return rows


def _analysis_marker(state: BuilderState, dats: Sequence[CatalogueDat]) -> str:
    """``RMSD x2`` / ``RMSD, Dist x3`` -- what is already in the plot from here."""
    counts: dict[str, int] = {}
    for dat in dats:
        for column in dat.columns or ("",):
            if (str(dat.path), column) in state.added:
                counts[dat.kind.upper()] = counts.get(dat.kind.upper(), 0) + 1
    return ", ".join(k if v == 1 else f"{k} x{v}" for k, v in sorted(counts.items()))


def _browser_rows(state: BuilderState) -> list[Row]:
    """The hub.

    Order follows the described interface: the available trajectories first
    (so the cursor starts on one and Enter just works), then what is already
    in the plot, then the two standing actions.
    """
    rows: list[Row] = []
    in_plot: list[Row] = []

    for pi, experiment in enumerate(state.experiments):
        for system in experiment.systems:
            key = f"{pi}:{system.name}"
            show_all = key in state.show_all
            rows.append(Row(f"sys:{key}", f"{experiment.name} / {system.name}", kind="header"))
            listed = system.visible(show_all=show_all)
            if not listed:
                rows.append(Row("none", "(no trajectories recorded)", kind="note", indent=1))
            for ni, nc in enumerate(listed):
                marker = _analysis_marker(state, nc.dats)
                target = in_plot if marker else rows
                notes = []
                if nc.extension_count:
                    notes.append(f"+{nc.extension_count} extension(s)")
                if not nc.present:
                    notes.append("missing")
                if not nc.dats:
                    notes.append("no analyses")
                target.append(Row(
                    f"nc:{pi}:{system.name}:{ni}:{int(show_all)}",
                    nc.display_path or str(nc.path),
                    detail="  ".join(notes),
                    kind="item" if nc.dats else "disabled",
                    marker=marker, indent=1, payload=nc,
                ))
            rows.append(Row(
                f"showall:{key}",
                "hide extra .ncs" if show_all else "show all .ncs",
                kind="action", indent=1,
            ))

    if in_plot:
        rows.append(Row("h2", "already in plot", kind="header"))
        rows.extend(in_plot)

    rows.append(Row("load", "load new experiment", kind="action"))
    rows.append(Row("done", "done -- review the plot", kind="action"))
    return rows


def _dat_rows(state: BuilderState) -> list[Row]:
    nc = state.cursors.get("_nc")
    rows = [Row("h", f"analyses of {getattr(nc, 'display_path', '')}", kind="header")]
    for i, dat in enumerate(getattr(nc, "dats", ())):
        notes = [f"{dat.n_rows} rows"]
        if len(dat.inputs_nc) > 1:
            # Experiment.rmsd runs over prod.nc + every extension as one series,
            # so picking this under any one of them gives the whole trace.
            notes.append(f"+{len(dat.inputs_nc) - 1} more input(s)")
        if len(dat.columns) > 1:
            notes.append(f"{len(dat.columns)} columns")
        if not dat.exists:
            notes.append("DATA MISSING")
        if dat.stale:
            notes.append("may be stale")
        marker = "done" if any((str(dat.path), c) in state.added for c in dat.columns or ("",)) else ""
        rows.append(Row(
            f"dat:{i}", dat.describe(), detail="  ".join(notes),
            kind="item" if dat.exists else "disabled", marker=marker, indent=1, payload=dat,
        ))
    return rows


def _column_rows(state: BuilderState) -> list[Row]:
    p = state.placement
    rows = [Row("h", "which column(s)?", kind="header")]
    for column in (p.columns if p else []):
        rows.append(Row(f"col:{column}", column, kind="item", indent=1,
                        marker="x" if column in p.chosen else " "))
    rows.append(Row("accept", "add the selected column(s)", kind="action"))
    return rows


def _stride_match_rows(state: BuilderState) -> list[Row]:
    p = state.placement
    existing = _axis_series(state, p.subplot) if p else []
    verdict = match_stride(existing, p.dat.ns_per_frame) if p else None
    rows = [Row("h", "match the stride already on this axis?", kind="header")]
    if verdict is not None:
        rows.append(Row("v", verdict.reason, kind="note", indent=1))
        if verdict.ok and verdict.frames:
            rows.append(Row(
                f"take:{verdict.frames}",
                f"yes -- every {verdict.frames} frame(s) = {verdict.achieved_ns:g} ns",
                kind="action",
            ))
        for i, alt in enumerate(verdict.alternatives):
            if alt.frames:
                rows.append(Row(f"take:{alt.frames}", alt.label, kind="action"))
            else:
                rows.append(Row(f"alt:{i}", alt.label, kind="disabled", detail="not available yet"))
    rows.append(Row("choose", "no -- let me choose a stride", kind="action"))
    return rows


def _group_repr_rows(state: BuilderState) -> list[Row]:
    rows = [Row("h", "how should this group be drawn?", kind="header")]
    for name, label in GROUP_REPR_LABELS.items():
        rows.append(Row(f"rep:{name}", label, kind="item", indent=1))
    return rows


def _entry_detail_target(state: BuilderState) -> tuple[str, int] | None:
    """``(subplot_id, legend position)`` of the entry ``ENTRY_DETAIL`` and
    its sub-screens are drilled into, or ``None`` if it no longer exists
    (removed some other way while a sub-screen was open)."""
    entry_id = state.detail_entry
    if entry_id not in state.spec.entries:
        return None
    sid = state.spec.subplot_of(entry_id)
    return sid, state.spec.subplots[sid].legend.index_of(entry_id)


def _entry_detail_rows(state: BuilderState) -> list[Row]:
    target = _entry_detail_target(state)
    if target is None:
        return [Row("h", "(this entry no longer exists)", kind="header")]
    sid, position = target
    entry = state.spec.entries[state.detail_entry]
    colour = state.spec.colour_of(sid, position)

    rows = [Row("h", entry.label, kind="header",
                detail=f"{len(entry.members)} series" if entry.is_group else "single trace")]
    rows.append(Row("prop:name", "name", detail=entry.label, kind="item", indent=1))
    rows.append(Row("prop:colour", "colour", swatch=colour, kind="item", indent=1))
    rep = getattr(entry, "representation", None)
    if rep is not None:
        rows.append(Row("prop:representation", "representation",
                        detail=(MODE_LABELS[entry.pairing.mode] if entry.pairing else GROUP_REPR_LABELS[rep.kind]),
                        kind="item", indent=1))
        if isinstance(rep, ShowAllPlusMean):
            rows.append(Row("prop:mean_colour", "mean colour", swatch=rep.mean_colour,
                            kind="item", indent=1))
        rows.append(Row("prop:members", "members",
                        detail=f"{len(entry.members)} series", kind="item", indent=1))
    rows.append(Row("prop:legend_order", "legend order", kind="item", indent=1))
    subplot = state.spec.subplots[sid]
    if getattr(entry, "pairing", None) is None and subplot.geometry == "xy" and len(subplot.legend.entries) > 1:
        side = "right" if subplot.side(entry.id) else "left"
        rows.append(Row("axis:y_axis", "Y axis", detail=side, kind="action", indent=1))
        if subplot.right_entries:
            rows.append(Row("axis:swap_y", "Swap Y axes", kind="item", indent=1))
    if getattr(entry, "pairing", None):
        rows.extend([
            Row("prop:pair_style", "show all or show all + mean",
                detail="show all + mean" if isinstance(rep, ShowAllPlusMean) else "show all",
                kind="item", indent=1),
            Row("prop:pair_line", "connecting line", detail=entry.style.mode, kind="item", indent=1),
        ])
        if entry.pairing.mode.endswith("colour"):
            rows.append(Row("prop:pair_gradient", "Colour scale", detail=subplot.colour_scale, kind="item", indent=1))
    return rows


def _mixed_rows(state: BuilderState) -> list[Row]:
    edit = state.mixed_edit
    spec = state.spec
    target = spec.entries[edit.target]
    pending = state.placement
    if getattr(target, "pairing", None) and not edit.editing:
        incoming = pending.series
        rows = []
        if not edit.separate:
            for index in matching_drafts(spec, target, incoming):
                partner = spec.series[target.pairing.pairs[index].members[0]]
                rows.append(Row(f"join:{index}", f"Pair with {partner.label}"))
        rows.extend(
            Row("draft:second" if right else "draft:first",
                f"Start a pair with {SLOTS[target.pairing.mode][target.pairing.mapping.index(2 if right else 1)]}")
            for right in draft_side(target, incoming, spec)
        )
        if edit.requested_action:
            return [Row("confirm", "Confirm pairing across simulations")]
        return rows or [Row("none", "No compatible pair for these variables", kind="note")]
    members = target.members
    if not edit.first:
        return [Row(f"first:{sid}", spec.series[sid].label) for sid in members]
    first = spec.series[edit.first]
    if edit.editing:
        pair = target.pairing.complete_pair()
        if pair is None:
            return [Row("none", "Complete a pair before changing its representation", kind="note")]
        second = spec.series[pair.second]
    else:
        second = pending.series
    if state.screen is Screen.MIXED_GROUP:
        return [Row(f"mode:{mode}", MODE_LABELS[mode]) for mode in available_modes(first, second)]
    rows = [Row("heading", MODE_LABELS[edit.mode], kind="header")]
    if edit.mode:
        labels = variables(first, second)
        for index, slot in enumerate(SLOTS[edit.mode]):
            variable = labels[edit.mapping[index]]
            rows.append(Row(f"slot:{index}", slot, detail=variable.label or variable.quantity))
        if not edit.editing and cross_simulation(first, second) and not edit.confirmed:
            rows.append(Row("confirm", "Confirm pairing across simulations"))
        destination = spec.subplots[pending.subplot] if pending else None
        in_new = destination and (len(destination.legend.entries) > 1 or len(target.members) > 1)
        apply_label = "Apply" if edit.editing else "Create group in new subplot" if in_new else "Create group"
        rows.append(Row("apply", apply_label, kind="action"))
    return rows


def _member_list_rows(state: BuilderState) -> list[Row]:
    entry = state.spec.entries.get(state.detail_entry)
    per_member_colour = entry is not None and entry.is_group and not isinstance(
        entry.representation, MinMaxMeanFill
    )
    header = ("members -- enter: change grouping    c: change this member's own colour"
              if per_member_colour else "members -- enter: change grouping")
    rows = [Row("h", header, kind="header")]
    if entry is None or not entry.is_group:
        return rows
    colours = (
        state.spec.group_member_colours(state.spec.subplot_of(entry.id), entry.id)
        if per_member_colour else [""] * len(entry.members)
    )
    for series_id, colour in zip(entry.members, colours):
        series = state.spec.series[series_id]
        rows.append(Row(
            f"member:{series_id}", series.label, swatch=colour,
            detail=f"every {series.stride.frames} frame(s) = {series.stride.ns:g} ns",
            kind="item", indent=1, payload=series_id,
        ))
    return rows


def _colour_palette_list_rows(state: BuilderState) -> list[Row]:
    rows = [Row("h", "choose a palette", kind="header")]
    entry = state.spec.entries.get(state.detail_entry)
    if state.colour_target_member and isinstance(entry, GroupEntry) and \
            state.colour_target_member in entry.member_colours:
        rows.append(Row("auto", "use the default colour", kind="action", indent=1))
    choices = COLOUR_SCALES if state.colour_target_scale else PALETTES
    for name, pal in choices.items():
        rows.append(Row(f"pal:{name}", name, detail=pal.description, kind="item", indent=1))
    return rows


def _colour_return_screen(state: BuilderState) -> Screen:
    """Where COLOUR_PALETTE_LIST/COLOUR_PICK go back to, and land on once a
    pick commits -- MEMBER_LIST if a single member's own colour is being
    edited (that is where "c" was pressed), ENTRY_DETAIL otherwise (the
    whole entry's colour, or a show_all_plus_mean's mean colour)."""
    return Screen.MEMBER_LIST if state.colour_target_member else Screen.ENTRY_DETAIL


def _colour_pick_rows(state: BuilderState) -> list[Row]:
    pal = get_palette(state.browsing_palette)
    entry = state.spec.entries.get(state.detail_entry)
    rows = [Row("h", f"{pal.name} -- backspace: choose a different palette",
                detail=pal.description, kind="header")]
    whole_entry_target = not state.colour_target_member and not state.colour_target_mean
    if whole_entry_target and entry is not None and entry.is_group and pal.kind == "continuous":
        rows.append(Row(
            "gradient", f"use this gradient across all {len(entry.members)} members",
            kind="action", indent=1,
        ))
    for hexv in pal.colours:
        rows.append(Row(f"col:{hexv}", hexv, swatch=hexv, kind="item", indent=1))
    return rows


def _legend_order_choice_rows(state: BuilderState) -> list[Row]:
    return [
        Row("h", "moving this entry -- keep its colour, or leave colour behind?", kind="header"),
        Row("with_colour", "keep colour", detail="the colour moves with it", kind="item", indent=1),
        Row("without_colour", "leave colour",
            detail="within this subplot: colours stay put, only order changes",
            kind="item", indent=1),
    ]


def _review_rows(state: BuilderState) -> list[Row]:
    spec = state.spec
    rows: list[Row] = []
    for sid in spec.subplot_ids():
        sub = spec.subplots[sid]
        rows.append(Row(
            f"sub:{sid}", subplot_display_name(spec, sid),
            detail=f"y: {sub.y_title or '-'}   x: {sub.x_title or '-'}" if not sub.right_entries else "",
            kind="header",
        ))
        positions = list(enumerate(sub.legend.entries))
        if sub.right_entries:
            positions.sort(key=lambda item: sub.side(item[1]))
        previous_side = None
        for position, entry_id in positions:
            right = sub.side(entry_id)
            if sub.right_entries and right != previous_side:
                name = "Y-Right" if right else "Y-Left"
                unit = Variable.from_label(sub.right_title if right else sub.y_title).unit
                rows.append(Row(f"side:{sid}:{right}", f"{name} ({unit})" if unit else name, kind="header"))
                previous_side = right
            entry = spec.entries[entry_id]
            colour = spec.colour_of(sid, position)
            rep = getattr(entry, "representation", None)
            members = spec.series_of(entry_id) if rep else ()
            # min/max/mean never draws one member's own colour -- every
            # member shares the band's one colour there. The other two
            # representations draw each member as its own genuinely
            # distinct trace, so their rows show that trace's own colour.
            member_colours = (
                spec.group_member_colours(sid, entry_id) if rep is not None and not isinstance(rep, MinMaxMeanFill)
                else [colour] * len(members)
            )
            rows.append(Row(
                f"entry:{sid}:{position}", entry.label,
                detail=(MODE_LABELS[entry.pairing.mode] if getattr(entry, "pairing", None)
                        else GROUP_REPR_LABELS[rep.kind] if rep else f"{len(entry.members)} series"),
                kind="item", swatch=colour, indent=1, payload=entry_id,
                bracket="top" if rep else "",
            ))
            for i, (member, member_colour) in enumerate(zip(members, member_colours)):
                rows.append(Row(
                    f"member:{member.id}",
                    f"Needs partner · {member.label}" if state.highlighted_series == member.id else member.label,
                    detail=f"every {member.stride.frames} frame(s) = {member.stride.ns:g} ns"
                           f"   <- {member.source.display_path}",
                    kind="note", indent=2, swatch=member_colour,
                    bracket="bottom" if i == len(members) - 1 else "mid",
                ))
    rows.append(Row("add", "add more data", kind="action"))
    rows.append(Row("generate", "generate the plot", kind="action"))
    return rows


def _done_rows(state: BuilderState) -> list[Row]:
    rows = [Row("h", "written", kind="header")]
    for path in state.written:
        rows.append(Row("f", str(path), kind="note", indent=1))
    rows.append(Row("back", "back to the review screen", kind="action"))
    rows.append(Row("quit", "quit", kind="action"))
    return rows


_ROWS: dict[Screen, Callable[[BuilderState], list[Row]]] = {
    Screen.EXPERIMENT_SELECT: _experiment_rows,
    Screen.SOURCE_BROWSER: _browser_rows,
    Screen.DAT_LIST: _dat_rows,
    Screen.COLUMN_SELECT: _column_rows,
    Screen.STRIDE_MATCH: _stride_match_rows,
    Screen.GROUP_REPR: _group_repr_rows,
    Screen.MIXED_GROUP: _mixed_rows,
    Screen.MIXED_MAPPING: _mixed_rows,
    Screen.REVIEW: _review_rows,
    Screen.ENTRY_DETAIL: _entry_detail_rows,
    Screen.MEMBER_LIST: _member_list_rows,
    Screen.COLOUR_PALETTE_LIST: _colour_palette_list_rows,
    Screen.COLOUR_PICK: _colour_pick_rows,
    Screen.LEGEND_ORDER_CHOICE: _legend_order_choice_rows,
    Screen.DONE: _done_rows,
}
def _axis_series(state: BuilderState, subplot_id: str) -> list[Series]:
    spec = state.spec
    if subplot_id not in spec.subplots:
        return []
    return [s for e in spec.subplots[subplot_id].legend.entries for s in spec.series_of(e)]
