"""Drawing the builder, in a form neither backend has to interpret.

:func:`render` turns a :class:`~prowaps.plot.tui.state.BuilderState` into a
:class:`Canvas` -- lines of coloured :class:`Span`. The terminal backend turns
those into ANSI, the notebook backend into HTML. Nothing about either appears
here, so both show exactly the same interface.

The right-hand pane is the point of the whole thing: a live schematic of the
figure being built, boxes in the real proportions of the layout tree, each
holding its legend with a coloured rule per entry. While a dataset is being
placed the schematic goes full width, and the edges are annotated -- ``+``
where an arrow would *create* a subplot, a highlighted neighbour where it
would *move* into one -- so the user can see which of the two an arrow key is
about to do before pressing it.

Colour swatches always print their hex alongside, so the interface stays
usable on a monochrome terminal.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, replace
from typing import Sequence

from .. import grid as G
from ..model import (
    GROUP_REPR_LABELS,
    GROUP_REPRS,
    ColourSlot,
    MinMaxMeanFill,
    PlotSpec,
    ShowAllGraded,
    ShowAllPlusMean,
)
from ..._builder.canvas import Canvas, Line, Span, clip_line as _clip_line
from ..._builder.canvas import side_by_side as _side_by_side
from ..._builder.canvas import window as _window
from ...core import PlotError
from ..pairing import MODE_LABELS
from .placement import PlacementTransaction, preview_rebuild as _preview_rebuild
from .state import ARROW_MEANING, TEXT_SCREENS, BuilderState, Row, Screen

#: Narrower than this and there is not room for the list and the schematic
#: side by side, so the schematic is dropped rather than squeezed to a few
#: unreadable columns.
MIN_SPLIT_WIDTH = 72

#: Nothing renders sensibly below this; the caller is clamped up to it.
MIN_WIDTH = 40

#: Screens where the schematic takes the whole window because there is no
#: separate row menu to show alongside it -- the arrows act directly on the
#: schematic itself. REVIEW, GROUP_REPR and DONE all have a real row list
#: (`_review_rows`, `_group_repr_rows`, `_done_rows`) and must NOT be in this
#: set: routing them through `_preview` alone silently drops that list, so
#: their menus never render and their arrow keys look like they do nothing
#: even though the state machine is moving the cursor correctly underneath.
FULL_WIDTH = frozenset({
    Screen.SUBPLOT_PLACE, Screen.LEGEND_PLACE,
})


SCREEN_TITLES = {
    Screen.EXPERIMENT_SELECT: "select experiment(s)",
    Screen.PATH_INPUT: "load a experiment",
    Screen.SOURCE_BROWSER: "choose a trajectory",
    Screen.DAT_LIST: "choose an analysis",
    Screen.COLUMN_SELECT: "choose column(s)",
    Screen.LABEL_PROMPT: "legend label",
    Screen.STRIDE_PROMPT: "stride",
    Screen.STRIDE_MATCH: "match stride?",
    Screen.SUBPLOT_PLACE: "place in a subplot",
    Screen.LEGEND_PLACE: "position in the legend",
    Screen.GROUP_LABEL: "name the group",
    Screen.GROUP_REPR: "group representation",
    Screen.MIXED_GROUP: "group representation",
    Screen.MIXED_MAPPING: "assign variables",
    Screen.REVIEW: "review",
    Screen.NAME_PROMPT: "name the plot",
    Screen.DONE: "done",
}

_FOOTERS = {
    Screen.SUBPLOT_PLACE: ["arrows: * = a new subplot appears here    ^ v < > = move into that one",
                           "enter: place here    esc: back"],
    Screen.LEGEND_PLACE: ["up/down: move in the legend; land on an entry to group with it",
                          "y: Y axis   p: Cartesian or Polar group",
                          "enter: place here    esc: back"],
    Screen.MIXED_MAPPING: ["enter: pick up or drop a value    arrows: move the selection",
                           "esc: back to representations"],
    Screen.REVIEW: ["up/down: move   enter: open an entry's properties   x: remove it",
                    "a: add more data   g: generate"],
    Screen.SOURCE_BROWSER: ["enter: open    a: add a experiment    d: done    backspace: back"],
    Screen.ENTRY_DETAIL: ["up/down: choose a property    enter: edit it    esc: back to review"],
    Screen.COLOUR_PALETTE_LIST: ["up/down: choose a palette    enter: browse its colours    esc: back"],
    Screen.COLOUR_PICK: ["up/down: choose a colour    enter: apply it    esc: back to palettes"],
    Screen.MEMBER_LIST: ["up/down: choose a member    enter: change its grouping",
                        "c: change this member's own colour    esc: back"],
    Screen.LEGEND_ORDER_CHOICE: ["up/down: choose    enter: confirm, then place it like a new trace",
                                 "esc: back"],
}


def render(state: BuilderState, width: int = 92, height: int = 30) -> Canvas:
    """Draw the whole interface at exactly ``width`` columns.

    Every line comes back padded and clipped to ``width`` -- see :func:`_clip`
    for why that is enforced here rather than trusted from each producer.
    """
    width = max(MIN_WIDTH, width)
    canvas = Canvas(
        title=f"prowaps plot builder - {SCREEN_TITLES.get(state.screen, state.screen.value)}",
        subtitle=f"arrows: {ARROW_MEANING[state.screen]}" if state.screen in ARROW_MEANING else "",
        message=state.message,
        message_kind=state.message_kind,
    )

    body_height = max(6, height - 6)
    if state.screen in FULL_WIDTH:
        canvas.lines = _preview(state, width, body_height)
    elif width < MIN_SPLIT_WIDTH:
        # Too narrow for two panes. The list is the one you cannot work
        # without, so the schematic goes rather than both being unreadable.
        canvas.lines = _left_pane(state, width, body_height)
    else:
        left_width = max(34, int(width * 0.55))
        right_width = width - left_width - 3
        left = _left_pane(state, left_width, body_height)
        right = _preview(state, right_width, body_height)
        canvas.lines = _side_by_side(left, right, left_width)

    footer = list(_FOOTERS.get(state.screen, ["enter: select    backspace/esc: back"]))
    if state.screen in TEXT_SCREENS:
        footer = ["type to edit    backspace: delete a character    "
                  "enter: accept    esc: cancel"]
    # Footers are key hints -- wrap them rather than truncate, or a narrow
    # terminal silently hides how to get back out of the screen.
    canvas.footer = [
        part for line in footer
        for part in (textwrap.wrap(line, width) or [""])
    ]
    return _clip(canvas, width)


def _clip(canvas: Canvas, width: int) -> Canvas:
    """Force every line to exactly ``width`` columns.

    One character too many and the terminal soft-wraps that line, which
    shifts everything below it and makes the entire display look broken --
    the failure is not local to the line that overran. Producers here all
    pad to what they were given, but a placeholder string, an off-by-one in
    the split arithmetic, or a long label can still overrun, so the contract
    is enforced once at the exit instead of trusted at a dozen call sites.
    """
    canvas.title = canvas.title[:width]
    canvas.subtitle = canvas.subtitle[:width]
    canvas.footer = [f[:width] for f in canvas.footer]
    canvas.message = canvas.message[:width - 2] if canvas.message else canvas.message
    canvas.lines = [_clip_line(line, width) for line in canvas.lines]
    return canvas




# Left pane: the list or text prompt

def _left_pane(state: BuilderState, width: int, height: int) -> list[Line]:
    if state.screen in TEXT_SCREENS:
        return _prompt(state, width)

    lines: list[Line] = []
    slot_width = max(
        (len(row.label) for row in state.rows if row.key.startswith("slot:")), default=0,
    ) if state.screen is Screen.MIXED_MAPPING else 0
    window = _window(state.cursor, len(state.rows), height)
    for i in window:
        row = state.rows[i]
        pad = "  " * row.indent
        if state.screen is Screen.MIXED_MAPPING and row.key.startswith("slot:"):
            picked = state.mixed_edit.active_slot == int(row.key.split(":")[1])
            cursor = "> " if i == state.cursor else "  "
            lines.append([
                Span(f"{cursor}{row.label:<{slot_width}}  "),
                Span(row.detail, invert=picked, bold=picked),
            ])
            continue
        if row.kind == "header":
            lines.append([Span(_fit(f"{pad}-- {row.label} --", width), bold=True)])
            continue
        if row.kind == "note":
            lines.append(_row_line(row, pad, "  ", width, dim=True))
            continue

        selected = i == state.cursor
        marker = f"[{row.marker}]  " if row.marker else ""
        lines.append(_row_line(row, pad, "> " if selected else "  ", width,
                               marker=marker, invert=selected, dim=row.kind == "disabled"))
        if row.detail:
            lines.append([Span(_fit(f"    {pad}{row.detail}", width), dim=True)])
    return lines


#: Glyph for each segment of a group's vertical bracket -- see ``Row.bracket``.
#: A plain "|" was tried and rejected: two groups sitting back to back with no
#: blank line between them would read as one bracket spanning both. Distinct
#: top/bottom caps make every bracket's extent unambiguous regardless of what
#: is adjacent to it.
_BRACKET_GLYPH = {"top": "┌", "mid": "│", "bottom": "└"}

#: A filled block for a colour swatch. Two thin dashes ("--") barely show a
#: colour at all; a solid block reads as a colour patch at a glance. Dash
#: variants stay available on ``LineStyle.dash`` for the actual figure, where
#: they mean something else (line style, not identity) -- this is unrelated.
_SWATCH = "██"


def _row_line(row: Row, pad: str, cursor: str, width: int, *,
             marker: str = "", invert: bool = False, dim: bool = False) -> Line:
    """One row's spans: cursor, indent, bracket+swatch (if any), label."""
    spans: Line = [Span(f"{cursor}{pad}")]
    if row.bracket or row.swatch:
        spans.append(Span(_BRACKET_GLYPH.get(row.bracket, " "), colour=row.swatch))
        spans.append(Span("  "))
        spans.append(Span(_SWATCH if row.swatch else "  ", colour=row.swatch))
        spans.append(Span("  "))
    text = f"{marker}{row.label}" + (f"  {row.detail}" if dim and row.detail else "")
    spans.append(Span(text, invert=invert, dim=dim))
    used = sum(len(s.text) for s in spans)
    if used < width:
        spans.append(Span(" " * (width - used), invert=invert))
    return spans


def _prompt(state: BuilderState, width: int) -> list[Line]:
    pending = state.placement
    lines: list[Line] = []
    if pending is not None:
        lines.append([Span(_fit(pending.dat.describe(), width), bold=True)])
        lines.append([Span(_fit(f"  {pending.dat.path.name}", width), dim=True)])
        lines.append([])
    lines.append([Span(f"{state.text_hint}:", bold=True)])
    lines.append([Span("  "), Span(state.text + "_", invert=True)])
    if state.screen is Screen.STRIDE_PROMPT and pending is not None:
        every = pending.dat.ns_per_frame
        try:
            n = max(1, int(state.text or 1))
        except ValueError:
            n = 1
        lines.append([])
        lines.append([Span(_fit(f"  = every {n * every:g} ns "
                                f"({pending.dat.n_rows // n} of {pending.dat.n_rows} points)", width), dim=True)])
    return lines


# ----------------------------------------------------------------------
# Right pane: the live schematic of the figure
# ----------------------------------------------------------------------
def _preview(state: BuilderState, width: int, height: int) -> list[Line]:
    spec = state.spec
    if spec.is_empty() and state.placement is None:
        return [[Span("(nothing in the plot yet)", dim=True)]]

    width, height = max(24, width), max(8, height)
    chars = [[" "] * width for _ in range(height)]
    colours = [[""] * width for _ in range(height)]
    bolds = [[False] * width for _ in range(height)]

    boxes = G.rects(spec.layout)
    pending = state.placement
    focus = pending.subplot if (pending and state.screen is Screen.SUBPLOT_PLACE) else None
    focus_entry = _focused_entry_id(state)

    for sid, rect in boxes.items():
        x0, x1 = int(float(rect.x0) * (width - 1)), int(float(rect.x1) * (width - 1))
        y0, y1 = int(float(rect.y0) * (height - 1)), int(float(rect.y1) * (height - 1))
        _box(chars, x0, y0, x1, y1, focused=sid == focus)
        _legend(state, chars, colours, bolds, sid, x0, y0, x1, y1, focus_entry)

    if focus is not None:
        _annotate_edges(spec, chars, boxes, focus, width, height)

    return [_row_to_spans(chars[y], colours[y], bolds[y]) for y in range(height)]


def subplot_display_name(spec: PlotSpec, subplot_id: str) -> str:
    """"Subplot 1", "Subplot 2", ... in reading order -- never the raw id.

    ``SubplotId``s (``"sp1"``, ``"sp8"``, ...) are a monotonic counter that
    is deliberately never reused, so `.plotdata` diffs stay readable and
    tests stay deterministic. That is exactly wrong as something to show a
    person: grow a subplot, back out, grow another, and the *ids* legitimately
    skip -- but nothing about what the user is looking at should skip. This
    is computed fresh every render from current reading order, independent
    of whatever the underlying id happens to be; the id itself is never
    renamed; every internal reference keeps using it unchanged.
    """
    cells = G.to_grid(spec.layout).cells
    order = sorted(cells, key=lambda s: (cells[s].row, cells[s].col))
    try:
        return f"Subplot {order.index(subplot_id) + 1}"
    except ValueError:
        return subplot_id  # not in the current layout -- stale reference, show something


def _focused_entry_id(state: BuilderState) -> str:
    """Which legend entry the left pane currently has the cursor on, if any.

    Used to bold that entry in the schematic too, so the list and the
    picture agree about what is focused rather than only one of them saying
    so.
    """
    if state.screen is Screen.GROUP_REPR:
        return state.rename_target or state.pending_new_group()
    if state.screen is Screen.REVIEW and state.row is not None and state.row.key.startswith("entry:"):
        return state.row.payload
    if state.screen in (Screen.ENTRY_DETAIL, Screen.COLOUR_PALETTE_LIST, Screen.COLOUR_PICK,
                        Screen.MEMBER_LIST, Screen.LEGEND_ORDER_CHOICE):
        return state.detail_entry
    return ""


def _box(chars, x0, y0, x1, y1, *, focused: bool) -> None:
    h, v = ("=", "|") if focused else ("-", "|")
    for x in range(x0, x1 + 1):
        chars[y0][x] = h
        chars[y1][x] = h
    for y in range(y0, y1 + 1):
        chars[y][x0] = v
        chars[y][x1] = v
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        chars[cy][cx] = "+"


@dataclass(frozen=True)
class _LegendRow:
    """One line of a subplot's legend in the schematic."""

    text: str
    colour: str = ""
    bold: bool = False
    bracket: str = ""       # "" | "top" | "mid" | "bottom" -- see Row.bracket
    left_label: str = ""    # a group's representation name, shown once on its top row
    swatch_colour: str = ""
    right: bool = False
    """Overrides ``colour`` for the swatch block only -- lets a "you are
    here" row stay inverted text (``colour="cursor"``) while its swatch
    still previews a real, resolved hex, e.g. what a relocation's colour
    would become if committed at the ladder's current position."""


def _legend(state: BuilderState, chars, colours, bolds, sid: str, x0, y0, x1, y1, focus_entry: str) -> None:
    """The legend, left-aligned inside its box with a small margin.

    Left-aligned rather than centred: once a group's bracket and its
    representation name enter the picture, "centre the block" stops meaning
    anything precise, whereas a fixed left margin reads the way a real
    legend does and keeps every row's bracket in the same column.
    """
    spec = state.spec
    if sid not in spec.subplots:
        return
    rows = _legend_rows(state, sid, focus_entry)
    if not rows:
        return

    sub = spec.subplots[sid]
    pending = state.placement
    series_by_side = [spec.subplot_series(sid, side) for side in (False, True)]
    dual = bool(sub.right_entries)
    if pending and pending.subplot == sid:
        dual = dual or bool(sub.right_title)
        if state.screen is Screen.LEGEND_PLACE:
            transaction = PlacementTransaction(state)
            side = pending.ladder_right
            if side is not None:
                series_by_side[side].extend(transaction.incoming())
            try:
                dual = dual or transaction.default_side() or bool(side)
            except PlotError:
                pass
    if dual:
        units = []
        for series in series_by_side:
            values = dict.fromkeys(item.y_axis.unit for item in series if item.y_axis.unit)
            units.append(", ".join(values) if series else "empty")
        rows = _stack_y_legends(rows, units, y1 - y0 - 1)
    _paint_legend(chars, colours, bolds, rows, x0, y0, x1, y1)


def _stack_y_legends(rows: list[_LegendRow], units: list[str], height: int) -> list[_LegendRow]:
    sections = [[row for row in rows if row.right == side] for side in (False, True)]
    budget = max(0, height - 2)
    left = min(len(sections[0]), max(budget // 2, budget - len(sections[1])))
    stacked = []
    for side, (name, limit) in enumerate(zip(("Y-Left", "Y-Right"), (left, budget - left))):
        unit = units[side]
        stacked.append(_LegendRow(f"{name} ({unit})" if unit else name, bold=True))
        section = sections[side]
        focus = next((index for index, row in enumerate(section) if row.colour == "cursor"), 0)
        if limit:
            stacked.extend(section[index] for index in _window(focus, len(section), limit))
    return stacked


def _paint_legend(chars, colours, bolds, rows, x0, y0, x1, y1) -> None:
    inner_w, inner_h = x1 - x0 - 2, y1 - y0 - 1
    left_margin = max((len(r.left_label) for r in rows), default=0)
    start = y0 + max(1, (inner_h - len(rows)) // 2 + 1)
    indent = x0 + 2

    for i, row in enumerate(rows):
        y = start + i
        if not (y0 < y < y1):
            break
        x = indent
        if left_margin and (row.left_label or row.colour or row.bracket):
            label = row.left_label.rjust(left_margin) if row.left_label else " " * left_margin
            x = _stamp(chars, colours, bolds, y, x, x1, label, "", False)
            x = _stamp(chars, colours, bolds, y, x, x1, "  ", "", False)
        if row.bracket or row.colour:
            x = _stamp(chars, colours, bolds, y, x, x1, _BRACKET_GLYPH.get(row.bracket, " "),
                      row.colour, row.bold)
            x = _stamp(chars, colours, bolds, y, x, x1, "  ", "", False)
            swatch_colour = row.swatch_colour or row.colour
            x = _stamp(chars, colours, bolds, y, x, x1, _SWATCH if swatch_colour else "  ",
                      swatch_colour, row.bold)
            x = _stamp(chars, colours, bolds, y, x, x1, "  ", "", False)
        _stamp(chars, colours, bolds, y, x, x1, row.text[: max(0, inner_w)],
              "cursor" if row.colour == "cursor" else "", row.bold)


def _stamp(chars, colours, bolds, y: int, x: int, x1: int, text: str, colour: str, bold: bool) -> int:
    """Write ``text`` starting at column ``x``, stopping at the box edge.

    Returns the column just past what was written, so callers can chain
    several pieces (bracket, swatch, label) left to right without
    recomputing offsets by hand.
    """
    for ch in text:
        if x >= x1:
            break
        chars[y][x] = ch
        colours[y][x] = colour
        bolds[y][x] = bold
        x += 1
    return x


def _preview_swatch(spec: PlotSpec, ladder) -> str:
    """The moving entry's own colour, previewed live -- see
    :func:`_preview_rebuild`."""
    preview = _preview_rebuild(spec, ladder)
    if preview is None:
        return ""
    rebuilt, landing_position = preview
    return spec.resolve_colour_slot(rebuilt[landing_position], landing_position)


def _preview_slot_at(spec: PlotSpec, ladder, current_position: int) -> tuple[object, int] | None:
    """``(slot, position)`` a *stationary* row currently at
    ``current_position`` would actually show if committed right now, or
    ``None`` when there is nothing to preview there (use the row's own
    current slot and position instead). See :func:`_preview_rebuild`.

    ``current_position`` shifts by one once the mover lands at or before
    it, since that is exactly what ``_commit``'s own ``add_entry`` does to
    the entries array -- this maps a row seen *now* to the array index it
    will actually occupy once that insert happens.
    """
    preview = _preview_rebuild(spec, ladder)
    if preview is None:
        return None
    rebuilt, landing_position = preview
    post_position = current_position if current_position < landing_position else current_position + 1
    return rebuilt[post_position], post_position


def _previewed_representation(state: BuilderState, entry_id: str):
    """The representation ``Screen.GROUP_REPR``'s *currently highlighted*
    option would actually assign to ``entry_id`` -- or ``None`` if this is
    not the entry GROUP_REPR is editing right now (use its own committed
    representation instead). Applies equally whether GROUP_REPR was
    reached forming a brand-new group or reviewing an existing one
    (``state.rename_target``) -- both carry the same information, just
    under different names.
    """
    if state.screen is not Screen.GROUP_REPR or state.row is None or not state.row.key.startswith("rep:"):
        return None
    target = state.rename_target or state.pending_new_group()
    if target != entry_id:
        return None
    return GROUP_REPRS[state.row.key.split(":", 1)[1]]()


def _legend_rows(state: BuilderState, sid: str, focus_entry: str) -> list[_LegendRow]:
    """The schematic's rows for one subplot, in legend order.

    A group is **not** collapsed to one row: every member keeps its own row
    and its own name, tied together by a bracket in ``Row.bracket`` style --
    "each input trace still has its own line" is the whole point, the
    bracket is only how membership is shown alongside that.

    While the ladder is live (``LEGEND_PLACE``), the pending entry appears in
    the slot it would land in -- between two entries for a gap, appended to
    the entry it is sitting on for an onto. That preview stays a single
    summary line even for a group target; expanding it into a full bracket
    mid-decision would be a lot of visual churn for a state the user has not
    committed to yet.
    """
    spec = state.spec
    legend = spec.subplots[sid].legend
    # A relocation ("change grouping"/"legend order") shares this whole
    # preview with a fresh add -- both carry matching `.label`/`.subplot`/
    # `.ladder_slot` fields for exactly this reuse.
    pending = state.placement
    ladder = (
        pending
        if pending is not None and pending.subplot == sid and state.screen is Screen.LEGEND_PLACE
        else None
    )

    out: list[_LegendRow] = []
    right = False
    if ladder is not None:
        try:
            right = PlacementTransaction(state).axis_side()
        except PlotError:
            pass
    for position, entry_id in enumerate(legend.entries):
        if ladder is not None and ladder.ladder_slot == position * 2:
            out.append(_LegendRow(f"[{ladder.label}]  <- here", "cursor", bold=True,
                                  swatch_colour=_preview_swatch(spec, ladder), right=right))

        entry = spec.entries[entry_id]
        rep = getattr(entry, "representation", None)
        # GROUP_REPR's currently-highlighted option previews live too --
        # the label, the colours, everything below reflects what picking
        # it would actually give, not what is still committed.
        previewed_rep = _previewed_representation(state, entry_id)
        if previewed_rep is not None:
            rep = previewed_rep
            entry = replace(entry, representation=previewed_rep)

        # A row not actively being placed still previews live -- see
        # _preview_rebuild: the one case committing right now would
        # actually change its colour is a same-subplot "leave colour"
        # reorder passing over it, and this is a no-op everywhere else.
        preview = _preview_slot_at(spec, ladder, position) if ladder is not None else None
        if preview is not None:
            effective_slot, effective_position = preview
        else:
            effective_slot, effective_position = spec.subplots[sid].legend.colours[position], position
        if (previewed_rep is not None and isinstance(previewed_rep, ShowAllGraded)
                and effective_slot.override is None and effective_slot.continuous_palette is None
                and effective_slot.continuous_anchor is None):
            # Mirrors _h_group_repr's own "default to continuous, anchored
            # on whatever colour was already there" -- the preview must
            # show what committing this choice would actually produce, not
            # a shaded single colour or an unrelated palette it would
            # never keep.
            anchor = spec.resolve_colour_slot(effective_slot, effective_position)
            effective_slot = ColourSlot(continuous_anchor=anchor)
        # show_all_plus_mean's own "colour" is always the mean line's --
        # see PlotSpec.colour_of -- independent of position, so the slot
        # above only matters for its members' own sequence, right below.
        colour = rep.mean_colour if isinstance(rep, ShowAllPlusMean) else \
            spec.resolve_colour_slot(effective_slot, effective_position)
        joining = ladder is not None and ladder.ladder_slot == position * 2 + 1
        emphasis = entry_id == focus_entry

        entry_right = spec.subplots[sid].side(entry_id)
        if rep is None:
            label = entry.label + (f"  (+)  {ladder.label}" if joining else "")
            out.append(_LegendRow(label, "cursor" if joining else colour, bold=emphasis,
                                  swatch_colour=colour, right=entry_right))
        else:
            top = entry.label + (f"  (+)  {ladder.label}" if joining else "")
            pairing = getattr(entry, "pairing", None)
            representation = MODE_LABELS[pairing.mode] if pairing else GROUP_REPR_LABELS[rep.kind]
            out.append(_LegendRow(top, "cursor" if joining else colour, bold=emphasis, bracket="top",
                                  swatch_colour=colour, left_label=representation, right=entry_right))
            members = spec.series_of(entry_id)
            # min/max/mean never draws one member's own colour -- every
            # member shares the band's one colour. The other two draw each
            # member as its own genuinely distinct trace.
            member_colours = (
                [colour] * len(members) if isinstance(rep, MinMaxMeanFill)
                else spec.member_colours_for_slot(effective_slot, effective_position, entry)
            )
            for i, (member, member_colour) in enumerate(zip(members, member_colours)):
                out.append(_LegendRow(member.label, member_colour, bold=emphasis or state.highlighted_series == member.id,
                                      bracket="bottom" if i == len(members) - 1 else "mid", right=entry_right))

    if ladder is not None and ladder.ladder_slot == len(legend.entries) * 2:
        out.append(_LegendRow(f"[{ladder.label}]  <- here", "cursor", bold=True,
                              swatch_colour=_preview_swatch(spec, ladder), right=right))
    if not legend.entries and pending is not None and pending.subplot == sid:
        out.append(_LegendRow(f"[{pending.label}]  <- here", "cursor", bold=True))
    elif pending is not None and pending.subplot == sid and state.screen is Screen.SUBPLOT_PLACE:
        # This is the fix for "the new trace's name only showed up when
        # landing in an empty box" -- the same cue, bold text in brackets,
        # now also appears when the box already holds other entries.
        out.append(_LegendRow(f"[{pending.label}]", "cursor", bold=True))
    return out


#: Glyph for each segment of a group's vertical bracket -- see ``Row.bracket``
#: in state.py for why a plain "|" does not work here.
_BRACKET_GLYPH = {"top": "┌", "mid": "│", "bottom": "└"}

#: A filled block for a colour swatch. Two thin dashes barely show a colour;
#: a solid block reads as a colour patch at a glance. Dash variants remain
#: available on ``LineStyle.dash`` for the actual figure, where they mean
#: line style, not identity -- unrelated to this.
_SWATCH = "██"


def _annotate_edges(spec: PlotSpec, chars, boxes, focus: str, width: int, height: int) -> None:
    """Mark where an arrow would create a subplot rather than move into one.

    Without this the user cannot tell the two apart until after pressing.
    """
    rect = boxes[focus]
    x0, x1 = int(float(rect.x0) * (width - 1)), int(float(rect.x1) * (width - 1))
    y0, y1 = int(float(rect.y0) * (height - 1)), int(float(rect.y1) * (height - 1))
    mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
    for direction, (x, y) in (
        ("up", (mid_x, y0)), ("down", (mid_x, y1)), ("left", (x0, mid_y)), ("right", (x1, mid_y)),
    ):
        if G.can_grow(spec.layout, focus, direction):
            # Not "+": that is the box-corner glyph, and a "+" sitting in the
            # middle of an edge reads as a corner rather than as an invitation.
            chars[y][x] = "*"
        else:
            chars[y][x] = {"up": "^", "down": "v", "left": "<", "right": ">"}[direction]


def _row_to_spans(chars: Sequence[str], colours: Sequence[str], bolds: Sequence[bool]) -> Line:
    """Run-length encode one row of the schematic into coloured spans."""
    spans: Line = []
    run, colour, bold = "", (colours[0] if colours else ""), (bolds[0] if bolds else False)
    for ch, c, b in zip(chars, colours, bolds):
        if c != colour or b != bold:
            if run:
                spans.append(_span(run, colour, bold))
            run, colour, bold = ch, c, b
        else:
            run += ch
    if run:
        spans.append(_span(run, colour, bold))
    return spans


def _span(text: str, colour: str, bold: bool = False) -> Span:
    if colour == "cursor":
        return Span(text, invert=True, bold=bold)
    return Span(text, colour=colour, bold=bold)


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _fit(text: str, width: int) -> str:
    return text[: width - 1] + "~" if len(text) > width else text.ljust(width)
