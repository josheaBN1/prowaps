"""The plot builder's logic, with no display and no file access.

``dispatch(state, event) -> (state, effects)`` is the whole interface. Reading
a ``.dat`` is an *effect* the runner performs and answers with a
:class:`~prowaps.plot.tui.state.SeriesLoaded` event, rather than a call made
from in here -- which is what lets the entire flow be tested as a string of
key presses against a fabricated series, with no terminal, no notebook and no
filesystem.

Three controls in the described interface are genuinely ambiguous, and each
is resolved here in one place:

**Backspace** deletes a character on text screens and goes back everywhere
else; ``Esc`` (and ``q`` off text screens) is always Back. See
:mod:`prowaps.plot.tui.state`.

**Arrow keys** mean three different things -- move a cursor, move or create a
subplot, move within a legend. The screens are disjoint, so the state
disambiguates; :data:`ARROW_MEANING` gives every screen a banner saying which
is live, because the user cannot be expected to infer it.

**Ordering and grouping share a vertical list.** Gaps insert standalone
entries, while landing on an entry targets its group. With dual Y axes, the
list visits the left-axis entries first and then the right-axis entries.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

from ...core import PlotError
from ..catalogue import CatalogueDat, CatalogueExperiment
from ..model import (
    relocation_insert_colour,
    GROUP_REPR_LABELS,
    GROUP_REPRS,
    ColourSlot,
    MinMaxMeanFill,
    PlotSpec,
    Series,
)
from ..stride import addition_warnings
from ..._builder.keys import Key, KeyEvent
from .placement import PlacementTransaction
from ..pairing import GEOMETRY, cross_simulation, variables
from .mixed import MixedEdit, add_to_pairing, choose_mode, configure_new, has_pairs, update_config
from .rows import _axis_series, _colour_return_screen, _entry_detail_target, _rows_for
from .state import (
    TEXT_SCREENS,
    BuilderState,
    CatalogueLoaded,
    Effect,
    Failed,
    Generate,
    LoadCatalogue,
    LoadSeries,
    Placement,
    Quit,
    Screen,
    SeriesLoaded,
    Written,
)

_DIRECTIONS = {Key.UP: "up", Key.DOWN: "down", Key.LEFT: "left", Key.RIGHT: "right"}


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
def dispatch(state: BuilderState, event) -> tuple[BuilderState, tuple[Effect, ...]]:
    """Advance the interface by one event. Does no I/O."""
    if isinstance(event, KeyEvent):
        state.message = ""
        return state, tuple(_key(state, event))
    if isinstance(event, CatalogueLoaded):
        return state, tuple(_catalogue_loaded(state, event.experiment))
    if isinstance(event, SeriesLoaded):
        return state, tuple(_series_loaded(state, event.series))
    if isinstance(event, Failed):
        state.note(event.message, "error")
        return state, ()
    if isinstance(event, Written):
        state.written = list(event.paths)
        goto(state, Screen.DONE)
        return state, ()
    return state, ()


def _key(state: BuilderState, ev: KeyEvent) -> list[Effect]:
    text_screen = state.screen in TEXT_SCREENS
    back = ev.key is Key.ESCAPE or (ev.key is Key.BACKSPACE and not text_screen)
    if not text_screen and ev.key is Key.CHAR and ev.char == "q" and state.screen is not Screen.REVIEW:
        back = True
    handler = _HANDLERS.get(state.screen)
    if handler is None:  # pragma: no cover - every screen is registered
        return []
    return handler(state, ev, back) or []


# ----------------------------------------------------------------------
# Screen transitions
# ----------------------------------------------------------------------
def goto(state: BuilderState, screen: Screen, *, cursor: int | None = None) -> None:
    """Enter a screen: rebuild its rows and restore where the cursor was."""
    if state.screen in (Screen.SOURCE_BROWSER, Screen.DAT_LIST, Screen.EXPERIMENT_SELECT):
        state.cursors[state.screen.value] = state.cursor
    state.screen = screen
    state.rows = _rows_for(state, screen)
    if cursor is not None:
        state.cursor = cursor
    else:
        remembered = state.cursors.get(screen.value)
        state.cursor = remembered if remembered is not None else _default_cursor(state, screen)
    if state.rows and not (0 <= state.cursor < len(state.rows) and state.rows[state.cursor].selectable):
        state.cursor = state.first_selectable(state.cursor)
    if screen in TEXT_SCREENS:
        state.text_hint = _TEXT_HINTS.get(screen, "")
        # Every text screen is entered with a suggestion already in `text`
        # (a .dat's stem, a stride of 1, the last plot name). Marking it here
        # rather than at each of the eight call sites keeps the two from
        # drifting apart.
        state.text_prefilled = bool(state.text)
    else:
        state.text_prefilled = False


def _default_cursor(state: BuilderState, screen: Screen) -> int:
    if screen is Screen.SOURCE_BROWSER:
        return browser_cursor(state)
    return state.first_selectable()


def browser_cursor(state: BuilderState) -> int:
    """Land on the next trajectory nothing has been taken from yet.

    Adding from a trajectory moves it into the "already in plot" section, so
    the list shrinks underneath a remembered index -- leave the cursor where
    it was and after three replicates it is sitting on "show all .ncs",
    silently turning the next Enter into something else entirely. Aiming at
    the next *unused* trajectory keeps "add all three replicates" a run of
    identical key presses, which is the common case.
    """
    for i, row in enumerate(state.rows):
        if row.key.startswith("nc:") and row.selectable and not row.marker:
            return i
    for i, row in enumerate(state.rows):
        if row.key.startswith("nc:") and row.selectable:
            return i
    return state.first_selectable()


def refresh(state: BuilderState) -> None:
    state.rows = _rows_for(state, state.screen)
    if state.rows and not (0 <= state.cursor < len(state.rows) and state.rows[state.cursor].selectable):
        state.cursor = state.first_selectable(state.cursor)


# ----------------------------------------------------------------------
# Row builders
# ----------------------------------------------------------------------

_TEXT_HINTS = {
    Screen.PATH_INPUT: "experiment directory or experiment.log",
    Screen.LABEL_PROMPT: "legend label",
    Screen.STRIDE_PROMPT: "take every Nth point",
    Screen.GROUP_LABEL: "group name",
    Screen.NAME_PROMPT: "plot name",
}


# ----------------------------------------------------------------------
# Shared key handling
# ----------------------------------------------------------------------
def _list_keys(state: BuilderState, ev: KeyEvent) -> bool:
    """Cursor movement common to every list screen. True if handled."""
    if ev.key is Key.UP:
        state.move_cursor(-1)
        return True
    if ev.key is Key.DOWN:
        state.move_cursor(1)
        return True
    return False


def _text_keys(state: BuilderState, ev: KeyEvent) -> bool:
    """Editing common to every text screen. Backspace deletes here, only here."""
    if ev.key is Key.BACKSPACE:
        state.text_prefilled = False
        state.text = state.text[:-1]
        return True
    if ev.is_text:
        if state.text_prefilled:
            state.text = ""  # typing replaces the suggestion, as in a selected field
            state.text_prefilled = False
        state.text += ev.text
        return True
    if ev.key is Key.CHAR and ev.char == "\x15":  # Ctrl-U
        state.text = ""
        return True
    return False


# ----------------------------------------------------------------------
# Experiment selection
# ----------------------------------------------------------------------
def _h_experiment_select(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        state.running = False
        return [Quit()]
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []
    key = state.row.key
    if key.startswith("open:"):
        return [LoadCatalogue(key.split(":", 1)[1])]
    if key == "browse":
        state.text = ""
        goto(state, Screen.PATH_INPUT)
    elif key == "continue":
        goto(state, Screen.SOURCE_BROWSER)
    return []


def _h_path_input(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.EXPERIMENT_SELECT)
        return []
    if _text_keys(state, ev):
        return []
    if ev.key is Key.ENTER and state.text.strip():
        return [LoadCatalogue(state.text.strip())]
    return []


def _catalogue_loaded(state: BuilderState, experiment: CatalogueExperiment) -> list[Effect]:
    if any(p.root == experiment.root for p in state.experiments if p.root):
        state.note(f"{experiment.name} is already loaded", "warn")
    else:
        state.experiments.append(experiment)
        state.note(f"loaded {experiment.name}: {len(experiment.systems)} system(s)")
    if state.out_dir is None and experiment.root is not None:
        # Default output goes to the first experiment loaded, as the natural home
        # for a figure that may end up spanning several.
        state.out_dir = experiment.root / "plots"
    goto(state, Screen.SOURCE_BROWSER)
    return []


# ----------------------------------------------------------------------
# The hub
# ----------------------------------------------------------------------
def _h_browser(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.REVIEW if not state.spec.is_empty() else Screen.EXPERIMENT_SELECT)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is Key.CHAR and ev.char == "d":
        return _finish(state)
    if ev.key is Key.CHAR and ev.char == "a":
        goto(state, Screen.EXPERIMENT_SELECT)
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []

    key = state.row.key
    if key == "done":
        return _finish(state)
    if key == "load":
        goto(state, Screen.EXPERIMENT_SELECT)
    elif key.startswith("showall:"):
        name = key.split(":", 1)[1]
        state.show_all.symmetric_difference_update({name})
        refresh(state)
    elif key.startswith("nc:"):
        state.cursors["_nc"] = state.row.payload
        state.cursors["_experiment"] = state.experiments[int(key.split(":")[1])]
        state.cursors[Screen.DAT_LIST.value] = 0
        goto(state, Screen.DAT_LIST)
    return []


def _finish(state: BuilderState) -> list[Effect]:
    if state.spec.is_empty():
        state.note("nothing added yet -- pick a .dat first", "warn")
        return []
    goto(state, Screen.REVIEW)
    return []


def _h_dat_list(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.SOURCE_BROWSER)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None or not state.row.key.startswith("dat:"):
        return []

    dat: CatalogueDat = state.row.payload
    experiment = state.cursors.get("_experiment")
    state.placement = Placement(
        kind="add",
        dat=dat,
        experiment_name=getattr(experiment, "name", ""),
        experiment_root=getattr(experiment, "root", None),
        columns=list(dat.columns) or [""],
    )
    if len(state.placement.columns) > 1:
        state.placement.chosen = list(state.placement.columns)
        goto(state, Screen.COLUMN_SELECT)
    else:
        _begin_column(state, state.placement.columns[0])
    return []


def _h_column_select(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    p = state.placement
    if back or p is None:
        state.placement = None
        goto(state, Screen.DAT_LIST)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is Key.SPACE and state.row and state.row.key.startswith("col:"):
        column = state.row.key.split(":", 1)[1]
        p.chosen.remove(column) if column in p.chosen else p.chosen.append(column)
        refresh(state)
        return []
    if ev.key is Key.ENTER and state.row:
        if state.row.key.startswith("col:"):
            p.chosen = [state.row.key.split(":", 1)[1]]
        if not p.chosen:
            state.note("select at least one column", "warn")
            return []
        ordered = [c for c in p.columns if c in p.chosen]
        p.queue = ordered[1:]
        _begin_column(state, ordered[0])
    return []


def _begin_column(state: BuilderState, column: str) -> None:
    """Start the label -> place -> stride flow for one column of a .dat."""
    p = state.placement
    assert p is not None
    p.column = column
    stem = p.dat.path.stem
    p.label = f"{stem} - {column}" if len(p.columns) > 1 and column else stem
    state.text = p.label
    goto(state, Screen.LABEL_PROMPT)


# ----------------------------------------------------------------------
# Label -> placement -> stride
# ----------------------------------------------------------------------
def _h_label(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.COLUMN_SELECT if len(state.placement.columns) > 1 else Screen.DAT_LIST)
        return []
    if _text_keys(state, ev):
        return []
    if ev.key is Key.ENTER:
        state.placement.label = state.text.strip() or state.placement.dat.path.stem
        if state.spec.is_empty():
            # Only one subplot and one legend position exist, so placement and
            # ordering have nothing to decide. Say so, or the shorter flow
            # reads as a bug.
            state.placement.subplot = state.spec.first_subplot
            state.text = "1"
            goto(state, Screen.STRIDE_PROMPT)
        else:
            state.placement.subplot = _default_subplot(state)
            state.snapshot()
            goto(state, Screen.SUBPLOT_PLACE)
    return []


def _default_subplot(state: BuilderState) -> str:
    """Where SUBPLOT_PLACE starts the cursor for a fresh add.

    The subplot a dataset last landed in, if it still exists -- the next
    thing added is most often meant to join what was just added, not
    whichever subplot happens to be first. Falls back to the first subplot
    the first time, or if that one has since been removed (emptied out and
    garbage-collected some other way).
    """
    if state.last_added_subplot in state.spec.subplots:
        return state.last_added_subplot
    return state.spec.first_subplot


def _h_subplot_place(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    """Choose a subplot -- for a freshly-loaded series (``state.placement``)
    or for an existing one being relocated (``state.placement``, "change
    grouping"/"legend order"). Both carry a ``.subplot`` field with the same
    meaning, so the box-navigation half of this needs no branching at all;
    only what Enter does next, and where Back returns to, differ."""
    p = state.placement
    assert p is not None
    transaction = PlacementTransaction(state)
    if back:
        goto(state, transaction.rollback())
        return []
    if ev.key in _DIRECTIONS:
        transaction.move(_DIRECTIONS[ev.key])
        return []
    if ev.key is Key.ENTER:
        if p.relocating:
            # The data already has a stride -- nothing to ask about here,
            # straight to where it lands in the legend.
            _enter_ladder(state, p)
        else:
            existing = _axis_series(state, p.subplot)
            if existing:
                goto(state, Screen.STRIDE_MATCH)
            else:
                state.text = "1"
                goto(state, Screen.STRIDE_PROMPT)
    return []


def _enter_ladder(state: BuilderState, payload, start_slot: int | None = None) -> list[Effect]:
    """Move on to the gap/onto ladder, or commit directly into an empty
    subplot -- shared by a freshly-loaded series and a relocation.

    Defaults to landing at the bottom (append), which is right for a fresh
    series and for a relocation that just picked a new subplot. Legend
    order overrides this with the entry's own original slot, so opening the
    ladder there reproduces the current order until the user actually moves
    something.
    """
    transaction = PlacementTransaction(state)
    if transaction.start_ladder(start_slot):
        return _commit(state)
    goto(state, Screen.LEGEND_PLACE)
    return []


def _h_stride_match(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.SUBPLOT_PLACE)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []
    key = state.row.key
    if key.startswith("take:"):
        state.placement.stride = int(key.split(":", 1)[1])
        return _request_series(state)
    if key == "choose":
        state.text = "1"
        goto(state, Screen.STRIDE_PROMPT)
    return []


def _h_stride(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.SUBPLOT_PLACE if not state.spec.is_empty() else Screen.LABEL_PROMPT)
        return []
    if _text_keys(state, ev):
        return []
    if ev.key is Key.ENTER:
        raw = state.text.strip() or "1"
        if not raw.isdigit() or int(raw) < 1:
            state.note(f"{raw!r} is not a whole number of frames", "warn")
            return []
        state.placement.stride = int(raw)
        return _request_series(state)
    return []


def _request_series(state: BuilderState) -> list[Effect]:
    p = state.placement
    return [LoadSeries(
        dat=p.dat, column=p.column, stride=p.stride, label=p.label,
        series_id=state.spec.new_id("s"),
        experiment_name=p.experiment_name, experiment_root=p.experiment_root,
    )]


def _series_loaded(state: BuilderState, series: Series) -> list[Effect]:
    p = state.placement
    if p is None:  # pragma: no cover - defensive
        return []
    p.series = series

    warnings = addition_warnings(series, _axis_series(state, p.subplot))
    if warnings:
        state.note("; ".join(warnings), "warn")

    # New data starts un-grouped at the bottom of the legend: the last gap.
    return _enter_ladder(state, p)


# ----------------------------------------------------------------------
# The gap/onto ladder
# ----------------------------------------------------------------------
def _h_legend_place(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    p = state.placement
    assert p is not None
    if back:
        goto(state, Screen.SUBPLOT_PLACE)
        return []
    transaction = PlacementTransaction(state)
    if ev.key in (Key.UP, Key.DOWN):
        transaction.step(-1 if ev.key is Key.UP else 1)
        return []
    if ev.key is Key.CHAR and ev.char == "p":
        return _commit(state, pair_requested=True)
    if ev.key is Key.CHAR and ev.char == "y":
        try:
            transaction.toggle_split()
        except PlotError as exc:
            state.note(str(exc), "warn")
        return []
    if ev.key is Key.ENTER:
        return _commit(state)
    return []


def _commit(state: BuilderState, *, pair_requested: bool = False) -> list[Effect]:
    pending = state.placement
    assert pending is not None
    sub = state.spec.subplots[pending.subplot]
    incoming = PlacementTransaction(state).incoming()
    if pending.entry is not None and getattr(pending.entry, "pairing", None):
        try:
            spec = state.spec.copy()
            spec.validate_pairing(sub.id, pending.entry, allow_incomplete=True)
            target = spec.subplots[sub.id]
            previous = list(target.legend.colours)
            spec.add_entry(sub.id, pending.entry, pending.ladder_slot // 2)
            insert, colour = relocation_insert_colour(
                previous, target.legend.index_of(pending.entry.id),
                colour_follows=pending.colour_follows, original_colour=pending.original_colour,
                same_subplot_reorder=pending.origin_subplot == sub.id,
                origin_position=pending.origin_position,
            )
            target.legend.colours = previous[:insert] + [colour] + previous[insert:]
            spec.subplots[sub.id].geometry = GEOMETRY[pending.entry.pairing.mode]
            spec.drop_empty_subplots()
        except PlotError as exc:
            state.note(str(exc), "warn")
            return []
        state.spec = spec
        state.drop_snapshot()
        return _after_commit(state)
    target = None
    slot = PlacementTransaction(state).nearest_target() if pair_requested else pending.ladder_slot
    if slot is not None and slot % 2:
        target = state.spec.entries[sub.legend.entries[(slot - 1) // 2]]
    if target is not None and len(incoming) == 1:
        mixed = (
            getattr(target, "pairing", None)
            or pair_requested
            or any(item.y_axis.axis_key != incoming[0].y_axis.axis_key
                   for item in state.spec.series_of(target.id))
        )
        if mixed:
            pending.series = incoming[0]
            first = target.members[0] if len(target.members) == 1 else ""
            state.mixed_edit = MixedEdit(target.id, first)
            goto(state, Screen.MIXED_GROUP)
            return []
    if has_pairs(state.spec, sub.id):
        if len(incoming) != 1:
            state.note("Select an individual source for a Cartesian or Polar pair.", "warn")
            return []
        pending.series = incoming[0]
        state.mixed_edit = MixedEdit(sub.legend.entries[0], separate=True)
        goto(state, Screen.MIXED_GROUP)
        return []
    if pair_requested:
        state.note("Land on an entry before choosing a Cartesian or Polar group.", "warn")
        return []
    try:
        result = PlacementTransaction(state).commit()
    except PlotError as exc:
        state.note(str(exc), "warn")
        return []
    p = pending
    if result.formed_group:
        p.new_group = result.group_target
        state.text = state.spec.entries[result.group_target].label
        goto(state, Screen.GROUP_LABEL)
        return []
    if result.group_target:
        rep = state.spec.entries[result.group_target].representation
        state.note(f"joined {state.spec.entries[result.group_target].label!r} "
                   f"({GROUP_REPR_LABELS[rep.kind]}) -- press r in review to change")
    return _after_commit(state)


def _h_mixed_group(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    edit = state.mixed_edit
    if back:
        if state.screen is Screen.MIXED_MAPPING:
            edit.active_slot = None
            goto(state, Screen.MIXED_GROUP)
        else:
            state.mixed_edit = None
            goto(state, Screen.ENTRY_DETAIL if edit.editing else Screen.LEGEND_PLACE)
        return []
    if ev.key in (Key.LEFT, Key.RIGHT, Key.UP, Key.DOWN) and state.screen is Screen.MIXED_MAPPING and edit.active_slot is not None:
        offset = -1 if ev.key in (Key.LEFT, Key.UP) else 1
        current = edit.active_slot
        first = state.spec.series[edit.first]
        target = state.spec.entries[edit.target]
        second = (
            state.spec.series[target.pairing.complete_pair().second]
            if edit.editing else state.placement.series
        )
        axes = variables(first, second)
        for step in (1, 2):
            adjacent = (current + offset * step) % 3
            mapping = list(edit.mapping)
            mapping[current], mapping[adjacent] = mapping[adjacent], mapping[current]
            if edit.mode.startswith("polar") and (
                axes[mapping[0]].angular or not axes[mapping[1]].angular
                or (edit.mode == "polar_3d" and not axes[mapping[2]].angular)
            ):
                continue
            edit.mapping = tuple(mapping)
            edit.active_slot = adjacent
            row = next(i for i, item in enumerate(state.rows) if item.key == f"slot:{adjacent}")
            goto(state, Screen.MIXED_MAPPING, cursor=row)
            break
        else:
            state.note("This Polar slot requires its current variable type.", "info")
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []
    key = state.row.key
    if key.startswith("first:"):
        edit.first = key.split(":", 1)[1]
        goto(state, Screen.MIXED_GROUP)
        return []
    if key.startswith("slot:"):
        edit.active_slot = None if edit.active_slot is not None else int(key.split(":")[1])
        return []
    pending = state.placement
    target = state.spec.entries[edit.target]
    try:
        if getattr(target, "pairing", None) and not edit.editing:
            if key.startswith("join:"):
                pair = target.pairing.pairs[int(key.split(":")[1])]
                partner = state.spec.series[pair.members[0]]
                if cross_simulation(partner, pending.series):
                    edit.requested_action = key
                    goto(state, Screen.MIXED_GROUP)
                    return []
            action = edit.requested_action if key == "confirm" else key
            if action.startswith(("join:", "draft:")):
                state.spec = add_to_pairing(
                    state.spec, pending.subplot, target, pending.series, action,
                    confirmed=key == "confirm", separate=edit.separate,
                )
                return _mixed_committed(state, pending.subplot)
            return []
        if key.startswith("mode:"):
            first = state.spec.series[edit.first]
            second = (state.spec.series[target.pairing.complete_pair().second]
                      if edit.editing else pending.series)
            choose_mode(edit, key.split(":", 1)[1], first, second)
            goto(state, Screen.MIXED_MAPPING)
        elif key == "confirm":
            edit.confirmed = True
            refresh(state)
        elif key == "apply" and edit.editing:
            state.spec = update_config(state.spec, target.id, edit)
            state.mixed_edit = None
            goto(state, Screen.ENTRY_DETAIL)
        elif key == "apply":
            state.spec, sid = configure_new(state.spec, pending.subplot, edit, pending.series)
            return _mixed_committed(state, sid)
    except PlotError as exc:
        state.note(str(exc), "error")
    return []


def _mixed_committed(state: BuilderState, sid: str) -> list[Effect]:
    pending = state.placement
    if not pending.relocating:
        state.added.add(pending.series.source.key)
        state.last_added_subplot = sid
    state.spec.drop_empty_subplots()
    state.drop_snapshot()
    state.highlighted_series = ""
    state.mixed_edit = None
    return _after_commit(state)


def _after_commit(state: BuilderState) -> list[Effect]:
    """Where placement lands once any new-group naming is out of the way.

    A relocation always returns to REVIEW -- it started there. A fresh add
    moves on to the next selected column of the same ``.dat``, or back to
    the hub once none remain.
    """
    p = state.placement
    if p is not None and p.relocating:
        state.placement = None
        goto(state, Screen.REVIEW)
        return []
    if p and p.queue:
        nxt = p.queue.pop(0)
        p.series, p.group_target, p.new_group = None, "", ""
        _begin_column(state, nxt)
        return []
    state.placement = None
    state.cursors.pop(Screen.SOURCE_BROWSER.value, None)
    goto(state, Screen.SOURCE_BROWSER)
    state.cursor = browser_cursor(state)
    return []


def _h_group_label(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        # This screen is reached two ways: forming a new group (came from
        # LEGEND_PLACE) or renaming an existing one via ENTRY_DETAIL's
        # "name" property (rename_target set) -- one level up from there,
        # not all the way back out to REVIEW.
        goto(state, Screen.ENTRY_DETAIL if state.rename_target else Screen.LEGEND_PLACE)
        return []
    if _text_keys(state, ev):
        return []
    if ev.key is Key.ENTER:
        target = state.rename_target or state.pending_new_group()
        state.spec.entries[target].label = state.text.strip() or state.spec.entries[target].label
        if state.rename_target:
            state.rename_target = ""
            goto(state, Screen.ENTRY_DETAIL)
        else:
            goto(state, Screen.GROUP_REPR)
    return []


def _h_group_repr(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        # Reached either from ENTRY_DETAIL's "representation" property
        # (rename_target set -- one level up, not out to REVIEW) or from
        # GROUP_LABEL while forming a brand-new group.
        goto(state, Screen.ENTRY_DETAIL if state.rename_target else Screen.GROUP_LABEL)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None or not state.row.key.startswith("rep:"):
        return []

    name = state.row.key.split(":", 1)[1]
    target = state.rename_target or state.pending_new_group()
    entry = state.spec.entries[target]
    previous = entry.representation
    entry.representation = GROUP_REPRS[name]()
    try:
        state.spec.validate()
    except PlotError as exc:
        entry.representation = previous
        state.note(str(exc), "error")
        return []
    if name == "show_all_graded":
        legend = state.spec.subplots[state.spec.subplot_of(target)].legend
        position = legend.index_of(target)
        slot = legend.colours[position]
        if (slot.override is None and slot.continuous_palette is None
                and slot.continuous_anchor is None):
            # A real gradient by default -- shading one flat colour into N
            # near-identical lightness steps reads as a solid blob once
            # members overlap. Anchored on whatever colour this position
            # already had (the target trace's own colour, from before the
            # group even formed) rather than some unrelated fixed palette
            # -- jumping to a disconnected colour the moment this
            # representation gets picked is exactly the "weird" that was
            # rejected. Only the very first time: an explicit pick (or an
            # earlier default) must never be silently replaced just
            # because the representation gets chosen again.
            anchor = state.spec.resolve_colour_slot(slot, position)
            legend.colours[position] = ColourSlot(continuous_anchor=anchor)
    if state.rename_target:
        state.rename_target = ""
        goto(state, Screen.ENTRY_DETAIL)
        return []
    return _after_commit(state)


# ----------------------------------------------------------------------
# Review
# ----------------------------------------------------------------------
def _h_review(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        state.note("nothing is discarded: 'a' adds more data, 'g' generates, Ctrl-C quits")
        return []
    if _list_keys(state, ev):
        return []

    if ev.key is Key.CHAR and ev.char == "a":
        goto(state, Screen.SOURCE_BROWSER)
        return []
    if ev.key is Key.CHAR and ev.char == "g":
        state.text = state.plot_name
        goto(state, Screen.NAME_PROMPT)
        return []

    focused = _focused_entry(state)
    if ev.key is Key.CHAR and ev.char == "x" and focused:
        return _review_entry_action(state, "x", *focused)

    if ev.key is Key.ENTER and state.row:
        if state.row.key == "generate":
            state.text = state.plot_name
            goto(state, Screen.NAME_PROMPT)
        elif state.row.key == "add":
            goto(state, Screen.SOURCE_BROWSER)
        elif focused:
            state.detail_entry = focused[2]
            goto(state, Screen.ENTRY_DETAIL)
    return []


def _focused_entry(state: BuilderState) -> tuple[str, int, str] | None:
    """``(subplot_id, legend position, entry id)`` under the cursor, if any."""
    row = state.row
    if row is None or not row.key.startswith("entry:"):
        return None
    _, sid, position = row.key.split(":")
    return sid, int(position), row.payload


# ----------------------------------------------------------------------
# Entry detail: zooming into one legend entry's own properties
# ----------------------------------------------------------------------
def _h_entry_detail(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        state.detail_entry = ""
        state.colour_target_member, state.colour_target_mean = "", False
        goto(state, Screen.REVIEW)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None or not state.row.key.startswith(("prop:", "axis:")):
        return []

    prop = state.row.key.split(":", 1)[1]
    entry_id = state.detail_entry
    entry = state.spec.entries[entry_id]
    if prop == "name":
        state.rename_target = entry_id
        state.text = entry.label
        goto(state, Screen.GROUP_LABEL)
    elif prop == "colour":
        state.colour_target_member, state.colour_target_mean = "", False
        goto(state, Screen.COLOUR_PALETTE_LIST)
    elif prop == "mean_colour":
        state.colour_target_member, state.colour_target_mean = "", True
        goto(state, Screen.COLOUR_PALETTE_LIST)
    elif prop == "representation":
        if entry.pairing:
            complete = entry.pairing.complete_pair()
            state.mixed_edit = MixedEdit(
                entry_id, complete.first if complete else entry.members[0],
                entry.pairing.mode, entry.pairing.mapping, editing=True,
            )
            goto(state, Screen.MIXED_GROUP)
        else:
            state.rename_target = entry_id
            goto(state, Screen.GROUP_REPR)
    elif prop == "pair_style":
        from ..model import ShowAllGraded, ShowAllPlusMean
        previous = entry.representation
        entry.representation = ShowAllGraded() if isinstance(previous, ShowAllPlusMean) else ShowAllPlusMean()
        try:
            state.spec.validate_pairing(state.spec.subplot_of(entry_id), entry, allow_incomplete=True)
        except PlotError as exc:
            entry.representation = previous
            state.note(str(exc), "warn")
        refresh(state)
    elif prop == "pair_line":
        entry.style = replace(entry.style, mode="lines+markers" if entry.style.mode == "markers" else "markers")
        refresh(state)
    elif prop == "pair_gradient":
        state.colour_target_scale = True
        goto(state, Screen.COLOUR_PALETTE_LIST)
    elif prop == "members":
        goto(state, Screen.MEMBER_LIST)
    elif prop == "y_axis":
        sid = state.spec.subplot_of(entry_id)
        sub = state.spec.subplots[sid]
        try:
            state.spec.set_y_side(sid, entry_id, not sub.side(entry_id))
            state.spec.refresh_y_axes(sid, collapse=True)
        except PlotError as exc:
            state.note(str(exc), "warn")
        refresh(state)
    elif prop == "swap_y":
        state.spec.swap_y_axes(state.spec.subplot_of(entry_id))
        refresh(state)
    elif prop == "legend_order":
        goto(state, Screen.LEGEND_ORDER_CHOICE)
    return []


def _h_colour_palette_list(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        return_to = _colour_return_screen(state)
        state.colour_target_scale = False
        state.colour_target_member, state.colour_target_mean = "", False
        goto(state, return_to)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []
    if state.row.key == "auto":
        entry = state.spec.entries[state.detail_entry]
        entry.member_colours.pop(state.colour_target_member, None)
        state.note("back to its default colour")
        return_to = _colour_return_screen(state)
        state.colour_target_member, state.colour_target_mean = "", False
        goto(state, return_to)
        return []
    if state.row.key.startswith("pal:"):
        state.browsing_palette = state.row.key.split(":", 1)[1]
        if state.colour_target_scale:
            sid = state.spec.subplot_of(state.detail_entry)
            state.spec.subplots[sid].colour_scale = state.browsing_palette
            state.colour_target_scale = False
            goto(state, Screen.ENTRY_DETAIL)
        else:
            goto(state, Screen.COLOUR_PICK)
    return []


def _h_colour_pick(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.COLOUR_PALETTE_LIST)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []

    target = _entry_detail_target(state)
    if target is None:
        state.colour_target_member, state.colour_target_mean = "", False
        goto(state, Screen.REVIEW)
        return []
    sid, position = target
    entry = state.spec.entries[state.detail_entry]

    if state.colour_target_member:
        # One member's own colour -- an explicit override on the entry
        # itself, independent of the group's own slot or palette sequence.
        if not state.row.key.startswith("col:"):
            return []
        hexv = state.row.key.split(":", 1)[1]
        if entry.pairing:
            pair = next(p for p in entry.pairing.pairs if state.colour_target_member in p.members)
            for member in pair.members:
                entry.member_colours.pop(member, None)
        entry.member_colours[state.colour_target_member] = hexv
        state.note(f"colour set to {hexv}")
    elif state.colour_target_mean:
        if not state.row.key.startswith("col:"):
            return []
        hexv = state.row.key.split(":", 1)[1]
        entry.representation = replace(entry.representation, mean_colour=hexv)
        state.note(f"mean colour set to {hexv}")
    else:
        slot = state.spec.subplots[sid].legend.colours
        if state.row.key == "gradient":
            slot[position] = ColourSlot(continuous_palette=state.browsing_palette)
            state.note(f"using the {state.browsing_palette} gradient across its members")
        elif state.row.key.startswith("col:"):
            hexv = state.row.key.split(":", 1)[1]
            slot[position] = ColourSlot(override=hexv)
            state.note(f"colour set to {hexv}")
        else:
            return []

    return_to = _colour_return_screen(state)
    state.colour_target_member, state.colour_target_mean = "", False
    goto(state, return_to)
    return []


def _h_member_list(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.ENTRY_DETAIL)
        return []
    if _list_keys(state, ev):
        return []
    if (ev.key is Key.CHAR and ev.char == "c" and state.row is not None
            and state.row.key.startswith("member:")):
        entry = state.spec.entries.get(state.detail_entry)
        if entry is None or isinstance(entry.representation, MinMaxMeanFill):
            # min/max/mean never draws one member's own colour -- nothing
            # for an override to change.
            return []
        state.colour_target_member, state.colour_target_mean = state.row.payload, False
        goto(state, Screen.COLOUR_PALETTE_LIST)
        return []
    if ev.key is not Key.ENTER or state.row is None or not state.row.key.startswith("member:"):
        return []

    entry_id = state.detail_entry
    series_id = state.row.payload
    label = state.spec.series[series_id].label

    state.snapshot()
    entry = state.spec.entries[entry_id]
    sid = state.spec.subplot_of(entry_id)
    entry.members.remove(series_id)
    if entry.pairing:
        pairs = tuple(
            replace(pair, first=None if pair.first == series_id else pair.first,
                    second=None if pair.second == series_id else pair.second)
            for pair in entry.pairing.pairs if pair.members != (series_id,)
        )
        if pairs:
            entry.pairing = replace(entry.pairing, pairs=pairs)
        else:
            state.spec.remove_entry(entry.id, drop_series=False)
            state.spec.subplots[sid].geometry = "xy"
    # Demoting swaps what spec.entries[entry_id] maps to (group -> single)
    # but keeps the same id and legend position, so `sid` above stays valid.
    if entry_id in state.spec.entries:
        state.spec.demote_if_single_member(entry_id)

    state.placement = Placement(
        kind="member",
        series_ids=[series_id], label=label, subplot=sid, origin_subplot=sid, origin_screen=Screen.MEMBER_LIST,
    )
    state.detail_entry = ""
    goto(state, Screen.SUBPLOT_PLACE)
    return []


def _h_legend_order_choice(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.ENTRY_DETAIL)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is not Key.ENTER or state.row is None:
        return []
    if state.row.key not in ("with_colour", "without_colour"):
        return []

    target = _entry_detail_target(state)
    if target is None:
        goto(state, Screen.REVIEW)
        return []
    sid, position = target
    entry_id = state.detail_entry
    original_colour = state.spec.colour_of(sid, position)

    state.snapshot()
    # A raw removal -- pop this one row and nothing else. Legend.remove()
    # would be wrong here: while this subplot is still fully default
    # coupled, it reindexes every OTHER position too, so a neighbour's
    # displayed colour would shift just because this entry left. Every
    # remaining entry must keep exactly the colour it already had.
    legend = state.spec.subplots[sid].legend
    legend.entries.pop(position)
    origin_right = state.spec.subplots[sid].side(entry_id)
    state.spec.subplots[sid].right_entries.discard(entry_id)
    if not legend.entries:
        state.spec.subplots[sid].geometry = "xy"
    legend.colours.pop(position)
    entry = state.spec.entries.pop(entry_id)

    state.placement = Placement(
        kind="entry",
        series_ids=list(entry.members), label=entry.label, entry=entry,
        colour_follows=(state.row.key == "with_colour"), original_colour=original_colour,
        subplot=sid, origin_subplot=sid, origin_position=position, origin_right=origin_right,
        origin_screen=Screen.LEGEND_ORDER_CHOICE,
    )
    state.detail_entry = ""
    if not state.spec.subplots[sid].legend.entries:
        # Nothing else left in this subplot to reorder relative to -- there
        # is no ladder to open. Let the user choose where it goes, same as
        # any other relocation.
        goto(state, Screen.SUBPLOT_PLACE)
        PlacementTransaction(state).warn_if_origin_empty()
        return []
    # Land back in the subplot it came from, at the slot that reproduces its
    # old position exactly -- up/down from here just reorders within it.
    # Backspace out of the ladder (Screen.LEGEND_PLACE's own back handling)
    # is what steps up to SUBPLOT_PLACE to pick a different subplot.
    return _enter_ladder(state, state.placement, start_slot=2 * position)


def _review_entry_action(state: BuilderState, action: str, sid: str, position: int, entry_id: str) -> list[Effect]:
    """The one destructive action left as a direct key on REVIEW itself.

    Renaming, recolouring, changing representation, membership and legend
    order all moved to ENTRY_DETAIL's property drill-down; removing an
    entry outright stays a single unambiguous key on the focused row.
    """
    entry = state.spec.entries[entry_id]
    if action == "x":
        state.spec.remove_entry(entry_id)
        state.spec.refresh_y_axes(sid, collapse=True)
        state.spec.drop_empty_subplots()
        state.added = {
            (str(s.source.dat), s.source.value_column) for s in state.spec.series.values()
        }
        refresh(state)
        state.note(f"removed {entry.label!r}")
    return []


def _h_name(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.REVIEW)
        return []
    if _text_keys(state, ev):
        return []
    if ev.key is Key.ENTER:
        name = state.text.strip() or "plot"
        try:
            state.spec.validate()
        except PlotError as exc:
            for sid in state.spec.subplot_ids():
                sub = state.spec.subplots[sid]
                for eid in sub.legend.entries:
                    pairing = getattr(state.spec.entries[eid], "pairing", None)
                    incomplete = next(
                        (pair for pair in pairing.pairs if len(pair.members) == 1), None,
                    ) if pairing else None
                    if incomplete:
                        state.highlighted_series = incomplete.members[0]
                        goto(state, Screen.REVIEW)
                        state.cursor = next(i for i, row in enumerate(state.rows) if row.payload == eid)
                        state.note(str(exc), "error")
                        return []
            state.note(str(exc), "error")
            return []
        state.plot_name = name
        state.spec.title = state.spec.title or name
        return [Generate(name=name, out_dir=state.out_dir)]
    return []


def _h_done(state: BuilderState, ev: KeyEvent, back: bool) -> list[Effect]:
    if back:
        goto(state, Screen.REVIEW)
        return []
    if _list_keys(state, ev):
        return []
    if ev.key is Key.ENTER and state.row:
        if state.row.key == "back":
            goto(state, Screen.REVIEW)
        elif state.row.key == "quit":
            state.running = False
            return [Quit()]
    return []


_HANDLERS: dict[Screen, Callable[[BuilderState, KeyEvent, bool], list[Effect]]] = {
    Screen.EXPERIMENT_SELECT: _h_experiment_select,
    Screen.PATH_INPUT: _h_path_input,
    Screen.SOURCE_BROWSER: _h_browser,
    Screen.DAT_LIST: _h_dat_list,
    Screen.COLUMN_SELECT: _h_column_select,
    Screen.LABEL_PROMPT: _h_label,
    Screen.STRIDE_PROMPT: _h_stride,
    Screen.STRIDE_MATCH: _h_stride_match,
    Screen.SUBPLOT_PLACE: _h_subplot_place,
    Screen.LEGEND_PLACE: _h_legend_place,
    Screen.GROUP_LABEL: _h_group_label,
    Screen.GROUP_REPR: _h_group_repr,
    Screen.MIXED_GROUP: _h_mixed_group,
    Screen.MIXED_MAPPING: _h_mixed_group,
    Screen.REVIEW: _h_review,
    Screen.ENTRY_DETAIL: _h_entry_detail,
    Screen.COLOUR_PALETTE_LIST: _h_colour_palette_list,
    Screen.COLOUR_PICK: _h_colour_pick,
    Screen.MEMBER_LIST: _h_member_list,
    Screen.LEGEND_ORDER_CHOICE: _h_legend_order_choice,
    Screen.NAME_PROMPT: _h_name,
    Screen.DONE: _h_done,
}


def initial_state(
    experiments: Sequence[CatalogueExperiment] = (),
    discovered: Sequence[Path] = (),
    *,
    out_dir: Path | None = None,
) -> BuilderState:
    """A fresh builder, started either naively or with experiments already given."""
    state = BuilderState(
        spec=PlotSpec(), experiments=list(experiments), discovered=list(discovered), out_dir=out_dir,
    )
    if state.out_dir is None and state.experiments and state.experiments[0].root:
        state.out_dir = state.experiments[0].root / "plots"
    goto(state, Screen.SOURCE_BROWSER if experiments else Screen.EXPERIMENT_SELECT)
    return state
