"""The add/move placement transaction shared by the plot TUI and preview."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ...core import PlotError
from .. import grid as G
from ..model import PlotSpec, SeriesEntry, relocation_insert_colour
from .state import BuilderState, Placement, Screen


@dataclass(frozen=True)
class CommitResult:
    relocating: bool
    formed_group: bool
    group_target: str


class PlacementTransaction:
    """Own preview, navigation, commit, rollback, colours, and empty cells."""

    def __init__(self, state: BuilderState):
        if state.placement is None:
            raise RuntimeError("no placement is active")
        self.state = state
        self.payload = state.placement

    def rollback(self) -> Screen:
        self.state.rollback()
        if self.payload.relocating:
            target = self.payload.origin_screen or Screen.REVIEW
            self.state.placement = None
            return target
        return Screen.LABEL_PROMPT

    def move(self, direction: str) -> None:
        payload, spec = self.payload, self.state.spec
        payload.ladder_right = None
        payload.split_y = False
        if G.can_grow(spec.layout, payload.subplot, direction):
            payload.subplot = spec.add_subplot(payload.subplot, direction)
        else:
            payload.subplot = G.neighbour(spec.layout, payload.subplot, direction)
        keep = {payload.subplot}
        if payload.relocating and payload.origin_subplot:
            keep.add(payload.origin_subplot)
        spec.drop_empty_subplots(keep=keep)
        self.warn_if_origin_empty()

    def start_ladder(self, start_slot: int | None = None) -> bool:
        """Set the ladder cursor; return true when the empty subplot can commit."""
        payload = self.payload
        entries = self.state.spec.subplots[payload.subplot].legend.entries
        payload.ladder_right = None
        if not entries:
            payload.ladder_slot = 0
            return True
        positions = self.positions()
        try:
            right = self.default_side()
        except PlotError:
            right = False
        gaps = [position for position in positions if position[1] == right and position[0] % 2 == 0]
        choices = gaps or positions
        position = choices[-1] if start_slot is None else min(
            choices, key=lambda position: abs(position[0] - start_slot),
        )
        payload.ladder_slot, payload.ladder_right = position
        self.warn_if_origin_empty()
        return False

    def positions(self) -> list[tuple[int, bool]]:
        """List insertion gaps and group targets in their visual order."""
        payload, spec = self.payload, self.state.spec
        sub = spec.subplots[payload.subplot]
        entries = sub.legend.entries
        if any(getattr(spec.entries[entry], "pairing", None) for entry in entries):
            return [(slot, False) for slot in range(2 * len(entries) + 1)]
        try:
            right = self.default_side()
            overlay_allowed = True
        except PlotError:
            right = False
            overlay_allowed = False
        sides = (False, True) if sub.right_entries or right or payload.split_y else (False,)
        incoming_units = {series.y_axis.axis_key for series in self.incoming()}
        positions = []
        for side in sides:
            indices = [index for index, entry in enumerate(entries) if sub.side(entry) == side]
            units = {series.y_axis.axis_key for series in spec.subplot_series(sub.id, side)}
            can_insert = overlay_allowed and (not units or units == incoming_units)
            for index in indices:
                if can_insert:
                    positions.append((2 * index, side))
                positions.append((2 * index + 1, side))
            if can_insert:
                end = indices[-1] + 1 if indices else (len(entries) if side else 0)
                positions.append((2 * end, side))
        if not overlay_allowed:
            positions.append((2 * len(entries), False))
        return positions

    def step(self, offset: int) -> None:
        positions = self.positions()
        current = (self.payload.ladder_slot, self.payload.ladder_right)
        index = positions.index(current)
        selected = positions[max(0, min(len(positions) - 1, index + offset))]
        self.payload.ladder_slot, self.payload.ladder_right = selected
        self.warn_if_origin_empty()

    def nearest_target(self) -> int | None:
        positions = self.positions()
        current = positions.index((self.payload.ladder_slot, self.payload.ladder_right))
        targets = [index for index, (slot, _) in enumerate(positions) if slot % 2]
        if not targets:
            return None
        return positions[min(targets, key=lambda index: abs(index - current))][0]

    def toggle_split(self) -> None:
        sub = self.state.spec.subplots[self.payload.subplot]
        if sub.right_entries or (not self.payload.split_y and self.default_side()):
            return
        self.payload.split_y = not self.payload.split_y
        self.start_ladder()

    def warn_if_origin_empty(self) -> None:
        payload, spec = self.payload, self.state.spec
        if (
            payload.relocating
            and payload.origin_subplot
            and payload.subplot != payload.origin_subplot
            and payload.origin_subplot in spec.subplots
            and spec.subplots[payload.origin_subplot].is_empty
        ):
            self.state.note(
                "Warning: Subplot now empty! If this change is accepted, it will disappear.",
                "warn",
            )

    def incoming(self):
        if self.payload.relocating:
            return [self.state.spec.series[sid] for sid in self.payload.series_ids]
        return [self.payload.series]

    def default_side(self) -> bool:
        sub = self.state.spec.subplots[self.payload.subplot]
        right = self.state.spec.axis_destination(sub.id, self.incoming())
        if self.payload.origin_subplot == sub.id and (sub.right_entries or sub.right_title):
            return self.payload.origin_right
        return right or self.payload.split_y

    def axis_side(self) -> bool:
        right = self.default_side()
        return right if self.payload.ladder_right is None else self.payload.ladder_right

    def commit(self) -> CommitResult:
        state, payload, spec = self.state, self.payload, self.state.spec
        subplot = spec.subplots[payload.subplot]
        right = self.axis_side()
        incoming = self.incoming()
        existing = spec.subplot_series(payload.subplot)
        side_series = spec.subplot_series(payload.subplot, right)
        if side_series and any(s.y_axis.axis_key != side_series[0].y_axis.axis_key for s in incoming):
            raise PlotError("This Y side has a different unit. Choose a compatible side.")
        if payload.ladder_slot % 2:
            target = subplot.legend.entries[(payload.ladder_slot - 1) // 2]
            if subplot.side(target) != right:
                raise PlotError("Move to the target Y side before grouping.")
        if payload.relocating:
            entry = payload.entry or SeriesEntry(
                id=spec.new_id("e"), label=payload.label, series=payload.series_ids[0]
            )
        else:
            series = payload.series
            if series is None or payload.dat is None:
                raise RuntimeError("fresh placement has no loaded series")
            spec.series[series.id] = series
            subplot.y_title = subplot.y_title or series.y_label
            if not existing:
                subplot.x_title = series.x_axis.label or series.x_label
            entry = SeriesEntry(id=spec.new_id("e"), label=payload.label, series=series.id)

        old_colours = [replace(colour) for colour in subplot.legend.colours]
        formed_group = False
        if payload.ladder_slot % 2 == 0:
            spec.add_entry(payload.subplot, entry, position=payload.ladder_slot // 2)
            if right:
                subplot.right_entries.add(entry.id)
        else:
            position = (payload.ladder_slot - 1) // 2
            target = subplot.legend.entries[position]
            formed_group = not spec.entries[target].is_group
            spec.add_entry(payload.subplot, entry, position=position + 1)
            if right:
                subplot.right_entries.add(entry.id)
            payload.group_target = spec.group(payload.subplot, target, entry.id)
            group = spec.entries[payload.group_target]
            if len({item.y_axis.quantity for item in spec.series_of(group.id)}) > 1:
                from ..model import ShowAllGraded
                group.representation = ShowAllGraded()


        if payload.relocating and entry.id in subplot.legend.entries:
            landing = subplot.legend.index_of(entry.id)
            insert_at, colour = relocation_insert_colour(
                old_colours,
                landing,
                colour_follows=payload.colour_follows,
                original_colour=payload.original_colour,
                same_subplot_reorder=payload.origin_subplot == payload.subplot,
                origin_position=payload.origin_position,
            )
            subplot.legend.colours = old_colours[:insert_at] + [colour] + old_colours[insert_at:]
        if not payload.relocating:
            state.added.add((str(payload.dat.path), payload.column))
            state.last_added_subplot = payload.subplot
        for sid in {payload.subplot, payload.origin_subplot} & spec.subplots.keys():
            if spec.subplots[sid].right_entries or spec.subplots[sid].right_title or existing:
                spec.refresh_y_axes(sid, collapse=True)
        if (len({s.source.kind for s in existing}) == 2
                and len({s.y_axis.axis_key for s in existing + incoming}) == 2
                and any(s.source.kind not in {e.source.kind for e in existing} for s in incoming)):
            state.note("This subplot now contains three analysis types on two Y units.", "warn")
        state.drop_snapshot()
        spec.drop_empty_subplots()
        return CommitResult(payload.relocating, formed_group, payload.group_target)


def preview_rebuild(spec: PlotSpec, payload: Placement | None) -> tuple[list, int] | None:
    """Colour slots and landing position if a relocation committed now."""
    if payload is None or not payload.relocating or payload.ladder_slot % 2 != 0:
        return None
    landing = payload.ladder_slot // 2
    colours = spec.subplots[payload.subplot].legend.colours
    insert_at, colour = relocation_insert_colour(
        colours,
        landing,
        colour_follows=payload.colour_follows,
        original_colour=payload.original_colour,
        same_subplot_reorder=payload.origin_subplot == payload.subplot,
        origin_position=payload.origin_position,
    )
    return colours[:insert_at] + [colour] + colours[insert_at:], landing
