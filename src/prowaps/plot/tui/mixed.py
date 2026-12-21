"""Edits to Cartesian and Polar groups shared by the builder's menus."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ...core import PlotError
from .. import grid
from ..model import Entry, GroupEntry, PlotSpec, Series, ShowAllGraded
from ..pairing import GEOMETRY, Mode, Pairing, SeriesPair, available_modes, check_pair, default_mapping


@dataclass
class MixedEdit:
    target: str
    first: str = ""
    mode: Mode | None = None
    mapping: tuple[int, int, int] = (1, 2, 0)
    active_slot: int | None = None
    confirmed: bool = False
    editing: bool = False
    separate: bool = False
    requested_action: str = ""


def has_pairs(spec: PlotSpec, sid: str) -> bool:
    return any(getattr(spec.entries[eid], "pairing", None) for eid in spec.subplots[sid].legend.entries)


def choose_mode(edit: MixedEdit, mode: Mode, first: Series, second: Series) -> None:
    if mode not in available_modes(first, second):
        raise PlotError("This representation is unavailable for the selected variables.")
    edit.mode = mode
    edit.mapping = default_mapping(mode, first, second)
    edit.active_slot = None


def destination_for_pair(spec: PlotSpec, sid: str, target: Entry) -> str:
    sub = spec.subplots[sid]
    if len(sub.legend.entries) == 1 and len(target.members) == 1:
        return sid
    for direction in ("right", "down", "left", "up"):
        if grid.can_grow(spec.layout, sid, direction):
            return spec.add_subplot(sid, direction)
    raise PlotError("There is no space for a new subplot. Move the other entries first.")


def configure_new(
    spec: PlotSpec, sid: str, edit: MixedEdit, incoming: Series,
) -> tuple[PlotSpec, str]:
    trial = spec.copy()
    target = trial.entries[edit.target]
    first = trial.series[edit.first]
    dest = destination_for_pair(trial, sid, target)
    trial.series[incoming.id] = incoming
    if len(target.members) == 1:
        trial.remove_entry(target.id, drop_series=False)
    else:
        target.members.remove(first.id)
        target.member_colours.pop(first.id, None)
        trial.demote_if_single_member(target.id)
    trial.refresh_y_axes(sid, collapse=True)
    config = Pairing(edit.mode, edit.mapping, (SeriesPair(first.id, incoming.id, edit.confirmed),))
    trial.add_paired_group(dest, f"{first.label} / {incoming.label}", config)
    trial.drop_empty_subplots()
    return trial, dest


def update_config(spec: PlotSpec, eid: str, edit: MixedEdit) -> PlotSpec:
    trial = spec.copy()
    entry = trial.entries[eid]
    sid = trial.subplot_of(eid)
    entry.pairing = replace(entry.pairing, mode=edit.mode, mapping=edit.mapping)
    trial.validate_pairing(sid, entry, allow_incomplete=True)
    trial.subplots[sid].geometry = GEOMETRY[edit.mode]
    return trial


def draft_side(template: GroupEntry, incoming: Series, spec: PlotSpec) -> list[bool]:
    reference = template.pairing.complete_pair()
    if reference is None:
        return [False, True]
    incoming_key = (incoming.y_axis.quantity, incoming.y_axis.axis_key)
    return [
        bool(right) for right, key in enumerate(reference.members)
        if (spec.series[key].y_axis.quantity, spec.series[key].y_axis.axis_key) == incoming_key
    ]


def add_to_pairing(
    spec: PlotSpec, sid: str, entry: GroupEntry, incoming: Series,
    action: str, *, confirmed: bool, separate: bool,
) -> PlotSpec:
    trial = spec.copy()
    group = trial.entries[entry.id]
    trial.series[incoming.id] = incoming
    config = group.pairing
    if action.startswith("join:"):
        index = int(action.split(":")[1])
        previous = config.pairs[index]
        pair = (replace(previous, second=incoming.id, confirmed=confirmed) if previous.first
                else replace(previous, first=incoming.id, confirmed=confirmed))
        pairs = (*config.pairs[:index], pair, *config.pairs[index + 1:])
    else:
        right = action == "draft:second"
        pair = SeriesPair(None, incoming.id) if right else SeriesPair(incoming.id, None)
        pairs = (pair,) if separate else (*config.pairs, pair)
    config = replace(config, pairs=pairs)
    if separate:
        trial.add_paired_group(sid, incoming.label, config, representation=ShowAllGraded())
    else:
        group.pairing = config
        group.members = config.members
        trial.validate_pairing(sid, group, allow_incomplete=True)
    return trial


def matching_drafts(spec: PlotSpec, group: GroupEntry, incoming: Series) -> list[int]:
    matches = []
    for index, pair in enumerate(group.pairing.pairs):
        if not pair.members or (pair.first and pair.second):
            continue
        partner = spec.series[pair.members[0]]
        first, second = (partner, incoming) if pair.first else (incoming, partner)
        try:
            check_pair(group.pairing, SeriesPair(first.id, second.id, True), first, second)
        except PlotError:
            continue
        matches.append(index)
    return matches
