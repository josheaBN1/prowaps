"""The plot specification: what to draw, before anything knows how to draw it.

Pure dataclasses. No I/O, no plotly. Everything the interactive builder edits
and everything ``.plotdata`` stores lives here, so the builder, the renderer
and the file format all agree by construction rather than by convention.

Two ideas carry most of the weight.

**A group is one legend entry.** ``show_all_graded``, ``show_all_plus_mean``
and ``minmax_mean_fill`` differ only in which traces they emit from the same
members and the same single base colour -- so a group and a lone series obey
one uniform colour rule, and "the legend is an ordered list of entries" stays
literally true.

**Colour is a second permutation, not a mode.** :class:`Legend` holds
``entries`` and ``colours`` as two independent lists over the same positions.
Moving an item, moving a colour, and moving both are then three one-line
operations rather than one operation plus an "is it linked?" flag. The
familiar default -- colour follows legend position -- is just the state in
which ``colours`` is the identity, which the build phase maintains and only
the review screen ever departs from. The renderer never asks which mode it is
in; it reads ``colours[i]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence, Union

import re

import numpy as np

from ..core import PlotError
from . import grid as G
from .pairing import GEOMETRY, SLOTS, Pairing, check_pair, signature
from .palette import DEFAULT_PALETTE, PALETTES, Palette, get_palette, grade, sample

SeriesId = str
EntryId = str
SubplotId = str


# ----------------------------------------------------------------------
# Where a trace came from
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class NcRef:
    """One trajectory that fed an analysis.

    ``present`` is recorded, not enforced. Deleting ``.nc`` files to reclaim
    disk is routine and does not invalidate the ``.dat`` computed from them,
    so a missing trajectory is provenance to display, never a reason to
    refuse to plot.
    """

    path: str
    role: str = "unknown"
    present: bool = True


@dataclass(frozen=True)
class SourceRef:
    """Everything about a ``.dat`` that the file itself cannot say.

    ``ns_per_frame`` has no default on purpose. A cpptraj ``.dat`` holds only
    ``Frame`` and a value column, so the time axis exists only if someone
    supplies the sampling rate; defaulting it would silently produce a
    plausible, wrong x-axis -- the exact failure ``core.units`` exists to
    prevent.
    """

    dat: Path
    ns_per_frame: float
    value_column: str
    kind: str = "unknown"
    params: Mapping[str, Any] = field(default_factory=dict)
    inputs_nc: tuple[NcRef, ...] = ()
    ns_per_frame_source: Literal["dat", "user"] = "dat"
    t0_ns: float = 0.0
    n_frames_full: int = 0
    experiment_name: str = ""
    experiment_root: Path | None = None
    system: str = ""
    simulation: str = ""

    def __post_init__(self) -> None:
        if not self.ns_per_frame > 0:
            raise PlotError(f"ns_per_frame must be positive, got {self.ns_per_frame!r}")

    @property
    def key(self) -> tuple[str, str]:
        """Identity for duplicate detection: one column of one file."""
        return (str(Path(self.dat).resolve()), self.value_column)

    @property
    def display_path(self) -> str:
        """``experiment/system/analysis/rmsd/x.dat`` -- what the browser shows."""
        if self.experiment_root is None:
            return str(self.dat)
        try:
            rel = Path(self.dat).resolve().relative_to(Path(self.experiment_root).resolve())
        except ValueError:
            return str(self.dat)
        return f"{self.experiment_name}/{rel.as_posix()}" if self.experiment_name else rel.as_posix()


@dataclass(frozen=True)
class StrideSpec:
    """Take every ``frames``-th sample -- and what that is in physical time.

    ``ns`` is the quantity that matters. Two traces are comparably sampled
    when their ``ns`` agree, regardless of ``frames``: every 5th frame at
    0.02 ns/frame and every 2nd at 0.05 ns/frame are the same 0.1 ns stride.
    Matching on ``frames`` instead would silently misalign any two
    trajectories written at different ``ntwx``.
    """

    frames: int
    ns: float

    @classmethod
    def of(cls, frames: int, ns_per_frame: float) -> "StrideSpec":
        if frames < 1:
            raise PlotError(f"stride must be at least 1 frame, got {frames}")
        return cls(frames=frames, ns=frames * ns_per_frame)


@dataclass(frozen=True)
class Variable:
    """A plotted quantity with a display label and a canonical unit."""

    quantity: str
    unit: str = ""
    label: str = ""

    @property
    def angular(self) -> bool:
        return self.unit in {"degrees", "radians"}

    @property
    def axis_key(self) -> tuple[str, str]:
        return ("unit", self.unit) if self.unit else ("quantity", self.quantity)

    @classmethod
    def from_label(cls, label: str, fallback: str = "") -> "Variable":
        match = re.fullmatch(r"(.*?)\s*\(([^()]*)\)", label)
        quantity, unit = match.groups() if match else (label or fallback, "")
        unit = {"A": "Å", "deg": "degrees", "rad": "radians"}.get(unit, unit)
        return cls(quantity.casefold(), unit, label or fallback)


@dataclass(eq=False)
class Series:
    """One line's worth of data, already strided.

    ``eq=False``: the arrays make value equality meaningless (and raise), and
    identity is what every caller actually wants. Arrays are never mutated in
    place, so snapshots can share them.
    """

    id: SeriesId
    label: str
    source: SourceRef
    stride: StrideSpec
    x: np.ndarray
    y: np.ndarray
    y_label: str = ""
    x_label: str = "Time (ns)"
    x_variable: Variable | None = None
    y_variable: Variable | None = None

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise PlotError(f"{self.id}: x and y differ in length ({len(self.x)} vs {len(self.y)})")

    @property
    def x_axis(self) -> Variable:
        return self.x_variable or Variable.from_label(self.x_label)

    @property
    def y_axis(self) -> Variable:
        return self.y_variable or Variable.from_label(self.y_label, self.source.value_column)

    @property
    def span_ns(self) -> tuple[float, float]:
        if not len(self.x):
            return (0.0, 0.0)
        return (float(self.x[0]), float(self.x[-1]))


# ----------------------------------------------------------------------
# How a group is drawn
# ----------------------------------------------------------------------
#: +/-40% of the distance to white/black -- how far show_all_graded shades
#: a colour across its members, whether that colour is an explicit pick or
#: the auto-assigned `continuous_anchor` (see PlotSpec.member_colours_for_
#: slot). Adapts to member count the same way palette.grade() always has:
#: n=2 lands exactly on the two ends, n=3 adds the base colour itself in
#: the middle, and so on.
_GRADED_DISCRETE_SPAN = 0.8


@dataclass(frozen=True)
class ShowAllGraded:
    """Every member, shaded lighter/darker around one colour -- a real,
    wide gradient by default (anchored on whatever colour was already
    there the first time this representation is chosen for an otherwise-
    uncustomised colour slot -- see ``_h_group_repr``), or +/-40% shading
    of one explicitly-picked discrete colour if the user picks one instead
    (see :meth:`PlotSpec.member_colours_for_slot`)."""

    kind: Literal["show_all_graded"] = "show_all_graded"


@dataclass(frozen=True)
class ShowAllPlusMean:
    """Every member its own distinct colour at full strength, with the mean
    drawn over them in one neutral colour so it reads as a reference line
    rather than competing with any one member's own colour."""

    mean_colour: str = "#000000"
    mean_width: float = 2.6
    kind: Literal["show_all_plus_mean"] = "show_all_plus_mean"


@dataclass(frozen=True)
class MinMaxMeanFill:
    """Min/max envelope in a lighter shade, optionally filled, mean at the base."""

    band_shade: float = 0.55
    show_bounds: bool = True
    fill: bool = True
    fill_opacity: float = 0.20
    mean_width: float = 2.6
    kind: Literal["minmax_mean_fill"] = "minmax_mean_fill"


GroupRepr = Union[ShowAllGraded, ShowAllPlusMean, MinMaxMeanFill]

GROUP_REPRS: dict[str, type] = {
    "show_all_graded": ShowAllGraded,
    "show_all_plus_mean": ShowAllPlusMean,
    "minmax_mean_fill": MinMaxMeanFill,
}

#: Representations that draw a derived statistic and therefore need every
#: member on one common time grid.
NEEDS_COMMON_GRID = frozenset({"show_all_plus_mean", "minmax_mean_fill"})

GROUP_REPR_LABELS = {
    "show_all_graded": "show all, graded",
    "show_all_plus_mean": "show all + mean",
    "minmax_mean_fill": "min/max/mean + fill",
}


@dataclass(frozen=True)
class LineStyle:
    width: float = 1.6
    dash: str = "solid"
    opacity: float = 1.0
    mode: Literal["lines", "lines+markers", "markers"] = "lines"


# ----------------------------------------------------------------------
# Legend entries
# ----------------------------------------------------------------------
@dataclass
class SeriesEntry:
    """One series, one legend row."""

    id: EntryId
    label: str
    series: SeriesId
    style: LineStyle = field(default_factory=LineStyle)

    @property
    def members(self) -> tuple[SeriesId, ...]:
        return (self.series,)

    @property
    def is_group(self) -> bool:
        return False


@dataclass
class GroupEntry:
    """Several series drawn as one legend row."""

    id: EntryId
    label: str
    members: list[SeriesId]
    representation: GroupRepr = field(default_factory=MinMaxMeanFill)
    style: LineStyle = field(default_factory=LineStyle)
    member_colours: dict[SeriesId, str] = field(default_factory=dict)
    """Explicit per-member colour overrides, keyed by series id -- only
    consulted by representations that draw members individually
    (``show_all_graded``, ``show_all_plus_mean``; irrelevant to
    ``minmax_mean_fill``, which never shows one member's own colour). A
    member absent here still gets its own genuinely distinct colour from
    :meth:`PlotSpec.group_member_colours`'s own sequence -- this only ever
    overrides one specific member at a time, never the whole scheme."""

    pairing: Pairing | None = None

    @property
    def is_group(self) -> bool:
        return True


Entry = Union[SeriesEntry, GroupEntry]


# ----------------------------------------------------------------------
# The legend: two permutations over one index space
# ----------------------------------------------------------------------
@dataclass
class ColourSlot:
    """A legend position's colour: a palette index, an explicit override, a
    named continuous palette to sample fresh at resolve time, or a wide
    shaded gradient anchored on one specific colour.

    All four are meant to be mutually exclusive -- whichever machine.py
    action sets one clears the rest. Kept a plain data holder rather than
    enforcing that as a class invariant, consistent with how this
    dataclass has always worked.
    """

    palette_index: int | None = None
    override: str | None = None
    continuous_palette: str | None = None
    continuous_anchor: str | None = None
    """A wide, genuinely continuous light-to-dark gradient of one specific
    colour (see :func:`PlotSpec.member_colours_for_slot`) -- what
    ``show_all_graded`` defaults an otherwise-uncustomised slot to,
    anchored on whatever colour was already there when the representation
    was chosen, rather than jumping to some unrelated fixed palette
    (``continuous_palette``, which stays available as an explicit pick)."""


@dataclass
class Legend:
    entries: list[EntryId] = field(default_factory=list)
    colours: list[ColourSlot] = field(default_factory=list)
    show: bool = True
    position: str = "inside-tr"

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def is_default_coupling(self) -> bool:
        """True while colour still simply follows legend position."""
        return all(
            slot.override is None and slot.palette_index == i
            for i, slot in enumerate(self.colours)
        )

    def _reindex(self) -> None:
        self.colours = [ColourSlot(palette_index=i) for i in range(len(self.entries))]

    def insert(self, index: int, entry_id: EntryId) -> None:
        default = self.is_default_coupling
        self.entries.insert(index, entry_id)
        if default:
            # Nothing has been customised, so keep the plain 0,1,2,... that
            # the user is implicitly relying on rather than leaving a gap.
            self._reindex()
        else:
            used = [s.palette_index for s in self.colours if s.palette_index is not None]
            self.colours.insert(index, ColourSlot(palette_index=(max(used) + 1) if used else 0))

    def append(self, entry_id: EntryId) -> None:
        self.insert(len(self.entries), entry_id)

    def remove(self, entry_id: EntryId) -> None:
        i = self.index_of(entry_id)
        default = self.is_default_coupling
        del self.entries[i]
        del self.colours[i]
        if default:
            self._reindex()

    def index_of(self, entry_id: EntryId) -> int:
        try:
            return self.entries.index(entry_id)
        except ValueError:
            raise PlotError(f"{entry_id!r} is not in this legend") from None

    # -- the three moves. Adjacent moves are swaps; the general form is a
    #    lift-and-drop, which is what the review screen wants.
    def move_entry(self, src: int, dst: int) -> None:
        """Reorder items, leaving colours pinned to positions."""
        self.entries.insert(dst, self.entries.pop(src))

    def move_colour(self, src: int, dst: int) -> None:
        """Reorder colours, leaving items where they are."""
        self.colours.insert(dst, self.colours.pop(src))

    def move_both(self, src: int, dst: int) -> None:
        """Reorder an item and take its colour with it."""
        self.move_entry(src, dst)
        self.move_colour(src, dst)

    def copy(self) -> "Legend":
        return Legend(
            entries=list(self.entries),
            colours=[replace(c) for c in self.colours],
            show=self.show,
            position=self.position,
        )


def _locate_in_palette(hexv: str) -> tuple["Palette", int] | None:
    """Which discrete palette a literal hex colour belongs to, and at what
    index -- so a fresh colour can continue *that* palette's own sequence
    rather than an arbitrary one. ``None`` for a colour that is not a plain
    member of any known discrete palette (a custom pick, or a continuous
    palette's sample)."""
    for pal in PALETTES.values():
        if pal.kind == "discrete" and hexv in pal.colours:
            return pal, pal.colours.index(hexv)
    return None


def relocation_insert_colour(
    old_colours: list[ColourSlot], landing_position: int, *,
    colour_follows: bool, original_colour: str | None,
    same_subplot_reorder: bool, origin_position: int,
) -> tuple[int, ColourSlot]:
    """Where a relocated entry's colour slot goes, and what it becomes.

    The one rule both the real commit and the live ``LEGEND_PLACE`` preview
    (read-only, before the user has committed to anything) must agree on
    exactly -- factored out here so there is only one place it can drift.

    ``old_colours`` is the destination legend's colours *before* this
    move's own insert. Returns ``(insert_at, colour_slot)`` for
    ``old_colours[:insert_at] + [colour_slot] + old_colours[insert_at:]``.

    * **Keep colour, or leave colour into a different subplot**: both
      simply keep the colour it already had, wherever it lands -- "leave
      colour" only has a distinct meaning *within the same subplot* (see
      below); manufacturing some other, unrelated colour for a cross-
      subplot move was tried and rejected as needless complexity when
      "just keep what it had" is simpler and does what people expect.
      Every other row in the destination legend is untouched either way --
      a real insert into the pre-insert snapshot, not ``add_entry``'s own
      placeholder.
    * **Leave colour, same subplot**: nothing genuinely new exists here --
      put its own original colour back exactly where it *was*, not where
      it lands, so every other row simply falls out of the shift with
      nothing manufactured. This reproduces ``Legend.move_entry``'s own
      contract (colours never move at all) for an entry that had to be
      popped out before this commit even knew which subplot it would land
      back in.
    """
    if same_subplot_reorder and not colour_follows:
        return origin_position, ColourSlot(override=original_colour)
    return landing_position, ColourSlot(override=original_colour)


@dataclass
class Subplot:
    """One set of axes and the legend that goes in it."""

    id: SubplotId
    legend: Legend = field(default_factory=Legend)
    title: str = ""
    x_title: str = "Time (ns)"
    y_title: str = ""
    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    pinned: bool = False
    right_entries: set[EntryId] = field(default_factory=set)
    right_title: str = ""
    geometry: Literal["xy", "polar", "scene"] = "xy"
    colour_scale: str = "heat"

    def side(self, entry: EntryId) -> bool:
        return entry in self.right_entries
    """Keep this subplot in the layout even while it holds nothing."""

    @property
    def is_empty(self) -> bool:
        return not self.legend.entries

    def copy(self) -> "Subplot":
        return replace(self, legend=self.legend.copy(), right_entries=set(self.right_entries))


# ----------------------------------------------------------------------
# The whole plot
# ----------------------------------------------------------------------
@dataclass
class PlotSpec:
    """The complete, editable description of a figure."""

    layout: G.Node = field(default_factory=lambda: G.Leaf("sp1"))
    subplots: dict[SubplotId, Subplot] = field(default_factory=lambda: {"sp1": Subplot("sp1")})
    entries: dict[EntryId, Entry] = field(default_factory=dict)
    series: dict[SeriesId, Series] = field(default_factory=dict)
    palette: str = "crayons"
    title: str = ""
    width: int = 1000
    height: int = 650
    counters: dict[str, int] = field(default_factory=lambda: {"sp": 1, "e": 0, "s": 0})
    legacy_axes: bool = False

    # -- ids ------------------------------------------------------------
    def new_id(self, prefix: Literal["sp", "e", "s"]) -> str:
        """Monotonic, never reused. Deterministic ids keep ``.plotdata``
        diffable and tests reproducible in a way ``uuid4`` would not."""
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        return f"{prefix}{self.counters[prefix]}"

    # -- lookups --------------------------------------------------------
    @property
    def first_subplot(self) -> SubplotId:
        return G.leaves(self.layout)[0]

    def subplot_ids(self) -> list[SubplotId]:
        return G.leaves(self.layout)

    def subplot_of(self, entry_id: EntryId) -> SubplotId:
        for sid, sub in self.subplots.items():
            if entry_id in sub.legend.entries:
                return sid
        raise PlotError(f"entry {entry_id!r} is not in any subplot")

    def series_of(self, entry_id: EntryId) -> list[Series]:
        entry = self.entries[entry_id]
        return [self.series[s] for s in entry.members]

    def colour_of(self, subplot_id: SubplotId, position: int) -> str:
        """The single colour this legend position resolves to -- what a
        group's own "top row" swatch shows in the schematic, the review
        list and ENTRY_DETAIL's "colour" property.

        Used as the "base" colour any non-graded representation shades
        from. A continuous palette has no one "correct" colour, so it
        resolves here to its midpoint sample -- see :func:`sample` and
        :meth:`group_member_colours` for where the *rest* of a continuous
        palette's gradient actually gets used.

        A ``show_all_plus_mean`` group is the one exception: every member
        already gets its own genuinely distinct colour (see
        :meth:`group_member_colours`), so the one thing left for "the
        group's own colour" to mean is the mean line actually drawn over
        them -- the group's slot itself never appears in the figure at all
        for this representation, only in resolving that one exception.
        """
        entry_id = self.subplots[subplot_id].legend.entries[position]
        entry = self.entries[entry_id]
        rep = getattr(entry, "representation", None)
        if isinstance(rep, ShowAllPlusMean):
            return rep.mean_colour
        return self.resolve_colour_slot(self.subplots[subplot_id].legend.colours[position], position)

    def resolve_colour_slot(self, slot: "ColourSlot", position: int) -> str:
        """The same resolution :meth:`colour_of` does, for a slot that may
        not be (or not yet be) sitting in ``self.subplots[...].legend`` --
        e.g. a hypothetical arrangement being *previewed* before commit."""
        if slot.continuous_palette is not None:
            return sample(get_palette(slot.continuous_palette), 1)[0]
        if slot.continuous_anchor is not None:
            return slot.continuous_anchor
        if slot.override is not None:
            return slot.override
        pal = get_palette(self.palette)
        return pal.at(slot.palette_index if slot.palette_index is not None else position)

    def group_member_colours(self, subplot_id: SubplotId, entry_id: EntryId) -> list[str]:
        """One colour per member of a group entry, in member order.

        If the entry's colour slot names a continuous palette, this is where
        its gradient actually gets spread across the members -- evenly
        sampled for however many there are right now, so it stays correct as
        the group gains or loses members. Otherwise this depends on the
        representation -- see :meth:`member_colours_for_slot`.
        """
        entry = self.entries[entry_id]
        position = self.subplots[subplot_id].legend.index_of(entry_id)
        slot = self.subplots[subplot_id].legend.colours[position]
        return self.member_colours_for_slot(slot, position, entry)

    def member_colours_for_slot(self, slot: "ColourSlot", position: int, entry: "GroupEntry") -> list[str]:
        """The same sequence :meth:`group_member_colours` computes, for a
        slot that may not be (or not yet be) the one actually sitting in
        ``self.subplots[...].legend`` -- e.g. a hypothetical arrangement
        being *previewed* before commit, mirroring :meth:`resolve_colour_slot`.

        A continuous palette always spreads its own gradient across the
        members, regardless of representation. A ``continuous_anchor``
        (what an uncustomised ``show_all_graded`` slot defaults to -- see
        ``_h_group_repr``) spreads a wide light-to-dark shading of that one
        anchor colour instead, wide enough to still read as a genuine
        gradient rather than shading. Otherwise:

        * ``show_all_graded``'s whole point is one colour, shaded into N
          distinct lightness steps -- an explicitly-picked discrete colour
          shades *itself*, not some other colour a sequence would pick.
        * ``show_all_plus_mean`` (or a continuous default not yet assigned)
          instead gets N genuinely distinct picks from a discrete palette,
          starting from wherever this position's own colour already sits in
          it -- shading one colour there reads as a solid, shaded blob once
          members overlap, exactly what show_all_graded's *own* discrete
          case does not want either, since there the shading is the point.
        """
        n = len(entry.members)
        if slot.continuous_palette is not None:
            colours = sample(get_palette(slot.continuous_palette), n)
        elif slot.continuous_anchor is not None:
            colours = grade(slot.continuous_anchor, n, span=_GRADED_DISCRETE_SPAN)
        elif isinstance(entry.representation, ShowAllGraded):
            base = self.resolve_colour_slot(slot, position)
            colours = grade(base, n, span=_GRADED_DISCRETE_SPAN)
        else:
            pal = get_palette(self.palette)
            base_index = slot.palette_index if slot.palette_index is not None else position
            if slot.override is not None:
                located = _locate_in_palette(slot.override)
                pal, base_index = located if located is not None else (get_palette(DEFAULT_PALETTE), 0)
            colours = [pal.at(base_index + i) for i in range(n)]

        overrides = entry.member_colours if isinstance(entry, GroupEntry) else {}
        return [overrides.get(m, c) for m, c in zip(entry.members, colours)]

    def total_points(self) -> int:
        return sum(len(s.x) for s in self.series.values())

    def is_empty(self) -> bool:
        return not any(self.subplots[s].legend.entries for s in self.subplot_ids())

    def find_duplicate(self, source: SourceRef, subplot_id: SubplotId) -> Series | None:
        """An identical (file, column) already in *this* subplot, if any.

        Scoped to the subplot deliberately: the same reference trace in two
        panels is a legitimate thing to want, whereas twice on one axis is
        almost always a misclick.
        """
        wanted = source.key
        for entry_id in self.subplots[subplot_id].legend.entries:
            for series in self.series_of(entry_id):
                if series.source.key == wanted:
                    return series
        return None

    # -- editing --------------------------------------------------------
    def add_subplot(self, from_subplot: SubplotId, direction: G.Direction) -> SubplotId:
        new_id = self.new_id("sp")
        self.layout = G.grow(self.layout, from_subplot, direction, new_id)
        self.subplots[new_id] = Subplot(new_id)
        return new_id

    def drop_empty_subplots(self, keep: Iterable[SubplotId] = ()) -> None:
        """Remove subplots holding nothing, unless pinned or explicitly kept.

        This is what makes the reverse arrow work: moving a dataset back out
        of a just-created subplot empties it, and it disappears, leaving the
        layout exactly as it was.
        """
        protected = set(keep)
        for sid in list(self.subplot_ids()):
            if sid in protected or self.subplots[sid].pinned:
                continue
            if not self.subplots[sid].is_empty:
                continue
            if len(self.subplot_ids()) == 1:
                continue  # never leave a figure with no axes at all
            self.layout = G.remove(self.layout, sid)
            del self.subplots[sid]

    def add_paired_group(
        self, subplot_id: SubplotId, label: str, pairing: Pairing,
        *, representation: GroupRepr | None = None,
    ) -> str:
        entry_id = self.new_id("e")
        entry = GroupEntry(
            entry_id, label, pairing.members, representation or ShowAllGraded(),
            LineStyle(mode="markers"), pairing=pairing,
        )
        self.validate_pairing(subplot_id, entry, allow_incomplete=True)
        self.add_entry(subplot_id, entry)
        self.subplots[subplot_id].geometry = GEOMETRY[pairing.mode]
        return entry_id

    def validate_pairing(
        self, subplot_id: SubplotId, group: GroupEntry, *, allow_incomplete: bool = False,
    ) -> None:
        config = group.pairing
        if config is None:
            raise PlotError("Choose a Cartesian or Polar group representation.")
        if group.members != config.members or len(set(group.members)) != len(group.members):
            raise PlotError("Each source must appear exactly once in the group's pair assignments.")
        expected = None
        for pair in config.pairs:
            if not pair.first or not pair.second:
                if allow_incomplete and pair.members:
                    continue
                source_index = 2 if pair.first else 1
                missing_slot = SLOTS[config.mode][config.mapping.index(source_index)]
                label = self.series[pair.members[0]].label if pair.members else group.label
                raise PlotError(f"{label} needs its {missing_slot} partner.")
            first, second = (self.series[sid] for sid in pair.members)
            check_pair(config, pair, first, second)
            current = signature(config, first, second)
            if expected is not None and current != expected:
                raise PlotError("All pairs in a group must use the same quantities, slots and units.")
            if isinstance(group.representation, ShowAllPlusMean) and first.x_axis.quantity != "time":
                raise PlotError("A paired mean requires time.")
            expected = current
        for other_id in self.subplots[subplot_id].legend.entries:
            if other_id == group.id:
                continue
            other = self.entries[other_id]
            if not isinstance(other, GroupEntry) or other.pairing is None:
                raise PlotError("Place Cartesian or Polar groups in a separate subplot from ordinary traces.")
            complete = other.pairing.complete_pair()
            if other.pairing.mode != config.mode or (
                complete and expected is not None
                and signature(other.pairing, *(self.series[sid] for sid in complete.members)) != expected
            ):
                raise PlotError("Groups in one subplot must use the same representation, variables, slots and units.")

    def subplot_series(self, subplot_id: SubplotId, right: bool | None = None) -> list[Series]:
        sub = self.subplots[subplot_id]
        return [
            series
            for entry_id in sub.legend.entries
            if right is None or sub.side(entry_id) == right
            for series in self.series_of(entry_id)
        ]

    def axis_destination(self, subplot_id: SubplotId, incoming: Sequence[Series]) -> bool:
        """Choose a compatible side, or report why this overlay cannot fit."""
        existing = self.subplot_series(subplot_id)
        x_keys = {s.x_axis.axis_key for s in (*existing, *incoming)}
        y_keys = {s.y_axis.axis_key for s in incoming}
        existing_y = {s.y_axis.axis_key for s in existing}
        if len(x_keys) > 1:
            raise PlotError("X units differ. Choose a different subplot.")
        if len(y_keys) != 1:
            raise PlotError("Use a Cartesian or Polar group for different Y units.")
        if len(existing_y | y_keys) > 2:
            raise PlotError("This subplot already has two Y units. Choose a different subplot.")
        for right in (False, True):
            if y_keys & {s.y_axis.axis_key for s in self.subplot_series(subplot_id, right)}:
                return right
        if not self.subplot_series(subplot_id, False):
            return False
        if not self.subplot_series(subplot_id, True):
            return True
        raise PlotError("Both Y axes are occupied. Merge the axes or choose a different subplot.")

    def set_y_side(self, subplot_id: SubplotId, entry_id: EntryId, right: bool) -> None:
        sub = self.subplots[subplot_id]
        incoming = self.series_of(entry_id)
        keys = {s.y_axis.axis_key for s in incoming}
        for other in sub.legend.entries:
            if other != entry_id and sub.side(other) == right:
                keys.update(s.y_axis.axis_key for s in self.series_of(other))
        if len(keys) != 1:
            raise PlotError("Y units differ on this side. Move the entry to a compatible axis.")
        if right:
            sub.right_entries.add(entry_id)
        else:
            sub.right_entries.discard(entry_id)
        self.refresh_y_axes(subplot_id)

    def swap_y_axes(self, subplot_id: SubplotId) -> None:
        sub = self.subplots[subplot_id]
        if sub.right_entries and len(sub.right_entries) < len(sub.legend.entries):
            sub.right_entries = set(sub.legend.entries) - sub.right_entries
            sub.y_title, sub.right_title = sub.right_title, sub.y_title

    def refresh_y_axes(self, subplot_id: SubplotId, *, collapse: bool = False) -> None:
        sub = self.subplots[subplot_id]
        if sub.geometry != "xy":
            return
        if collapse and sub.right_entries == set(sub.legend.entries):
            sub.right_entries.clear()
        for right, attribute in ((False, "y_title"), (True, "right_title")):
            variables = [s.y_axis for s in self.subplot_series(subplot_id, right)]
            names = list(dict.fromkeys(v.label for v in variables))
            if len(names) > 1 and variables[0].unit:
                quantities = list(dict.fromkeys(v.label.split(" (", 1)[0] for v in variables))
                label = f"{' / '.join(quantities)} ({variables[0].unit})"
            else:
                label = names[0] if names else ""
            setattr(sub, attribute, label)

    def add_entry(self, subplot_id: SubplotId, entry: Entry, position: int | None = None) -> None:
        sub = self.subplots[subplot_id]
        if not sub.legend.entries and isinstance(entry, SeriesEntry):
            series = self.series.get(entry.series)
            if series is not None:
                if series.x_variable and sub.x_title == "Time (ns)":
                    sub.x_title = series.x_axis.label
                if series.y_variable and not sub.y_title:
                    sub.y_title = series.y_axis.label
        self.entries[entry.id] = entry
        legend = sub.legend
        legend.insert(len(legend) if position is None else position, entry.id)

    def remove_entry(self, entry_id: EntryId, *, drop_series: bool = True) -> Entry:
        """Pop an entry out of its subplot's legend entirely.

        Returns the popped entry object -- ``drop_series=False`` keeps its
        member ``Series`` alive in ``self.series`` (just orphaned from any
        entry) and hands back the entry itself, same id and representation
        intact, so a caller relocating it whole (rather than deleting it)
        can reinsert the identical object elsewhere via :meth:`add_entry`.
        """
        subplot_id = self.subplot_of(entry_id)
        entry = self.entries.pop(entry_id)
        self.subplots[subplot_id].legend.remove(entry_id)
        self.subplots[subplot_id].right_entries.discard(entry_id)
        if drop_series:
            for sid in entry.members:
                self.series.pop(sid, None)
        return entry

    def demote_if_single_member(self, entry_id: EntryId) -> None:
        """A group reduced to one member is not a group; replace it in place.

        Keeps the same ``entry_id`` -- and so the same legend position and
        colour slot -- by simply swapping what ``self.entries[entry_id]``
        maps to, from a ``GroupEntry`` to a ``SeriesEntry``. No-op for
        anything that is not currently a one-member group (in particular,
        never demotes a plain ``SeriesEntry`` further).
        """
        entry = self.entries.get(entry_id)
        if isinstance(entry, GroupEntry) and entry.pairing is None and len(entry.members) == 1:
            self.entries[entry_id] = SeriesEntry(
                id=entry_id, label=entry.label, series=entry.members[0], style=entry.style,
            )

    def group(self, subplot_id: SubplotId, target: EntryId, incoming: EntryId, label: str = "") -> EntryId:
        """Fold ``incoming`` into ``target``, creating a group if needed."""
        legend = self.subplots[subplot_id].legend
        sub = self.subplots[subplot_id]
        if sub.side(target) != sub.side(incoming):
            raise PlotError("Move both entries to the same Y axis before grouping.")
        right = sub.side(target)
        sub.right_entries.discard(incoming)
        moving = self.entries.pop(incoming)
        legend.remove(incoming)
        existing = self.entries[target]

        if isinstance(existing, GroupEntry):
            existing.members.extend(moving.members)
            return existing.id

        merged = GroupEntry(
            id=self.new_id("e"),
            label=label or _common_label(existing.label, moving.label),
            members=[*existing.members, *moving.members],
        )
        position = legend.index_of(target)
        legend.remove(target)
        del self.entries[target]
        self.entries[merged.id] = merged
        legend.insert(position, merged.id)
        if right:
            sub.right_entries.remove(target)
            sub.right_entries.add(merged.id)
        return merged.id

    # -- snapshots ------------------------------------------------------
    def copy(self) -> "PlotSpec":
        """A snapshot for the builder's placement transaction.

        Structure is copied; ``Series`` (and their arrays) are shared, since
        they are immutable in practice. That makes a whole-spec snapshot
        cheaper than writing an inverse for every edit -- and exactly correct,
        which inverses are easy to get subtly wrong.
        """
        return PlotSpec(
            layout=self.layout,  # the tree is frozen all the way down
            subplots={k: v.copy() for k, v in self.subplots.items()},
            entries={k: _copy_entry(v) for k, v in self.entries.items()},
            series=dict(self.series),
            palette=self.palette,
            title=self.title,
            width=self.width,
            height=self.height,
            counters=dict(self.counters),
            legacy_axes=self.legacy_axes,
        )

    # -- validation -----------------------------------------------------
    def validate(self) -> None:
        """Refuse anything that would render as a misleading or broken figure."""
        if self.is_empty():
            raise PlotError("nothing to plot: no subplot has any data")

        tree_ids, spec_ids = set(self.subplot_ids()), set(self.subplots)
        if tree_ids != spec_ids:
            raise PlotError(f"layout tree and subplots disagree: {tree_ids ^ spec_ids}")

        for sid in self.subplot_ids():
            legend = self.subplots[sid].legend
            if len(legend.entries) != len(legend.colours):
                raise PlotError(f"{sid}: {len(legend.entries)} entries but {len(legend.colours)} colours")
            for entry_id in legend.entries:
                entry = self.entries.get(entry_id)
                if entry is None:
                    raise PlotError(f"{sid}: legend names unknown entry {entry_id!r}")
                if not entry.members:
                    raise PlotError(f"{entry_id!r} has no series")
                missing = [s for s in entry.members if s not in self.series]
                if missing:
                    raise PlotError(f"{entry_id!r} names unknown series {missing}")
                if isinstance(entry, GroupEntry):
                    if entry.pairing:
                        self.validate_pairing(sid, entry)
                    else:
                        self._validate_group(entry)

            sub = self.subplots[sid]
            ordinary = all(not getattr(self.entries[eid], "pairing", None) for eid in legend.entries)
            if ordinary and not self.legacy_axes:
                series = self.subplot_series(sid)
                if (sub.right_entries or any(s.x_variable for s in series)) and len(
                    {s.x_axis.axis_key for s in series}
                ) > 1:
                    raise PlotError(f"{sid}: X axis mixes incompatible units.")
                for right in (False, True):
                    side = self.subplot_series(sid, right)
                    if (sub.right_entries or any(s.y_variable for s in side)) and len(
                        {s.y_axis.axis_key for s in side}
                    ) > 1:
                        raise PlotError(f"{sid}: Y axis mixes incompatible units.")

    def _validate_group(self, entry: GroupEntry) -> None:
        members = [self.series[s] for s in entry.members]
        kinds = {(m.source.kind, m.source.value_column, m.y_label) for m in members}
        if len(kinds) > 1 and not isinstance(entry.representation, ShowAllGraded):
            raise PlotError(
                f"group {entry.label!r} mixes incompatible data {sorted(kinds)}. "
                "A mean or an envelope over two different quantities is meaningless."
            )
        if entry.representation.kind in NEEDS_COMMON_GRID:
            strides = {round(m.stride.ns, 12) for m in members}
            if len(strides) > 1:
                raise PlotError(
                    f"group {entry.label!r} draws a {entry.representation.kind} but its members are "
                    f"sampled at {sorted(strides)} ns. Harmonise them to the coarsest first, or use "
                    "show_all_graded, which needs no derived statistic."
                )


def _copy_entry(entry: Entry) -> Entry:
    if isinstance(entry, GroupEntry):
        return replace(entry, members=list(entry.members))
    return replace(entry)


def _common_label(a: str, b: str) -> str:
    """A default group name: the labels' shared prefix, tidied."""
    shared = ""
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        shared += ca
    shared = shared.rstrip(" _-/.")
    return shared or "group"
