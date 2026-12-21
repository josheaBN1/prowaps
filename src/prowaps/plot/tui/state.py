"""What the plot builder knows at any moment.

Plain data. :mod:`prowaps.plot.tui.machine` transforms it, :mod:`render` draws
it, and neither the terminal nor the notebook backend appears anywhere in
either -- which is what lets the whole interface be tested as a string of key
presses with no display attached.

Screens fall into two groups, and the split decides one of the interface's
few genuinely ambiguous controls. On a **text** screen, Backspace deletes a
character and only ``Esc`` goes back. Everywhere else Backspace *is* Back, as
an alias for ``Esc``. The obvious alternative -- "Backspace goes back once the
buffer is empty" -- has a trap: the label prompt opens pre-filled with the
``.dat``'s name, so clearing it and pressing once more would silently throw
the screen away.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..catalogue import CatalogueDat, CatalogueExperiment
from ..model import Entry, PlotSpec, Series, SubplotId

if TYPE_CHECKING:
    from .mixed import MixedEdit


class Screen(str, Enum):
    EXPERIMENT_SELECT = "experiment_select"
    PATH_INPUT = "path_input"
    SOURCE_BROWSER = "source_browser"
    DAT_LIST = "dat_list"
    COLUMN_SELECT = "column_select"
    LABEL_PROMPT = "label_prompt"
    STRIDE_PROMPT = "stride_prompt"
    STRIDE_MATCH = "stride_match"
    SUBPLOT_PLACE = "subplot_place"
    LEGEND_PLACE = "legend_place"
    GROUP_LABEL = "group_label"
    GROUP_REPR = "group_repr"
    MIXED_GROUP = "mixed_group"
    MIXED_MAPPING = "mixed_mapping"
    REVIEW = "review"
    ENTRY_DETAIL = "entry_detail"
    COLOUR_PALETTE_LIST = "colour_palette_list"
    COLOUR_PICK = "colour_pick"
    MEMBER_LIST = "member_list"
    LEGEND_ORDER_CHOICE = "legend_order_choice"
    NAME_PROMPT = "name_prompt"
    DONE = "done"


#: Screens with a live text field: Backspace deletes, Esc goes back.
TEXT_SCREENS = frozenset({
    Screen.PATH_INPUT, Screen.LABEL_PROMPT, Screen.STRIDE_PROMPT,
    Screen.GROUP_LABEL, Screen.NAME_PROMPT,
})

#: What the arrow keys do, stated on every screen so it is never guesswork.
ARROW_MEANING = {
    Screen.EXPERIMENT_SELECT: "move the cursor",
    Screen.SOURCE_BROWSER: "move the cursor",
    Screen.DAT_LIST: "move the cursor",
    Screen.COLUMN_SELECT: "move the cursor",
    Screen.STRIDE_MATCH: "choose",
    Screen.SUBPLOT_PLACE: "move between subplots, or grow a new one",
    Screen.LEGEND_PLACE: "move in the legend, or join a group",
    Screen.GROUP_REPR: "choose how the group is drawn",
    Screen.MIXED_GROUP: "choose a representation or source",
    Screen.MIXED_MAPPING: "choose a value or move the selected value",
    Screen.REVIEW: "move the cursor; enter drills into an entry",
    Screen.ENTRY_DETAIL: "choose a property",
    Screen.COLOUR_PALETTE_LIST: "choose a palette",
    Screen.COLOUR_PICK: "choose a colour",
    Screen.MEMBER_LIST: "choose a member",
    Screen.LEGEND_ORDER_CHOICE: "choose",
}

RowKind = Literal["item", "action", "header", "disabled", "note"]


@dataclass
class Row:
    """One selectable (or not) line of a list screen."""

    key: str
    label: str
    detail: str = ""
    kind: RowKind = "item"
    marker: str = ""
    """A short text tag, rendered as ``[marker]`` -- a tick, an "x", an
    analysis-kind summary. Not a colour; see ``swatch`` for that."""
    swatch: str = ""
    """A hex colour to render as a filled block before the label. Distinct
    from ``marker`` so the two never collide -- a row can carry both."""
    bracket: str = ""
    """``""`` | ``"top"`` | ``"mid"`` | ``"bottom"`` -- this row's segment of
    a continuous vertical bracket denoting group membership, drawn in the
    left margin. ``"top"`` is the group's own summary row; every member
    row is ``"mid"`` except the last, which is ``"bottom"``. A plain glyph
    per row would not do -- two groups sitting back to back with nothing
    between them would read as one continuous bracket spanning both."""
    indent: int = 0
    payload: Any = None

    @property
    def selectable(self) -> bool:
        return self.kind in ("item", "action")


@dataclass
class Placement:
    """One add, member move, or entry move from preview through commit."""

    kind: Literal["add", "member", "entry"]
    label: str = ""
    dat: CatalogueDat | None = None
    experiment_name: str = ""
    experiment_root: Path | None = None
    columns: list[str] = field(default_factory=list)
    chosen: list[str] = field(default_factory=list)
    queue: list[str] = field(default_factory=list)
    column: str = ""
    stride: int = 1
    subplot: SubplotId = ""
    series: Series | None = None
    series_ids: list[str] = field(default_factory=list)
    entry: Entry | None = None
    colour_follows: bool = False
    original_colour: str | None = None
    origin_subplot: SubplotId = ""
    origin_position: int = -1
    origin_screen: Screen | None = None
    ladder_slot: int = 0
    ladder_right: bool | None = None
    split_y: bool = False
    origin_right: bool = False
    group_target: str = ""
    new_group: str = ""

    @property
    def relocating(self) -> bool:
        return self.kind != "add"


@dataclass
class BuilderState:
    """Everything the interface knows. Serialisable but for the numpy arrays."""

    screen: Screen = Screen.EXPERIMENT_SELECT
    spec: PlotSpec = field(default_factory=PlotSpec)
    experiments: list[CatalogueExperiment] = field(default_factory=list)
    discovered: list[Path] = field(default_factory=list)

    rows: list[Row] = field(default_factory=list)
    cursor: int = 0
    cursors: dict[str, int] = field(default_factory=dict)
    """Remembered cursor per screen, so returning to the browser lands where
    you left it rather than at the top."""

    text: str = ""
    text_hint: str = ""
    text_prefilled: bool = False
    """The field opened with a suggested value (a .dat's stem, the last plot
    name). Typing replaces it wholesale, the way a selected field behaves --
    the spec asks for a default that "can be cleared and a user input
    written", and making the user hold Backspace to do that is not it.
    Backspace edits the suggestion instead of discarding it."""

    placement: Placement | None = None
    mixed_edit: MixedEdit | None = None
    undo: list[PlotSpec] = field(default_factory=list)
    show_all: set[str] = field(default_factory=set)
    added: set[tuple[str, str]] = field(default_factory=set)
    """(dat path, column) pairs already in the plot, for the browser's tick."""
    last_added_subplot: SubplotId = ""
    """The subplot a fresh add last landed in -- SUBPLOT_PLACE starts the
    cursor there instead of always the first subplot, since the next
    dataset added is most often meant to join the one just added, not
    whichever happened to be first. Never touched by a relocation (change
    grouping/legend order already start in their own origin subplot)."""

    message: str = ""
    message_kind: Literal["info", "warn", "error"] = "info"

    highlighted_series: str = ""
    detail_entry: str = ""
    """Which entry ``ENTRY_DETAIL`` (and its sub-screens: colour, members,
    representation, legend order) is currently drilled into."""
    browsing_palette: str = ""
    """Which palette ``COLOUR_PICK`` is currently listing the colours of."""
    colour_target_member: str = ""
    """Set instead of editing ``detail_entry``'s own colour slot: a single
    member's series id, when COLOUR_PALETTE_LIST/COLOUR_PICK were reached
    from MEMBER_LIST's "c" key rather than ENTRY_DETAIL's "colour"
    property. Mutually exclusive with ``colour_target_mean`` -- at most one
    is set at a time, and both are cleared once the pick commits."""
    colour_target_mean: bool = False
    colour_target_scale: bool = False
    """Set instead of editing ``detail_entry``'s own colour slot: true when
    COLOUR_PALETTE_LIST/COLOUR_PICK are editing a ``show_all_plus_mean``
    group's ``mean_colour`` instead, reached from ENTRY_DETAIL's "mean
    colour" property."""
    rename_target: str = ""
    """Which entry ``GROUP_LABEL`` is renaming, when reached from a detail
    screen rather than from forming a brand-new group."""

    plot_name: str = "plot"
    out_dir: Path | None = None
    written: list[Path] = field(default_factory=list)
    running: bool = True

    # -- cursor helpers -------------------------------------------------
    @property
    def row(self) -> Row | None:
        if 0 <= self.cursor < len(self.rows):
            return self.rows[self.cursor]
        return None

    def move_cursor(self, delta: int) -> None:
        """Step to the next selectable row, skipping headers and notes."""
        if not self.rows:
            return
        i = self.cursor
        for _ in range(len(self.rows)):
            i = (i + delta) % len(self.rows)
            if self.rows[i].selectable:
                self.cursor = i
                return

    def first_selectable(self, start: int = 0) -> int:
        for i in range(start, len(self.rows)):
            if self.rows[i].selectable:
                return i
        for i, row in enumerate(self.rows):
            if row.selectable:
                return i
        return 0

    def note(self, message: str, kind: Literal["info", "warn", "error"] = "info") -> None:
        self.message = message
        self.message_kind = kind

    def pending_new_group(self) -> str:
        return self.placement.new_group if self.placement is not None else ""

    # -- undo -----------------------------------------------------------
    def snapshot(self) -> None:
        """Record the spec before a committing transition.

        A whole-spec snapshot rather than an inverse per edit: the spec is
        small, its arrays are shared by reference, and inverses are exactly
        the kind of thing that is easy to get subtly wrong.
        """
        self.undo.append(self.spec.copy())

    def rollback(self) -> None:
        if self.undo:
            self.spec = self.undo.pop()

    def drop_snapshot(self) -> None:
        if self.undo:
            self.undo.pop()


# ----------------------------------------------------------------------
# Effects: the things the machine asks the runner to do
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class LoadCatalogue:
    path: str


@dataclass(frozen=True)
class LoadSeries:
    """Read a column of a ``.dat``. Deliberately an effect, not a call.

    File I/O inside ``dispatch`` would make the machine untestable without a
    filesystem; as an effect, a test can answer it with a fabricated series.
    """

    dat: CatalogueDat
    column: str
    stride: int
    label: str
    series_id: str
    experiment_name: str = ""
    experiment_root: Path | None = None


@dataclass(frozen=True)
class Generate:
    name: str
    out_dir: Path | None


@dataclass(frozen=True)
class Quit:
    pass


Effect = LoadCatalogue | LoadSeries | Generate | Quit


# ----------------------------------------------------------------------
# Events: key presses, and the answers to effects
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CatalogueLoaded:
    experiment: CatalogueExperiment


@dataclass(frozen=True)
class SeriesLoaded:
    series: Series


@dataclass(frozen=True)
class Failed:
    message: str


@dataclass(frozen=True)
class Written:
    paths: tuple[Path, ...]
