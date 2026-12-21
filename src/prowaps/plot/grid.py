"""The subplot arrangement, as a weighted guillotine tree.

The builder lets you grow a new subplot in a direction: from the subplot you
are in, press an arrow toward an edge with nothing on the other side and a
new subplot appears there, everything else shrinking to keep the figure
filled. That has to land on something plotly's ``make_subplots(rows, cols,
specs=...)`` can express, which is a rectangular grid with row/column spans.

The structure here is an n-ary **guillotine** (recursive-slicing) tree: a leaf
is one subplot, a split divides its box among ordered children either
side-by-side (``"h"``) or stacked (``"v"``). Every arrangement it can build is
hole-free and expressible as a spanned grid.

**The grow rule.** The new subplot always takes exactly the cross-axis extent
of the subplot you grew from, out of that subplot's own band::

    +-----+          +---+---+
    |  A  |          | A | C |   Right from A -> C has A's height only.
    +-----+   ==>    +---+---+
    |  B  |          |  B    |   B's full-width band is untouched.
    +-----+          +-------+

Two cases implement it, and both are needed. If the leaf's own parent already
splits along the grow axis, append a sibling to it -- every child of an
``"h"`` split has that split's full height, so the new one gets exactly the
grower's cross extent. Otherwise wrap the leaf in a fresh split, halving its
rectangle. A rule that always inserted at the root could never reach a 2x2;
one that always spanned the full new row could not either.

**Reverse is not undo.** Pressing the opposite arrow is an ordinary forward
move; the vacated leaf is then garbage-collected and the tree is structurally
identical to before, weights included. That also behaves correctly when the
user wanders back by a longer route, which an undo stack would not.

**Weights are ``Fraction``, not ``float``, and that is load-bearing.**
:func:`to_grid` finds the distinct cell edges by exact equality. In floats,
``1/3 + 1/3`` reached down two different branches does not compare equal to
the remaining third, so the edge set explodes and you get a grid of slivers
instead of three columns. Conversion to float happens once, on the way out.

**What this cannot build.** Only slicing dissections. Every arrangement of up
to four subplots is reachable; the smallest that is not has five -- the
pinwheel (``AAB / CEB / CDD``), which plotly could express but no sequence of
grows can reach. That is a documented limit, not a bug to route around.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator, Literal, Union

from ..core import PlotError

Axis = Literal["h", "v"]
Direction = Literal["up", "down", "left", "right"]

AXIS_OF: dict[str, Axis] = {"left": "h", "right": "h", "up": "v", "down": "v"}
OPPOSITE: dict[str, Direction] = {"left": "right", "right": "left", "up": "down", "down": "up"}
_BEFORE = {"left": True, "up": True, "right": False, "down": False}

#: A sanity ceiling on the derived grid. Unreachable with a sane number of
#: subplots, so tripping it means the edge arithmetic went wrong -- better a
#: loud error than a figure silently made of slivers.
MAX_CELLS = 64

_HALF = (Fraction(1, 2), Fraction(1, 2))


@dataclass(frozen=True)
class Leaf:
    """One subplot."""

    subplot: str


@dataclass(frozen=True)
class Split:
    """An ordered division of a box: left-to-right (``h``) or top-to-bottom (``v``)."""

    axis: Axis
    children: tuple["Node", ...]
    weights: tuple[Fraction, ...]

    def __post_init__(self) -> None:
        if len(self.children) != len(self.weights):
            raise PlotError("split has a different number of children and weights")
        if len(self.children) < 2:
            raise PlotError("a split needs at least two children; collapse it instead")


Node = Union[Leaf, Split]


@dataclass(frozen=True)
class Rect:
    """A box in the unit square. ``y`` runs **downward** from 0 at the top,
    matching plotly's row 1 = top convention."""

    x0: Fraction
    x1: Fraction
    y0: Fraction
    y1: Fraction

    @property
    def centre_x(self) -> Fraction:
        return (self.x0 + self.x1) / 2

    @property
    def centre_y(self) -> Fraction:
        return (self.y0 + self.y1) / 2


UNIT = Rect(Fraction(0), Fraction(1), Fraction(0), Fraction(1))


# ----------------------------------------------------------------------
# Inspection
# ----------------------------------------------------------------------
def leaves(node: Node) -> list[str]:
    """Every subplot id, in tree reading order."""
    return list(_walk(node))


def _walk(node: Node) -> Iterator[str]:
    if isinstance(node, Leaf):
        yield node.subplot
        return
    for child in node.children:
        yield from _walk(child)


def uniform(n: int) -> tuple[Fraction, ...]:
    return tuple(Fraction(1, n) for _ in range(n))


def normalise(node: Node) -> Node:
    """Flatten same-axis nesting and collapse one-child splits.

    Two nested ``h`` splits and one three-way ``h`` split describe the same
    picture; keeping only the flat form means structural equality means what
    it looks like it means.
    """
    if isinstance(node, Leaf):
        return node

    kids: list[Node] = []
    weights: list[Fraction] = []
    for child, w in zip(node.children, node.weights):
        child = normalise(child)
        if isinstance(child, Split) and child.axis == node.axis:
            inner = sum(child.weights)
            for gc, gw in zip(child.children, child.weights):
                kids.append(gc)
                weights.append(w * gw / inner)
        else:
            kids.append(child)
            weights.append(w)

    if len(kids) == 1:
        return kids[0]
    total = sum(weights)
    return Split(node.axis, tuple(kids), tuple(w / total for w in weights))


def rects(node: Node, box: Rect = UNIT) -> dict[str, Rect]:
    """Exact rectangle per subplot, in Fractions."""
    if isinstance(node, Leaf):
        return {node.subplot: box}

    out: dict[str, Rect] = {}
    total = sum(node.weights)
    if node.axis == "h":
        span, edge = box.x1 - box.x0, box.x0
        for child, w in zip(node.children, node.weights):
            nxt = edge + span * w / total
            out.update(rects(child, Rect(edge, nxt, box.y0, box.y1)))
            edge = nxt
    else:
        span, edge = box.y1 - box.y0, box.y0
        for child, w in zip(node.children, node.weights):
            nxt = edge + span * w / total
            out.update(rects(child, Rect(box.x0, box.x1, edge, nxt)))
            edge = nxt
    return out


def neighbour(node: Node, subplot: str, direction: Direction) -> str | None:
    """The subplot immediately ``direction`` of ``subplot``, or ``None``.

    ``None`` means that edge of ``subplot`` is an edge of the whole figure,
    which is exactly the condition under which an arrow press grows instead
    of moving -- in a guillotine tree the two tests cannot disagree.
    """
    boxes = rects(node)
    if subplot not in boxes:
        raise PlotError(f"no subplot {subplot!r} in this layout (have {sorted(boxes)})")
    me = boxes[subplot]

    touching: list[tuple[str, Rect]] = []
    for name, other in boxes.items():
        if name == subplot:
            continue
        if direction == "right" and other.x0 != me.x1:
            continue
        if direction == "left" and other.x1 != me.x0:
            continue
        if direction == "down" and other.y0 != me.y1:
            continue
        if direction == "up" and other.y1 != me.y0:
            continue
        if AXIS_OF[direction] == "h":
            overlaps = other.y0 < me.y1 and other.y1 > me.y0
        else:
            overlaps = other.x0 < me.x1 and other.x1 > me.x0
        if overlaps:
            touching.append((name, other))

    if not touching:
        return None
    # Several may touch; take the one straddling this subplot's centre-line,
    # so repeated presses track a consistent lane rather than drifting.
    centre = me.centre_y if AXIS_OF[direction] == "h" else me.centre_x
    for name, other in touching:
        lo, hi = (other.y0, other.y1) if AXIS_OF[direction] == "h" else (other.x0, other.x1)
        if lo <= centre < hi:
            return name
    return touching[0][0]


def can_grow(node: Node, subplot: str, direction: Direction) -> bool:
    """Would an arrow press here create a subplot rather than move into one?"""
    return neighbour(node, subplot, direction) is None


# ----------------------------------------------------------------------
# Mutation (all pure -- a new tree is returned)
# ----------------------------------------------------------------------
def grow(node: Node, subplot: str, direction: Direction, new_id: str) -> Node:
    """Add ``new_id`` immediately ``direction`` of ``subplot``.

    Only meaningful when :func:`can_grow` holds; growing into an occupied
    direction raises rather than producing an arrangement the arrow keys
    could not undo.
    """
    if new_id in leaves(node):
        raise PlotError(f"subplot id {new_id!r} is already in this layout")
    if not can_grow(node, subplot, direction):
        occupant = neighbour(node, subplot, direction)
        raise PlotError(
            f"cannot grow {direction} from {subplot!r}: {occupant!r} is already there "
            "(move into it instead)"
        )
    grown = _grow(node, subplot, AXIS_OF[direction], _BEFORE[direction], new_id)
    if grown is None:
        raise PlotError(f"no subplot {subplot!r} in this layout")
    return normalise(grown)


def _grow(node: Node, subplot: str, axis: Axis, before: bool, new_id: str) -> Node | None:
    if isinstance(node, Leaf):
        # Reached with no parent that splits along `axis` -- so wrap, which
        # halves this leaf's own rectangle and gives the newcomer the other
        # half. Its cross extent is therefore exactly the grower's.
        if node.subplot != subplot:
            return None
        pair = (Leaf(new_id), node) if before else (node, Leaf(new_id))
        return Split(axis, pair, _HALF)

    if node.axis == axis:
        for i, child in enumerate(node.children):
            if isinstance(child, Leaf) and child.subplot == subplot:
                # The parent already slices along this axis, so every child
                # shares its full cross extent. Appending is enough, and
                # since growing only happens at an outer edge, "the far end"
                # is adjacent to the grower.
                kids = list(node.children)
                kids.insert(i if before else i + 1, Leaf(new_id))
                return Split(axis, tuple(kids), uniform(len(kids)))

    for i, child in enumerate(node.children):
        rewritten = _grow(child, subplot, axis, before, new_id)
        if rewritten is not None:
            kids = list(node.children)
            kids[i] = rewritten
            return Split(node.axis, tuple(kids), node.weights)
    return None


def remove(node: Node, subplot: str) -> Node | None:
    """Drop a subplot, collapsing whatever that empties.

    Surviving siblings keep their weight *ratios* (rather than being reset to
    uniform), so a hand-tuned layout is not silently flattened by deleting an
    unrelated subplot. Uniform weights renormalise to uniform, which is what
    makes an arrow press exactly reversible.

    Returns ``None`` if that was the last subplot.
    """
    if subplot not in leaves(node):
        raise PlotError(f"no subplot {subplot!r} in this layout")
    pruned = _remove(node, subplot)
    return normalise(pruned) if pruned is not None else None


def _remove(node: Node, subplot: str) -> Node | None:
    if isinstance(node, Leaf):
        return None if node.subplot == subplot else node

    kids: list[Node] = []
    weights: list[Fraction] = []
    for child, w in zip(node.children, node.weights):
        kept = _remove(child, subplot)
        if kept is not None:
            kids.append(kept)
            weights.append(w)

    if not kids:
        return None
    if len(kids) == 1:
        return kids[0]
    total = sum(weights)
    return Split(node.axis, tuple(kids), tuple(w / total for w in weights))


# ----------------------------------------------------------------------
# Handing it to plotly
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    """One subplot's placement in the derived grid. 1-based, plotly's convention."""

    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1


@dataclass(frozen=True)
class GridSpec:
    """Everything ``make_subplots`` needs, derived from a tree."""

    rows: int
    cols: int
    row_heights: tuple[float, ...]
    column_widths: tuple[float, ...]
    cells: dict[str, Cell]

    def specs(self) -> list[list[dict | None]]:
        """plotly's ``specs=`` grid: the anchor cell carries the spans, the
        cells it covers are ``None``."""
        out: list[list[dict | None]] = [[None] * self.cols for _ in range(self.rows)]
        for cell in self.cells.values():
            out[cell.row - 1][cell.col - 1] = {"rowspan": cell.rowspan, "colspan": cell.colspan}
        return out


def to_grid(node: Node) -> GridSpec:
    """Derive the spanned grid for a tree.

    Cell boundaries are wherever *any* subplot has an edge, so a subplot
    stretching across several of them gains a span. Exact Fraction equality
    is what keeps that edge set as small as the picture actually needs.
    """
    boxes = rects(node)
    xs = sorted({e for r in boxes.values() for e in (r.x0, r.x1)})
    ys = sorted({e for r in boxes.values() for e in (r.y0, r.y1)})
    rows, cols = len(ys) - 1, len(xs) - 1

    if rows * cols > MAX_CELLS:
        raise PlotError(
            f"layout derived a {rows}x{cols} grid for {len(boxes)} subplot(s), over the "
            f"{MAX_CELLS}-cell ceiling. That is an arithmetic bug, not a real layout."
        )

    cells = {
        name: Cell(
            row=ys.index(r.y0) + 1,
            col=xs.index(r.x0) + 1,
            rowspan=ys.index(r.y1) - ys.index(r.y0),
            colspan=xs.index(r.x1) - xs.index(r.x0),
        )
        for name, r in boxes.items()
    }
    return GridSpec(
        rows=rows,
        cols=cols,
        row_heights=tuple(float(ys[i + 1] - ys[i]) for i in range(rows)),
        column_widths=tuple(float(xs[i + 1] - xs[i]) for i in range(cols)),
        cells=cells,
    )


# ----------------------------------------------------------------------
# Serialisation (Fractions survive the round trip as "1/2" strings)
# ----------------------------------------------------------------------
def to_json(node: Node) -> dict:
    if isinstance(node, Leaf):
        return {"type": "leaf", "subplot": node.subplot}
    return {
        "type": "split",
        "axis": node.axis,
        "weights": [str(w) for w in node.weights],
        "children": [to_json(c) for c in node.children],
    }


def from_json(obj: dict) -> Node:
    if obj["type"] == "leaf":
        return Leaf(obj["subplot"])
    if obj["type"] != "split":
        raise PlotError(f"unknown layout node type {obj.get('type')!r}")
    return Split(
        axis=obj["axis"],
        children=tuple(from_json(c) for c in obj["children"]),
        weights=tuple(Fraction(w) for w in obj["weights"]),
    )
