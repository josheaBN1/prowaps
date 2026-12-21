"""Mean, min and max over a group's members.

Two rules keep the derived lines honest.

**Align on physical time, never on row index.** Members may come from
different systems, different experiments, and trajectories written at different
sampling rates. Zipping them by row would quietly pair 12 ns of one replicate
with 30 ns of another whenever their traces started at different times or
were strided differently. Everything here bins onto a common ``(t0,
stride_ns)`` grid and refuses samples that do not land on it.

**Never fabricate a value.** The statistics are defined only where *every*
member has data, so the mean stops at the shortest member rather than
continuing as a mean over a shrinking population -- which looks like a real
feature of the data and is not. Carrying a member's last value forward is not
offered at all; it invents samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from ..core import PlotError
from .model import Series

#: How far off its grid point a sample may sit before alignment is refused,
#: as a fraction of the stride. Catches the phase offset you get when two
#: traces are strided from different starting frames.
MAX_GRID_OFFSET = 0.25

DerivedKind = Literal["mean", "min", "max"]


@dataclass(eq=False)
class DerivedSeries:
    """A statistic over a group, on the group's common time grid."""

    id: str
    entry: str
    kind: DerivedKind
    x: np.ndarray
    y: np.ndarray
    n_members: int
    t0_ns: float
    stride_ns: float


def common_grid(members: Sequence[Series]) -> tuple[float, float]:
    """The ``(t0, stride_ns)`` every member of a group must land on."""
    if not members:
        raise PlotError("cannot derive statistics over an empty group")
    strides = {round(m.stride.ns, 12) for m in members}
    if len(strides) > 1:
        raise PlotError(
            f"group members are sampled at {sorted(strides)} ns; harmonise them to the "
            "coarsest before deriving a mean or an envelope"
        )
    stride = strides.pop()
    if stride <= 0:
        raise PlotError(f"group stride must be positive, got {stride}")
    starts = [float(m.x[0]) for m in members if len(m.x)]
    if not starts:
        raise PlotError("every member of this group is empty")
    return min(starts), stride


def align(members: Sequence[Series]) -> tuple[np.ndarray, np.ndarray]:
    """Members as one ``(n_members, n_points)`` array on a shared time grid.

    Missing samples are ``NaN``. Raises if any member's samples do not sit on
    the grid -- that means the traces are out of phase and any statistic over
    them would be comparing different moments in time.
    """
    t0, stride = common_grid(members)

    indices = []
    for m in members:
        if not len(m.x):
            raise PlotError(f"{m.label!r} has no data")
        idx = np.rint((m.x - t0) / stride).astype(int)
        offset = np.abs(m.x - (t0 + idx * stride))
        worst = float(offset.max()) if len(offset) else 0.0
        if worst > MAX_GRID_OFFSET * stride:
            raise PlotError(
                f"{m.label!r} is out of phase with the rest of its group: a sample sits "
                f"{worst:g} ns off the {stride:g} ns grid (limit {MAX_GRID_OFFSET:.0%}). "
                "The members were strided from different starting frames."
            )
        if idx.min() < 0:
            raise PlotError(f"{m.label!r} starts before the group's own grid origin")
        indices.append(idx)

    n_points = max(int(i.max()) + 1 for i in indices)
    values = np.full((len(members), n_points), np.nan, dtype=float)
    for row, (m, idx) in enumerate(zip(members, indices)):
        values[row, idx] = m.y
    grid = t0 + np.arange(n_points, dtype=float) * stride
    return grid, values


def derive(entry_id: str, members: Sequence[Series], kinds: Sequence[DerivedKind] = ("mean", "min", "max")) -> dict[DerivedKind, DerivedSeries]:
    """Statistics over a group, defined only where every member has data."""
    grid, values = align(members)
    t0, stride = common_grid(members)

    complete = ~np.isnan(values).any(axis=0)
    if not complete.any():
        raise PlotError(
            f"group {entry_id!r}: its members never overlap in time, so no mean, minimum "
            "or maximum is defined anywhere"
        )
    x = grid[complete]
    block = values[:, complete]

    fns = {"mean": block.mean, "min": block.min, "max": block.max}
    return {
        kind: DerivedSeries(
            id=f"d_{entry_id}_{kind}",
            entry=entry_id,
            kind=kind,
            x=x,
            y=fns[kind](axis=0),
            n_members=len(members),
            t0_ns=t0,
            stride_ns=stride,
        )
        for kind in kinds
    }


def truncated_by(members: Sequence[Series]) -> str | None:
    """Which member ends first, if the group is ragged. For a UI note."""
    ends = [(float(m.x[-1]), m.label) for m in members if len(m.x)]
    if len({e for e, _ in ends}) <= 1:
        return None
    return min(ends)[1]
