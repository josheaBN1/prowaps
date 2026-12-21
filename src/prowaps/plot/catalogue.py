"""What is available to plot, and how a ``.dat`` becomes a :class:`Series`.

This is the agnostic door. Hand it a ``.dat`` path, a value column and an
``ns_per_frame`` and you get a plottable series -- no experiment, no log, no
layout. Everything a experiment *adds* (recognising that a file is an RMSD,
showing the sele it used, knowing which trajectories fed it, matching strides
across differently-sampled runs) arrives as richer values in the same records,
supplied by ``experiment/catalogue.py`` one layer up.

Two things this layer deliberately does *not* do.

**It never defaults ``ns_per_frame``.** A cpptraj ``.dat`` holds only ``Frame``
and a value column, so the time axis exists only if the caller supplies the
sampling rate. Falling back to ``DEFAULT_NS_PER_FRAME`` would produce a
plausible, silently wrong x-axis for any run that used a different ``ntwx``
-- the exact failure ``core.units`` exists to prevent.

**It never requires an input trajectory to exist.** Deleting ``.nc`` files to
reclaim disk is routine and does not invalidate the ``.dat`` computed from
them. Only the ``.dat`` itself must be there.

A note for anyone grepping this layer for layout knowledge:
:class:`TrajectoryRole`'s values are *semantic labels about a trajectory*, not
path conventions. Nothing here knows that a file called ``prod.nc`` is a
production run -- that mapping lives in ``experiment/catalogue.py``, where layout
knowledge belongs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..core import PathLike, PlotError, frames_to_ns, read_dat, resolve_path
from .model import NcRef, Series, SourceRef, StrideSpec


class TrajectoryRole(str, Enum):
    """What a trajectory is, for filtering the browser."""

    PROD = "prod"
    EXTENSION = "extension"
    PREPROD = "preprod"
    CONCAT = "concat"
    STRIP = "strip"
    UNKNOWN = "unknown"


#: Readable axis labels per analysis kind. Like :class:`TrajectoryRole`, these
#: are *semantics of an analysis*, not path conventions -- nothing here knows
#: which file an RMSD came from, only that an RMSD is measured in angstroms.
#: A cpptraj ``.dat``'s column is named for the variable the script declared
#: (``rmsd_calc``), which is not something to put on an axis. An unrecognised
#: kind falls back to the column name, which is the honest answer.
AXIS_LABELS: dict[str, str] = {
    "rmsd": "RMSD (\u00c5)",
    "distance": "Distance (\u00c5)",
    "dihedral": "Dihedral (deg)",
    "chi1": "\u03c7\u2081 (deg)",
}


def axis_label(kind: str, column: str) -> str:
    if column.startswith("Dihedral ("):
        return column
    return AXIS_LABELS.get(kind, column)


#: Shown without asking. Preprods and individual extensions hide behind
#: "show all .ncs" -- an extension's data already reaches the plot through
#: the production trace it was concatenated onto, so listing them by default
#: shows the same ``.dat`` several times over.
DEFAULT_VISIBLE_ROLES = frozenset({TrajectoryRole.PROD, TrajectoryRole.CONCAT, TrajectoryRole.STRIP})


@dataclass(frozen=True)
class CatalogueDat:
    """One analysis output, with everything the file cannot say about itself."""

    path: Path
    ns_per_frame: float
    kind: str = "unknown"
    params: Mapping[str, Any] = field(default_factory=dict)
    columns: tuple[str, ...] = ()
    inputs_nc: tuple[NcRef, ...] = ()
    t0_ns: float = 0.0
    n_rows: int = 0
    system: str = ""
    ns_per_frame_source: str = "dat"
    simulation: str = ""

    @property
    def exists(self) -> bool:
        return self.path.exists()

    @property
    def stale(self) -> bool:
        """Was this ``.dat`` written before a trajectory it depends on changed?

        Cheap, and it catches a real class of error: editing a trajectory and
        forgetting to recompute the analysis over it.
        """
        if not self.exists:
            return False
        mine = self.path.stat().st_mtime
        for nc in self.inputs_nc:
            p = Path(nc.path)
            if nc.present and p.exists() and p.stat().st_mtime > mine:
                return True
        return False

    def describe(self) -> str:
        """``RMSD  sele=@CA ref=self:1`` -- the browser's second column."""
        if not self.params:
            return self.kind.upper()
        body = " ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.kind.upper()}  {body}"


@dataclass(frozen=True)
class CatalogueNc:
    """One trajectory and the analyses computed over it."""

    path: Path
    role: TrajectoryRole = TrajectoryRole.UNKNOWN
    ns_per_frame: float | None = None
    t0_ns: float | None = None
    present: bool = True
    dats: tuple[CatalogueDat, ...] = ()
    display_path: str = ""
    """What the browser lists: the path from the experiment name down to this
    file, e.g. ``thermostability/1qys/sim01/prod.nc``. Built one layer
    up, where the experiment root is known."""
    extension_count: int = 0
    """How many ``ext*.nc`` files a production run has, for the "+2 extensions"
    note -- their data reaches the plot through this trajectory's own
    analyses, which were computed over the whole concatenated series."""


@dataclass(frozen=True)
class CatalogueSystem:
    name: str
    ncs: tuple[CatalogueNc, ...] = ()

    def visible(self, show_all: bool = False) -> list[CatalogueNc]:
        if show_all:
            return list(self.ncs)
        shown = [n for n in self.ncs if n.role in DEFAULT_VISIBLE_ROLES]
        # Never hide everything. Bare .dat files have no trajectory role at
        # all, and a experiment could record one this version does not know --
        # in either case an empty list looks like "nothing here" rather than
        # "filtered out", and there is no useful filtering left to do.
        return shown or list(self.ncs)


@dataclass(frozen=True)
class CatalogueExperiment:
    """Everything plottable from one experiment (or one loose pile of ``.dat``s)."""

    name: str
    root: Path | None = None
    systems: tuple[CatalogueSystem, ...] = ()

    def all_dats(self) -> list[CatalogueDat]:
        return [d for s in self.systems for n in s.ncs for d in n.dats]


# ----------------------------------------------------------------------
# Reading a .dat
# ----------------------------------------------------------------------
def value_columns(dat: PathLike) -> list[str]:
    """The plottable columns of a ``.dat`` -- everything but ``Frame``."""
    df = read_dat(resolve_path(dat, kind="analysis data file"))
    return [c for c in df.columns if c not in ("Frame", "Time (ns)")]


def load_series(
    dat: PathLike,
    *,
    ns_per_frame: float,
    series_id: str,
    value_column: str | None = None,
    stride: int = 1,
    t0_ns: float = 0.0,
    label: str | None = None,
    y_label: str | None = None,
    kind: str = "unknown",
    params: Mapping[str, Any] | None = None,
    inputs_nc: Sequence[NcRef] = (),
    experiment_name: str = "",
    experiment_root: PathLike | None = None,
    system: str = "",
    ns_per_frame_source: str = "dat",
    simulation: str = "",
) -> Series:
    """Read one column of a ``.dat`` into a strided :class:`Series`.

    :param ns_per_frame: Required. See the module docstring.
    :param t0_ns: Physical time of this file's first frame. Non-zero for a
        ``.dat`` computed over an extension alone, which starts at ``Frame``
        1 despite beginning wherever production ended -- without it, such a
        trace overlays a production trace at entirely the wrong x.
    :param stride: Take every ``stride``-th row, for display only.
    """
    if ns_per_frame <= 0:
        raise PlotError(f"ns_per_frame must be positive, got {ns_per_frame!r}")
    if stride < 1:
        raise PlotError(f"stride must be at least 1, got {stride}")

    path = resolve_path(dat, kind="analysis data file")
    df = read_dat(path)
    if "Frame" not in df.columns:
        raise PlotError(f"{path} has no 'Frame' column; is it a cpptraj .dat?")

    available = [c for c in df.columns if c not in ("Frame", "Time (ns)")]
    if not available:
        raise PlotError(f"{path} has no value columns to plot")
    column = value_column or available[0]
    if column not in df.columns:
        raise PlotError(f"{path} has no column {column!r} (has {available})")

    n_full = len(df)
    thinned = df.iloc[::stride]
    x = (
        thinned["Time (ns)"].to_numpy(dtype=float)
        if "Time (ns)" in thinned.columns
        else thinned["Frame"].to_numpy(dtype=float) if "concatenations" in path.parts
        else t0_ns + frames_to_ns(thinned["Frame"].to_numpy(), ns_per_frame)
    )
    y = thinned[column].to_numpy(dtype=float)

    return Series(
        id=series_id,
        label=label if label is not None else path.stem,
        source=SourceRef(
            dat=path,
            ns_per_frame=ns_per_frame,
            value_column=column,
            kind=kind,
            params=dict(params or {}),
            inputs_nc=tuple(inputs_nc),
            ns_per_frame_source=ns_per_frame_source,
            t0_ns=t0_ns,
            n_frames_full=n_full,
            experiment_name=experiment_name,
            experiment_root=Path(experiment_root) if experiment_root else None,
            system=system,
            simulation=simulation,
        ),
        stride=StrideSpec.of(stride, ns_per_frame),
        x=np.asarray(x, dtype=float),
        x_label="Frame" if "concatenations" in path.parts and "Time (ns)" not in df else "Time (ns)",
        y=y,
        y_label=y_label if y_label is not None else column,
    )


def catalogue_from_dats(
    dats: Sequence[PathLike],
    *,
    ns_per_frame: float,
    name: str = "loose files",
) -> CatalogueExperiment:
    """A catalogue from bare ``.dat`` files, with no experiment behind them.

    The agnostic door into the browser: no analysis kinds, no parameters, no
    trajectory provenance -- just the files, their columns, and the sampling
    rate you supplied. Everything else the interface offers still works.
    """
    entries = []
    for dat in dats:
        path = resolve_path(dat, kind="analysis data file")
        entries.append(CatalogueDat(
            path=path, ns_per_frame=ns_per_frame,
            columns=tuple(value_columns(path)),
            n_rows=len(read_dat(path)),
            ns_per_frame_source="user",
        ))
    # One pseudo-trajectory holding the lot: there is no trajectory to
    # attribute them to, and the browser wants a parent to list them under.
    holder = CatalogueNc(
        path=Path(name), role=TrajectoryRole.UNKNOWN, present=False,
        ns_per_frame=ns_per_frame, dats=tuple(entries), display_path=name,
    )
    return CatalogueExperiment(name=name, systems=(CatalogueSystem(name=name, ncs=(holder,)),))
