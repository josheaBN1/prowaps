"""Validation helpers for native cpptraj atom and residue selections."""

from __future__ import annotations

import re
from pathlib import Path

from ..core import Executor, ExternalToolError, LocalExecutor, PathLike, resolve_path
from ..core.cpptraj import cpptraj_file

_SELECTED = re.compile(r"^Selected=\s*(.*)$", re.MULTILINE)
_FRAMES = re.compile(r"^Frames:\s*(\d+)\s*$", re.MULTILINE)


def _validate_selector_style(sele: str) -> str:
    if not isinstance(sele, str) or not sele.strip():
        raise ValueError("sele must be a non-empty cpptraj selection")
    return sele.strip()


def selected_indices(
    top: PathLike,
    sele: str,
    *,
    residues: bool = False,
    executor: Executor | None = None,
) -> tuple[int, ...]:
    """Return native cpptraj atom or residue indices selected by ``sele``."""
    top_path = resolve_path(top, kind="topology")
    cleaned = _validate_selector_style(sele)
    runner = executor or LocalExecutor()
    flag = "-mr" if residues else "-ms"
    try:
        result = runner.run(
            ["cpptraj", "-p", cpptraj_file(top_path, top_path.parent), flag, cleaned],
            cwd=Path(top_path).parent,
            check=True,
        )
    except (ExternalToolError, KeyError, OSError, ValueError) as error:
        raise ValueError(
            f"cpptraj rejected sele {cleaned!r} for topology {top_path}"
        ) from error
    match = _SELECTED.search(result.stdout)
    if match is None:
        raise ValueError(
            f"cpptraj did not report a selection for sele {cleaned!r} in topology {top_path}"
        )
    try:
        indices = tuple(int(value) for value in match.group(1).split())
    except ValueError as error:
        raise ValueError(
            f"cpptraj returned an invalid selection for sele {cleaned!r} in topology {top_path}"
        ) from error
    if not indices:
        kind = "residues" if residues else "atoms"
        raise ValueError(f"sele {cleaned!r} selects no {kind} in topology {top_path}")
    return indices


def validate_sele(
    top: PathLike,
    sele: str,
    *,
    executor: Executor | None = None,
) -> str:
    """Validate one atom sele and return its stripped native representation."""
    cleaned = _validate_selector_style(sele)
    selected_indices(top, cleaned, executor=executor)
    return cleaned


def resolve_one_sele(
    top: PathLike,
    sele: str,
    *,
    executor: Executor | None = None,
) -> int:
    """Resolve a native sele that must identify exactly one topology residue."""
    cleaned = _validate_selector_style(sele)
    residues = selected_indices(top, cleaned, residues=True, executor=executor)
    if len(residues) != 1:
        raise ValueError(
            f"daughter-dihedral sele {cleaned!r} must resolve exactly one residue; "
            f"it selected {len(residues)}"
        )
    return residues[0]


def trajectory_frame_count(
    top: PathLike,
    trajectory: PathLike,
    *,
    executor: Executor | None = None,
) -> int:
    """Read a trajectory's frame count without creating analysis artifacts."""
    top_path = resolve_path(top, kind="topology")
    trajectory_path = resolve_path(trajectory, kind="trajectory or reference")
    runner = executor or LocalExecutor()
    try:
        result = runner.run(
            [
                "cpptraj", "-p", cpptraj_file(top_path, top_path.parent),
                "-y", cpptraj_file(trajectory_path, top_path.parent), "-tl",
            ],
            cwd=top_path.parent,
            check=True,
        )
    except (ExternalToolError, KeyError, OSError, ValueError) as error:
        raise ValueError(
            f"cannot inspect frames in {trajectory_path} with topology {top_path}"
        ) from error
    match = _FRAMES.search(result.stdout)
    if match is None or int(match.group(1)) < 1:
        raise ValueError(f"trajectory or reference {trajectory_path} contains no readable frames")
    return int(match.group(1))


__all__ = [
    "resolve_one_sele",
    "selected_indices",
    "trajectory_frame_count",
    "validate_sele",
]
