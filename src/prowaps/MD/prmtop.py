"""Layer 2: read fields out of an Amber topology.

A ``.prmtop`` is a flat file of ``%FLAG``-named sections, each preceded by a
Fortran ``%FORMAT`` descriptor that says how to slice the lines that follow.
Splitting on whitespace works for most sections and then silently corrupts the
ones it does not -- ``RESIDUE_LABEL`` is ``20a4``, so a residue named ``"NA "``
and its neighbour merge into one token if you split rather than slice at fixed
width.

So this parses the declared format rather than guessing, which is the whole
reason it exists as a function instead of a one-line ``split()`` at each call
site.

No ``Executor``: this is file reading, not a cpptraj call.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from ..core import PathLike, resolve_path

log = logging.getLogger(__name__)

_FLAG_RE = re.compile(r"^%FLAG\s+(\S+)")
_FORMAT_RE = re.compile(r"^%FORMAT\s*\(\s*(\d+)?([aAiIeEfF])(\d+)(?:\.\d+)?\s*\)")

#: How each Fortran type code maps onto a Python value.
_CASTS: dict[str, Callable[[str], Any]] = {
    "a": str.rstrip,
    "i": int,
    "e": float,
    "f": float,
}


def _parse_format(line: str) -> tuple[int, Callable[[str], Any]] | None:
    """``%FORMAT(20a4)`` -> ``(4, str.rstrip)``. Field width and how to cast it."""
    m = _FORMAT_RE.match(line)
    if not m:
        return None
    width = int(m.group(3))
    cast = _CASTS[m.group(2).lower()]
    return width, cast


def read_prmtop_flag(
    top: PathLike,
    flag: str,
    *,
    preserve_empty: bool = False,
) -> list[Any]:
    """Return one ``%FLAG`` section of a topology, parsed to its declared type.

    :param top: Path to the ``.prmtop``.
    :param flag: Section name without the ``%FLAG``, e.g. ``"RESIDUE_LABEL"``.
    :returns: The section's values, in file order. Strings are right-stripped;
        integer and float sections come back as ``int``/``float``.
    :param preserve_empty: Preserve blank fixed-width text fields as empty
        strings. This is required for positional fields such as
        ``RESIDUE_CHAINID``; the default retains the historical behavior for
        ordinary flags.
    :raises KeyError: If the topology has no such flag -- a missing section is
        a different situation from an empty one, and the caller usually wants
        to know which.
    """
    top = resolve_path(top, kind="topology")
    values: list[Any] = []
    current: str | None = None
    spec: tuple[int, Callable[[str], Any]] | None = None
    found = False

    for line in top.read_text().splitlines():
        header = _FLAG_RE.match(line)
        if header:
            current = header.group(1)
            spec = None
            if current == flag:
                found = True
            continue
        if current != flag:
            continue
        if line.startswith("%FORMAT"):
            spec = _parse_format(line)
            if spec is None:
                raise ValueError(f"{top}: cannot parse the %FORMAT of {flag!r}: {line!r}")
            continue
        if line.startswith("%"):
            continue
        if spec is None:
            raise ValueError(f"{top}: {flag!r} has no %FORMAT line")

        width, cast = spec
        for start in range(0, len(line.rstrip("\n")), width):
            field = line[start : start + width]
            if not field.strip():
                if preserve_empty:
                    if cast is not _CASTS["a"]:
                        raise ValueError(
                            f"{top}: cannot preserve an empty non-text field in {flag!r}"
                        )
                    values.append("")
                continue
            values.append(cast(field))

    if not found:
        raise KeyError(f"{top} has no %FLAG {flag}")
    return values


def residue_labels(top: PathLike) -> list[str]:
    """Residue names in topology order -- i.e. indexed by cpptraj's ``:N``."""
    return [str(v) for v in read_prmtop_flag(top, "RESIDUE_LABEL")]


def residue_count(top: PathLike) -> int:
    return len(residue_labels(top))
