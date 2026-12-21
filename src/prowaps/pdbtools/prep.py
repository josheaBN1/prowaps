"""Layer 2: apply a batch of edit instructions to a PDB (or a directory of them).

:func:`prep_pdb4tleap` is deliberately just a loop: it takes the
``[line_number, feature, new_value]`` instructions
:func:`~prowaps.pdbtools.pdb_check` returned, applies each one via
:func:`~prowaps.pdbtools.pdb_edit_line`, and writes the result. There is no
mode, no confirmation prompt, no decision-making here -- deciding which
instructions to keep is done by editing the returned list *before* calling
this, which is an ordinary Python list operation (``del``, a list
comprehension, whatever) rather than a callback this module has to define and
a caller has to learn.

Output lands beside each input as ``<stem>_trdy.pdb`` ("tleap ready"), so the
original is never touched.
"""

from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Mapping, Sequence

from ..core import PathLike, resolve_path
from .check import PreparationInstruction, PreparationPlan, TRDY_SUFFIX, _directory_pdbs
from .lines import DELETE, PDB_FIELDS, pdb_edit_line

log = logging.getLogger(__name__)


def prep_pdb4tleap(
    pdb_source: PathLike,
    instructions: PreparationPlan,
    *,
    out_dir: PathLike | None = None,
) -> Path | dict[str, Path]:
    """Apply ``pdb_edit_line`` instructions to ``pdb_source``.

    :param pdb_source: A single ``.pdb``, or a directory of them -- the same
        argument :func:`~prowaps.pdbtools.pdb_check` was called with.
    :param instructions: The keyed :class:`PreparationPlan` returned by
        :func:`~prowaps.pdbtools.pdb_check`. A single-file plan still contains
        exactly one correctly named key.
    :param out_dir: Where prepared files go. Defaults to beside each input.
    :returns: The path written, for a single PDB; ``{stem: path}`` for a
        directory.
    :raises ValueError: If plan keys do not match the source PDB names, or an
        instruction does not target a valid source line and PDB field.
    """
    src = Path(pdb_source).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"pdb source does not exist: {src}")
    destination = Path(out_dir).expanduser() if out_dir is not None else None
    if not isinstance(instructions, Mapping):
        raise TypeError("instructions must be the PreparationPlan returned by pdb_check")

    if src.is_dir():
        paths = _directory_pdbs(src, TRDY_SUFFIX)
        _validate_plan_keys(paths, instructions, source=src)
        return {
            path.stem: _apply_one(path, instructions[path.stem], destination)
            for path in paths
        }

    pdb = resolve_path(src, kind="input pdb")
    _validate_plan_keys([pdb], instructions, source=pdb)
    return _apply_one(pdb, instructions[pdb.stem], destination)


def _validate_plan_keys(
    paths: Sequence[Path],
    instructions: Mapping[str, Sequence[PreparationInstruction]],
    *,
    source: Path,
) -> None:
    expected = {path.stem for path in paths}
    actual = set(instructions)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown or len(instructions) != len(actual):
        raise ValueError(
            f"PreparationPlan keys do not match {source}: missing={missing}, "
            f"unknown_or_duplicate={unknown}"
        )


def _apply_one(
    pdb: Path,
    instructions: Sequence[PreparationInstruction],
    out_dir: Path | None,
) -> Path:
    if out_dir is not None:
        target = out_dir / f"{pdb.stem}{TRDY_SUFFIX}.pdb"
    else:
        target = pdb.with_name(f"{pdb.stem}{TRDY_SUFFIX}.pdb")

    # Group edits by their original 1-indexed line number, so several
    # instructions on one physical line (e.g. converting MSE needs both
    # record_type and residue_name) are threaded through in the order given
    # rather than each overwriting the last. A delete wins over any edit
    # queued for the same line, since dropping it makes further edits moot.
    source_lines = pdb.read_text(encoding="utf-8").splitlines()
    edits: dict[int, list[tuple[str, str]]] = {}
    deletes: set[int] = set()
    for instruction in instructions:
        if len(instruction) != 3:
            raise ValueError(f"each preparation instruction must have three entries: {instruction!r}")
        line_number, feature, value = instruction
        if (
            not isinstance(line_number, int)
            or isinstance(line_number, bool)
            or not 1 <= line_number <= len(source_lines)
        ):
            raise ValueError(
                f"preparation instruction targets no source line in {pdb}: {instruction!r}"
            )
        if not isinstance(feature, str) or not isinstance(value, str):
            raise ValueError(f"preparation instruction changes must be strings: {instruction!r}")
        if feature == DELETE:
            deletes.add(line_number)
        else:
            if feature not in PDB_FIELDS:
                raise ValueError(
                    f"preparation instruction uses unknown PDB field {feature!r}"
                )
            edits.setdefault(line_number, []).append((feature, value))

    out: list[str] = []
    for line_number, raw in enumerate(source_lines, start=1):
        if line_number in deletes:
            continue
        current = raw
        for feature, value in edits.get(line_number, ()):
            current = pdb_edit_line(current, feature, value, line_number=line_number)
        out.append(current)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(out) + "\n")
    log.info(
        "prep_pdb4tleap: %s -> %s (%d instruction(s) applied)",
        pdb.name, target.name, len(instructions),
    )
    return target
