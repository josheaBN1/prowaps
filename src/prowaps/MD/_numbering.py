"""Private numbering restoration used by the high-level build entry points.

Amber topology residue indices are positional. tleap also rewrites its output
PDB, so an Experiment build restores the identifiers from the PDB given to
tleap after building. This module is deliberately not re-exported from
``prowaps.MD``: raw wrappers remain agnostic; high-level builders always
restore numbering.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..core import (
    Executor,
    LayoutError,
    PathLike,
    cpptraj_path,
    ensure_dir,
    render_to_file,
    resolve_path,
    run_cpptraj,
)
from ..pdbtools import NCAA_TABLE, canonical_name, read_residues, solvent_category
from ..pdbtools.lines import PDB_LINE_WIDTH, pdb_extract_info
from .prmtop import read_prmtop_flag, residue_labels


_TLEAP_RENAMES: dict[str, str] = {"HOH": "WAT", "HIS": "HIE"}
_DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class _ResidueMapping:
    """One 1-indexed topology residue and its original-PDB identity."""

    topology_index: int
    name: str
    author_number: int
    chain: str
    icode: str
    origin: str

    @property
    def opdb_selector(self) -> str:
        chain = f"::{self.chain}" if self.chain else ""
        return f"{chain}:{self.author_number}{self.icode}"


@dataclass(frozen=True)
class _RenumberPlan:
    mappings: tuple[_ResidueMapping, ...]
    commands: tuple[str, ...]


def _canonical(name: str) -> str:
    upper = name.strip().upper()
    if upper in NCAA_TABLE:
        return NCAA_TABLE[upper].natural
    return _TLEAP_RENAMES.get(upper, canonical_name(upper))


def _plan(top: PathLike, pdb: PathLike) -> _RenumberPlan:
    top_path = resolve_path(top, kind="topology")
    labels = list(residue_labels(top_path))
    source, _ = read_residues(pdb)
    mappings: list[_ResidueMapping] = []
    source_index = 0

    for topology_index, label in enumerate(labels, start=1):
        if source_index >= len(source):
            break
        residue = source[source_index]
        if _canonical(label) != _canonical(residue.id.name):
            if solvent_category(residue.id.name) is None:
                raise LayoutError(
                    f"cannot align {top_path.name} with {Path(pdb).name}: topology residue "
                    f"{topology_index} is {label!r} but input residue {residue.id.name!r} "
                    f"is {residue.id}"
                )
            break
        mappings.append(
            _ResidueMapping(
                topology_index=topology_index,
                name=label,
                author_number=residue.id.number,
                chain=residue.id.chain,
                icode=residue.id.icode,
                origin="input",
            )
        )
        source_index += 1

    unmatched = source[source_index:]
    non_solvent = [record for record in unmatched if solvent_category(record.id.name) is None]
    if non_solvent:
        preview = ", ".join(str(record.id) for record in non_solvent[:3])
        raise LayoutError(
            f"cannot align {top_path.name} with {Path(pdb).name}: input residues "
            f"were not represented in the topology ({preview})"
        )
    if not mappings:
        raise LayoutError(f"no input residues of {Path(pdb).name} matched {top_path.name}")

    matched = len(mappings)
    highest = max(record.id.number for record in source)
    for topology_index, label in enumerate(labels[matched:], start=matched + 1):
        mappings.append(
            _ResidueMapping(
                topology_index=topology_index,
                name=label,
                author_number=highest + topology_index - matched,
                chain="",
                icode="",
                origin="added",
            )
        )
    return _RenumberPlan(tuple(mappings), tuple(_commands(mappings)))


def _runs(mappings: Iterable[_ResidueMapping], *, numbers: bool) -> Iterable[list[_ResidueMapping]]:
    run: list[_ResidueMapping] = []
    for mapping in mappings:
        if run:
            previous = run[-1]
            contiguous = mapping.topology_index == previous.topology_index + 1
            if numbers:
                contiguous = contiguous and mapping.author_number == previous.author_number + 1
            else:
                contiguous = contiguous and mapping.chain == previous.chain
            if not contiguous:
                yield run
                run = []
        run.append(mapping)
    if run:
        yield run


def _commands(mappings: Sequence[_ResidueMapping]) -> list[str]:
    commands: list[str] = []
    for run in _runs(mappings, numbers=True):
        first, last = run[0], run[-1]
        commands.append(
            f"change oresnums of :{first.topology_index}-{last.topology_index} "
            f"min {first.author_number} max {last.author_number}"
        )
    for run in _runs((mapping for mapping in mappings if mapping.chain), numbers=False):
        first, last = run[0], run[-1]
        commands.append(
            f"change chainid of :{first.topology_index}-{last.topology_index} to {first.chain}"
        )
    return commands


def _restore_topology(
    top: PathLike,
    pdb: PathLike,
    out: PathLike,
    *,
    executor: Executor | None = None,
) -> tuple[Path, tuple[_ResidueMapping, ...]]:
    """Write a topology with original residue numbers and chains restored."""
    top_path = resolve_path(top, kind="topology")
    destination = Path(out).expanduser()
    ensure_dir(destination.parent)
    plan = _plan(top_path, pdb)
    script = render_to_file(
        "renumber.in",
        destination.parent / f"{destination.stem}.in",
        top=cpptraj_path(top_path),
        commands="\n".join(plan.commands),
        out=cpptraj_path(destination),
    )
    run_cpptraj(script, cwd=destination.parent, executor=executor)
    if not destination.is_file():
        raise LayoutError(f"cpptraj reported success but wrote no topology at {destination}")
    return destination, plan.mappings


def _hy36_encode(width: int, value: int) -> str:
    """Encode a non-negative PDB integer using Hybrid-36 when needed."""
    decimal_limit = 10**width - 1
    if -10 ** (width - 1) < value <= decimal_limit:
        return f"{value:{width}d}"
    if value < 0:
        raise ValueError(f"cannot encode {value} in a Hybrid-36 field of width {width}")
    shifted = value - 10**width
    upper_span = 26 * 36 ** (width - 1)
    if shifted < upper_span:
        return _encode_base36(shifted + 10 * 36 ** (width - 1), width, upper=True)
    shifted -= upper_span
    if shifted < upper_span:
        return _encode_base36(shifted + 10 * 36 ** (width - 1), width, upper=False)
    raise ValueError(f"{value} exceeds Hybrid-36 capacity for width {width}")


def _encode_base36(value: int, width: int, *, upper: bool) -> str:
    alphabet = _DIGITS if upper else _DIGITS.lower()
    chars = ["0"] * width
    for index in range(width - 1, -1, -1):
        value, digit = divmod(value, 36)
        chars[index] = alphabet[digit]
    return "".join(chars)


def _replace_field(line: str, start: int, stop: int, value: str) -> str:
    padded = line.rstrip("\n").ljust(PDB_LINE_WIDTH)
    return padded[:start] + value + padded[stop:]


def _restore_pdb(output: PathLike, source: PathLike) -> None:
    """Restore source atom/residue IDs in tleap's output PDB in place."""
    output_path = resolve_path(output, kind="tleap PDB")
    source_residues, _ = read_residues(source)
    highest_residue = max(residue.id.number for residue in source_residues)
    source_residues = [
        residue for residue in source_residues if solvent_category(residue.id.name) is None
    ]
    output_residues, _ = read_residues(output_path)
    if not output_residues:
        raise LayoutError(f"tleap PDB {output_path} contains no atom records")

    source_atoms: list[dict[str, deque[int]]] = []
    max_serial = 0
    for residue in source_residues:
        by_name: dict[str, deque[int]] = defaultdict(deque)
        for atom, line in residue.atom_lines():
            try:
                serial = int(pdb_extract_info(line, "atom_number") or 0)
            except ValueError as error:
                raise LayoutError(f"{Path(source).name}: invalid input atom serial {line[6:11]!r}") from error
            if serial < 1:
                raise LayoutError(f"{Path(source).name}: invalid input atom serial {line[6:11]!r}")
            max_serial = max(max_serial, serial)
            by_name[atom.upper()].append(serial)
        source_atoms.append(by_name)
    replacements: dict[str, deque[str]] = defaultdict(deque)
    source_index = 0
    next_serial = max_serial + 1
    next_residue = highest_residue + 1
    for output_residue in output_residues:
        matched = (
            source_index < len(source_residues)
            and _canonical(output_residue.id.name) == _canonical(source_residues[source_index].id.name)
        )
        if matched:
            original = source_residues[source_index]
            atom_queue = source_atoms[source_index]
            source_index += 1
            chain, resnum, icode = original.id.chain, original.id.number, original.id.icode
        else:
            atom_queue = {}
            chain, resnum, icode = "", next_residue, ""
            next_residue += 1
        for atom, line in output_residue.atom_lines():
            matches = atom_queue.get(atom.upper())
            serial = matches.popleft() if matches else next_serial
            if not matches:
                next_serial = max(next_serial, serial + 1)
            rewritten = _replace_field(line, 6, 11, _hy36_encode(5, serial))
            rewritten = _replace_field(rewritten, 21, 22, f"{chain[:1]:<1}")
            rewritten = _replace_field(rewritten, 22, 26, _hy36_encode(4, resnum))
            rewritten = _replace_field(rewritten, 26, 27, f"{icode[:1]:<1}")
            replacements[line].append(rewritten)

    if source_index != len(source_residues):
        remaining = ", ".join(str(record.id) for record in source_residues[source_index:source_index + 3])
        raise LayoutError(f"cannot restore {output_path.name}: missing input residue(s) {remaining}")
    restored: list[str] = []
    for line in output_path.read_text(encoding="utf-8").splitlines():
        candidates = replacements.get(line)
        restored.append(candidates.popleft() if candidates else line)
    output_path.write_text("\n".join(restored) + "\n", encoding="utf-8")


def _restore_build_numbering(
    topology: PathLike,
    pdb: PathLike,
    source: PathLike,
    *,
    executor: Executor | None = None,
) -> tuple[_ResidueMapping, ...]:
    """Restore both high-level build artifacts and return their residue map."""
    top_path = resolve_path(topology, kind="topology")
    candidate = top_path.with_name(f".{top_path.stem}.numbering.prmtop")
    restored, mappings = _restore_topology(top_path, source, candidate, executor=executor)
    restored.replace(top_path)
    candidate.with_suffix(".in").unlink(missing_ok=True)
    _restore_pdb(pdb, source)
    _validate_restored_artifacts(top_path, pdb)
    return mappings


def _validate_restored_artifacts(topology: PathLike, pdb: PathLike) -> None:
    labels = read_prmtop_flag(topology, "RESIDUE_LABEL")
    numbers = read_prmtop_flag(topology, "RESIDUE_NUMBER")
    if not labels or len(numbers) != len(labels):
        raise LayoutError(f"restored topology {topology} has invalid residue metadata")
    try:
        chains = read_prmtop_flag(topology, "RESIDUE_CHAINID", preserve_empty=True)
    except KeyError:
        chains = None
    if chains is not None and len(chains) < len(labels):
        raise LayoutError(f"restored topology {topology} has invalid RESIDUE_CHAINID data")
    residues, _ = read_residues(pdb)
    if not residues:
        raise LayoutError(f"restored PDB {pdb} contains no atom records")


__all__: list[str] = []
