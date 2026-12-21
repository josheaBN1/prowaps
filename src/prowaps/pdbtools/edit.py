"""Layer 2: whole-file PDB editors, all built from the two naive primitives.

Every function here has the same shape -- walk the file line by line, decide
per line whether to keep, drop, or rewrite it, and write the result somewhere
new. None of them re-derives a column offset; they all go through
:func:`~prowaps.pdbtools.lines.pdb_edit_line` and
:func:`~prowaps.pdbtools.lines.pdb_extract_info`, which is the point of those
two existing. **Any new PDB editor belongs here and should be written the same
way** rather than parsing lines for itself.

Every function also takes the same output contract::

    f(pdb_in)                      -> writes <stem>_<tag>.pdb beside the input
    f(pdb_in, "other.pdb")         -> writes exactly there
    f(pdb_in, inplace=True)        -> rewrites pdb_in itself

``inplace=True`` writes to a temporary file in the same directory and then
:func:`os.replace`\\ s it over the target, so an interrupted edit leaves the
original intact rather than a half-written structure. Passing both an explicit
output path and ``inplace=True`` is contradictory and raises.

The default is *not* in-place: overwriting the input is a destructive act that
should be asked for, not arrived at by leaving an argument out.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from ..core import PathLike, resolve_path
from .lines import DELETE, EditInstruction, is_atom_line, pdb_edit_line, pdb_extract_info
from .residues import NCAA_TABLE, NcaaSpec, SOLVENT_CATEGORIES, is_hydrogen, solvent_category

log = logging.getLogger(__name__)

#: Record types that describe a single atom's anisotropic displacement, and
#: their sibling uncertainty records. All three are per-atom continuation
#: lines that no MD tool reads, and that double or triple a file's length.
ANISOU_RECORDS = ("ANISOU", "SIGATM", "SIGUIJ")

#: ``transform(line, line_number) -> str | None``. ``None`` drops the line.
LineTransform = Callable[[str, int], "str | None"]


@dataclass(frozen=True)
class EditResult:
    """What one editor did, for logging and for the caller to assert on."""

    path: Path
    kept: int
    dropped: int
    changed: int
    counts: dict[str, int]

    def __str__(self) -> str:
        parts = [f"{self.kept} line(s) kept"]
        if self.dropped:
            parts.append(f"{self.dropped} dropped")
        if self.changed:
            parts.append(f"{self.changed} rewritten")
        return ", ".join(parts)


def _resolve_output(pdb_in: Path, pdb_out: PathLike | None, *, inplace: bool, tag: str) -> Path:
    if inplace and pdb_out is not None:
        raise ValueError(
            f"pass either an output path or inplace=True, not both "
            f"(got pdb_out={str(pdb_out)!r} and inplace=True)"
        )
    if inplace:
        return pdb_in
    if pdb_out is not None:
        return Path(pdb_out).expanduser()
    return pdb_in.with_name(f"{pdb_in.stem}_{tag}.pdb")


def _write(path: Path, lines: Sequence[str]) -> None:
    """Write ``lines`` to ``path``, atomically.

    Via a temporary file in the same directory plus :func:`os.replace`, so an
    in-place edit that dies partway leaves the original untouched instead of
    truncated. Same directory specifically, because ``os.replace`` is only
    atomic within one filesystem.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write("\n".join(lines))
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def rewrite_pdb(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
    tag: str = "edit",
    transform: LineTransform,
    counts: dict[str, int] | None = None,
) -> EditResult:
    """The one loop every editor in this module runs.

    :param transform: Called per line with ``(line, line_number)``. Return the
        line (changed or not) to keep it, or ``None`` to drop it. Non-atom
        lines are passed in too, so a transform can act on ``TER``/``CONECT``
        if it needs to -- most just return them untouched.
    :param counts: Optional dict the caller is accumulating its own tallies
        into; carried through onto the result for logging.
    """
    pdb_in = resolve_path(pdb_in, kind="input pdb")
    target = _resolve_output(pdb_in, pdb_out, inplace=inplace, tag=tag)

    out: list[str] = []
    dropped = 0
    changed = 0
    for number, line in enumerate(pdb_in.read_text().splitlines(), start=1):
        result = transform(line, number)
        if result is None:
            dropped += 1
            continue
        if result != line:
            changed += 1
        out.append(result)

    _write(target, out)
    return EditResult(
        path=target, kept=len(out), dropped=dropped, changed=changed, counts=dict(counts or {})
    )


def _instruction_transform(instructions: Sequence[EditInstruction]) -> LineTransform:
    """Translate the canonical edit plan into the one rewrite loop."""
    edits: dict[str, list[tuple[str, str]]] = {}
    deletes = set()
    for line, feature, value in instructions:
        if feature == DELETE:
            deletes.add(line)
        else:
            edits.setdefault(line, []).append((feature, value))

    def transform(line: str, number: int) -> str | None:
        if line in deletes:
            return None
        for feature, value in edits.get(line, ()):
            line = pdb_edit_line(line, feature, value, line_number=number)
        return line

    return transform


def _plan_anisou(lines: Sequence[str], records: Sequence[str] = ANISOU_RECORDS) -> list[EditInstruction]:
    wanted = {record.upper().strip() for record in records}
    return [[line, DELETE, ""] for line in lines if line[:6].upper().rstrip() in wanted]


def _plan_solvent(
    lines: Sequence[str], *, enabled: dict[str, bool], keep: Iterable[str] = ()
) -> list[EditInstruction]:
    kept = {str(name).strip().upper() for name in keep}
    plan = []
    for number, line in enumerate(lines, start=1):
        if not is_atom_line(line):
            continue
        name = (pdb_extract_info(line, "residue_name", line_number=number) or "").upper()
        category = solvent_category(name)
        if name not in kept and category is not None and enabled[category]:
            plan.append([line, DELETE, ""])
    return plan


def _plan_hydrogens(lines: Sequence[str], *, use_element: bool = True) -> list[EditInstruction]:
    plan = []
    for number, line in enumerate(lines, start=1):
        if not is_atom_line(line):
            continue
        atom = pdb_extract_info(line, "atom_name", line_number=number)
        residue = pdb_extract_info(line, "residue_name", line_number=number) or ""
        element = pdb_extract_info(line, "element", line_number=number) if use_element else None
        if atom is not None and is_hydrogen(atom, residue, element):
            plan.append([line, DELETE, ""])
    return plan


def _plan_convert(
    lines: Sequence[str], table: dict[str, NcaaSpec]
) -> list[EditInstruction]:
    plan = []
    for number, line in enumerate(lines, start=1):
        if not is_atom_line(line):
            continue
        residue = pdb_extract_info(line, "residue_name", line_number=number)
        spec = table.get((residue or "").upper())
        if spec is None:
            continue
        atom = pdb_extract_info(line, "atom_name", line_number=number)
        if atom in spec.drop_atoms:
            plan.append([line, DELETE, ""])
            continue
        plan.extend(([line, "record_type", "ATOM"], [line, "residue_name", spec.natural]))
        if atom in spec.atom_renames:
            renamed = spec.atom_renames[atom]
            plan.extend(([line, "element", renamed[0]], [line, "atom_name", renamed]))
    return plan


def _plan_model(
    lines: Sequence[str],
    model: int = 1,
    *,
    source: PathLike | None = None,
    preserve_first_preamble: bool = False,
) -> list[EditInstruction]:
    if preserve_first_preamble:
        plan = []
        depth = 0
        for line in lines:
            record = line[:6].upper().rstrip()
            if record in ("MODEL", "ENDMDL"):
                depth += record == "MODEL"
                plan.append([line, DELETE, ""])
            elif depth > 1:
                plan.append([line, DELETE, ""])
        return plan
    available = [
        int(line[10:14]) if line[10:14].strip().isdigit() else index + 1
        for index, line in enumerate(line for line in lines if line[:6].upper().rstrip() == "MODEL")
    ]
    if available and model not in available:
        location = f" in {source}" if source is not None else ""
        raise ValueError(
            f"model {model} not{location} (available: {available[:10]}"
            f"{'...' if len(available) > 10 else ''})"
        )
    if not available:
        return []
    plan = []
    current = None
    ordinal = 0
    for line in lines:
        record = line[:6].upper().rstrip()
        if record == "MODEL":
            ordinal += 1
            raw = line[10:14].strip()
            current = int(raw) if raw.isdigit() else ordinal
            plan.append([line, DELETE, ""])
        elif record == "ENDMDL":
            plan.append([line, DELETE, ""])
            current = None
        elif current != model:
            plan.append([line, DELETE, ""])
    return plan


def _altloc_key(line: str, number: int) -> tuple[str, str, str, str]:
    return (
        pdb_extract_info(line, "chain_id", line_number=number) or "",
        str(pdb_extract_info(line, "residue_number", line_number=number)),
        pdb_extract_info(line, "insertion_code", line_number=number) or "",
        pdb_extract_info(line, "atom_name", line_number=number) or "",
    )


def _plan_altloc(lines: Sequence[str], preferred: str = "A") -> list[EditInstruction]:
    preferred = preferred.strip().upper()
    choice = {}
    for number, line in enumerate(lines, start=1):
        if not is_atom_line(line):
            continue
        alt = pdb_extract_info(line, "alt_loc", line_number=number)
        if alt:
            key = _altloc_key(line, number)
            if key not in choice or (choice[key] != preferred and alt.upper() == preferred):
                choice[key] = alt.upper()
    plan = []
    for number, line in enumerate(lines, start=1):
        if not is_atom_line(line):
            continue
        alt = pdb_extract_info(line, "alt_loc", line_number=number)
        if alt:
            plan.append(
                [line, "alt_loc", " "]
                if choice[_altloc_key(line, number)] == alt.upper()
                else [line, DELETE, ""]
            )
    return plan


# ---------------------------------------------------------------------------
# Editors
# ---------------------------------------------------------------------------
def pdb_remove_anisou(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
    records: Sequence[str] = ANISOU_RECORDS,
) -> Path:
    """Drop ANISOU (and by default SIGATM/SIGUIJ) records.

    These carry anisotropic B-factors from refinement. No MD tool reads them,
    and they interleave one extra line per atom, so removing them roughly
    halves a file and makes everything downstream easier to read.

    The test is on the record columns, not ``"ANISOU" in line`` as the
    original did -- a substring search also matches the word appearing inside
    a ``REMARK``, silently deleting a header line.

    :param records: Record types to drop.
    :returns: Path to the written PDB.
    """
    source = resolve_path(pdb_in, kind="input pdb")
    plan = _plan_anisou(source.read_text().splitlines(), records)
    result = rewrite_pdb(
        source, pdb_out, inplace=inplace, tag="noaniso", transform=_instruction_transform(plan)
    )
    log.info("pdb_remove_anisou: dropped %d record(s) -> %s", len(plan), result.path)
    return result.path


def pdb_strip_solvent(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
    waters: bool = True,
    ions: bool = True,
    salts: bool = True,
    additives: bool = True,
    metals: bool = False,
    keep: Iterable[str] = (),
) -> Path:
    """Remove solvent, counterions and crystallisation additives.

    Everything removed here is present because of how the structure was
    *determined* rather than because it is part of the molecule you want to
    simulate -- and the parameterisation step adds back its own solvent and
    neutralising ions in the amounts the real system needs.

    The categories are separate, with different defaults, because they carry
    very different risk:

    * ``waters``, ``ions`` -- safe. Replaced wholesale by the solvation step.
    * ``salts``, ``additives`` -- buffer components and cryoprotectants
      (``SO4``, ``GOL``, ``PEG``, ``DMS``, ...). Almost always unwanted, but a
      sulfate in a sulfate-binding site is a real ligand, so
      :func:`~prowaps.pdbtools.pdb_check` lists these individually.
    * ``metals`` -- **off by default.** A zinc finger's Zn or a catalytic Mg
      is part of the protein, nothing downstream puts it back, and losing one
      changes what you simulated without any error being raised. Turn this on
      only once you have looked.

    :param keep: Residue names to preserve regardless of category -- the
        escape hatch for the structural ion you do want.
    :returns: Path to the written PDB.
    """
    enabled = {
        "waters": waters,
        "ions": ions,
        "salts": salts,
        "additives": additives,
        "metals": metals,
    }
    unknown = set(enabled) - set(SOLVENT_CATEGORIES)
    if unknown:  # pragma: no cover -- guards the two dicts drifting apart
        raise ValueError(f"unknown solvent categories: {sorted(unknown)}")
    source = resolve_path(pdb_in, kind="input pdb")
    plan = _plan_solvent(source.read_text().splitlines(), enabled=enabled, keep=keep)
    result = rewrite_pdb(
        source, pdb_out, inplace=inplace, tag="nosolv", transform=_instruction_transform(plan)
    )
    log.info("pdb_strip_solvent: removed %d atom(s) -> %s", len(plan), result.path)
    return result.path


def pdb_remove_hydrogens(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
) -> Path:
    """Remove every hydrogen from protein and ligands alike.

    tleap wants a structure with either all of its hydrogens or none of them;
    a partial set is the reliable way to get "atom does not have a type",
    because the naming convention of whatever added them rarely matches the
    force field's. Stripping to none and letting tleap add its own is the
    dependable direction.

    Hydrogens are identified through
    :func:`~prowaps.pdbtools.residues.is_hydrogen`, which prefers the file's
    own element column, then the residue template, and only then the atom
    name. That ordering is what keeps a mercury ``HG`` in a ligand from being
    deleted along with cysteine's gamma hydrogen of the same name.

    :returns: Path to the written PDB.
    """
    source = resolve_path(pdb_in, kind="input pdb")
    plan = _plan_hydrogens(source.read_text().splitlines())
    result = rewrite_pdb(
        source, pdb_out, inplace=inplace, tag="noH", transform=_instruction_transform(plan)
    )
    log.info(
        "pdb_remove_hydrogens: removed %d hydrogen(s) -> %s",
        len(plan),
        result.path,
    )
    return result.path


def pdb_convert_residues(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
    residues: dict[str, NcaaSpec] | None = None,
    only: Iterable[str] | None = None,
) -> Path:
    """Rewrite non-canonical residues to their natural counterparts.

    Crystal structures solved by Se-SAD/MAD phasing routinely substitute
    selenomethionine for methionine -- chemically identical apart from one
    Se-for-S swap, but tleap's stock libraries recognise neither the residue
    name nor its ``SE`` atom, so ``loadpdb`` either fails outright or drops
    the residue with a warning that is easy to miss in a long log.

    This rewrites the residue name, renames the handful of atoms that differ,
    and drops atoms with no natural counterpart. Lines for residues not in the
    table -- including other ``HETATM`` records such as waters and ligands --
    pass through unchanged.

    :param residues: Override the default :data:`~prowaps.pdbtools.NCAA_TABLE`.
    :param only: Convert just these residue names, leaving other table entries
        alone. This is what an interactive caller uses after asking: decide
        which conversions to accept, then apply exactly those. See
        :func:`~prowaps.pdbtools.pdb_check`, whose report lists the
        convertible residues it found.
    :returns: Path to the written PDB.
    """
    table = residues if residues is not None else NCAA_TABLE
    if only is not None:
        wanted = {str(name).strip().upper() for name in only}
        unknown = wanted - set(table)
        if unknown:
            raise ValueError(
                f"only={sorted(unknown)} not in the conversion table "
                f"(known: {sorted(table)})"
            )
        table = {name: spec for name, spec in table.items() if name in wanted}

    source = resolve_path(pdb_in, kind="input pdb")
    plan = _plan_convert(source.read_text().splitlines(), table)
    result = rewrite_pdb(
        source, pdb_out, inplace=inplace, tag="conv", transform=_instruction_transform(plan)
    )
    log.info("pdb_convert_residues: applied %d line edit(s) -> %s", len(plan), result.path)
    return result.path


def pdb_select_model(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
    model: int = 1,
) -> Path:
    """Keep one model of a multi-model file, dropping the MODEL/ENDMDL markers.

    NMR ensembles and some refinement output carry many models of the same
    molecule. ``loadpdb`` does not choose between them -- it reads the records
    it is given, so every atom ends up present N times at N slightly different
    positions, and the resulting "system" is a pile of overlapping copies.

    A file with no ``MODEL`` records passes through unchanged, so this is safe
    to run unconditionally.

    :param model: 1-based model number to keep.
    :returns: Path to the written PDB.
    :raises ValueError: If the file has models but not the one requested.
    """
    pdb_in = resolve_path(pdb_in, kind="input pdb")
    lines = pdb_in.read_text().splitlines()
    available = [
        int(line[10:14]) if line[10:14].strip().isdigit() else index + 1
        for index, line in enumerate(
            candidate for candidate in lines
            if candidate[:6].upper().rstrip() == "MODEL"
        )
    ]
    plan = _plan_model(lines, model, source=pdb_in)
    result = rewrite_pdb(
        pdb_in,
        pdb_out,
        inplace=inplace,
        tag=f"model{model}",
        transform=_instruction_transform(plan),
    )
    if available:
        log.info(
            "pdb_select_model: kept model %d of %d -> %s", model, len(available), result.path
        )
    else:
        log.info("pdb_select_model: %s has no MODEL records, copied unchanged", pdb_in)
    return result.path


def pdb_select_altloc(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    inplace: bool = False,
    altloc: str = "A",
) -> Path:
    """Collapse alternate conformations to one, and blank the altLoc column.

    A residue modelled in two conformations appears twice, atom for atom,
    distinguished only by column 17. tleap reads both, sees a residue with two
    ``CB``\\ s, and reports a type error that says nothing about alternate
    locations.

    Rather than keeping literally ``altloc`` and nothing else, the preferred
    indicator is chosen **per atom**: an atom modelled only as ``B``/``C``
    keeps its first-seen conformation instead of vanishing. Deleting atoms
    because a residue happened not to use the letter ``A`` would quietly
    produce a structure with holes in it.

    The altLoc column is blanked on the surviving lines, so the output no
    longer looks like it has alternates.

    :param altloc: Preferred indicator.
    :returns: Path to the written PDB.
    """
    pdb_in = resolve_path(pdb_in, kind="input pdb")
    plan = _plan_altloc(pdb_in.read_text().splitlines(), altloc)
    result = rewrite_pdb(
        pdb_in,
        pdb_out,
        inplace=inplace,
        tag="altloc",
        transform=_instruction_transform(plan),
    )
    log.info("pdb_select_altloc: applied %d line decision(s) -> %s", len(plan), result.path)
    return result.path
