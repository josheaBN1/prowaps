"""Deterministic, model-aware PDB checking and preparation planning.

The public :func:`pdb_check` function always returns a mapping from System
name to line-indexed preparation instructions. The mapping shape is the same
for a single file and a directory, so preparation never depends on list order.
"""

from __future__ import annotations

import logging
import string
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

from ..core import PathLike, resolve_path
from .lines import DELETE, PDB_FIELDS, is_atom_line, pdb_extract_info
from .libraries import ResidueLibrary, load_libraries
from .residues import (
    PDB_RESIDUE_ALIASES,
    canonical_name,
    is_canonical,
    is_hydrogen,
    residue_template,
    solvent_category,
)

log = logging.getLogger(__name__)

TRDY_SUFFIX = "_trdy"
SEVERITIES = ("fatal", "warning", "info")

PreparationInstruction: TypeAlias = list[int | str]
PreparationPlan: TypeAlias = dict[str, list[PreparationInstruction]]
ResidueResolution: TypeAlias = Literal["auto", "chain", "resnum"]

_DEFAULT_REMOVE_ATOMS = frozenset({"solvent", "additives", "salts", "hydrogens"})
_DEFAULT_REMOVE_RECORDS = frozenset(
    {"altlocs", "ANISOU", "SIGATM", "SIGUIJ", "CONECT"}
)
_DEFAULT_CONVERT_RES: Mapping[str, str] = MappingProxyType({"MSE": "MET"})

_ATOM_REMOVALS = frozenset(
    {"solvent", "additives", "salts", "metals", "hydrogens"}
)
_RECORD_NAMES = {
    "altloc": "altlocs",
    "altlocs": "altlocs",
    "anisou": "ANISOU",
    "sigatm": "SIGATM",
    "siguij": "SIGUIJ",
    "conect": "CONECT",
}
_BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})


@dataclass(frozen=True)
class CheckerConfig:
    """Validated immutable options for one checker invocation."""

    remove_atoms: frozenset[str]
    remove_records: frozenset[str]
    keep_model: int
    convert_res: tuple[tuple[str, str], ...]
    resolve_nonunique_resids: ResidueResolution
    keep_altloc: str

    @property
    def conversions(self) -> dict[str, str]:
        return dict(self.convert_res)


@dataclass(frozen=True)
class ResidueId:
    """A complete residue identity in the input file."""

    chain: str
    number: int | None
    icode: str
    name: str

    def __str__(self) -> str:
        chain = f"{self.chain}:" if self.chain else ""
        number = "?" if self.number is None else str(self.number)
        return f"{chain}{self.name}{number}{self.icode}"

    @property
    def identity(self) -> tuple[str, int | None, str]:
        return self.chain, self.number, self.icode


@dataclass(frozen=True)
class ResidueRecord:
    """One residue in the selected model, retaining exact source locations."""

    id: ResidueId
    atoms: tuple[str, ...]
    lines: tuple[str, ...]
    terminus: str
    first_line: int
    line_numbers: tuple[int, ...] = ()
    segment: int = 0

    @property
    def heavy(self) -> tuple[str, ...]:
        return tuple(a for a in self.atoms if not is_hydrogen(a, self.id.name))

    @property
    def hydrogens(self) -> tuple[str, ...]:
        return tuple(a for a in self.atoms if is_hydrogen(a, self.id.name))

    def atom_lines(self) -> Iterable[tuple[str, str]]:
        return zip(self.atoms, self.lines)

    def indexed_atom_lines(self) -> Iterable[tuple[int, str, str]]:
        numbers = self.line_numbers or tuple(
            range(self.first_line, self.first_line + len(self.lines))
        )
        return zip(numbers, self.atoms, self.lines)


@dataclass(frozen=True)
class Finding:
    """One detailed checker observation."""

    kind: str
    severity: str
    detail: str
    residue: ResidueId | None = None
    resolved: bool = False

    def __str__(self) -> str:
        where = f" [{self.residue}]" if self.residue is not None else ""
        suffix = " (planned edit)" if self.resolved else ""
        return f"{self.severity:>7}  {self.kind}{where}: {self.detail}{suffix}"


@dataclass(frozen=True)
class PdbReport:
    """The complete analysis and preparation plan for one PDB."""

    pdb: Path
    residues: tuple[ResidueRecord, ...]
    findings: tuple[Finding, ...]
    instructions: tuple[PreparationInstruction, ...]
    notes: tuple[str, ...]
    hydrogen_state: str
    record_counts: Mapping[str, int]
    atom_flags: Mapping[str, tuple[ResidueId, ...]]
    conversions: tuple[tuple[str, str], ...]
    unparameterised_names: tuple[str, ...]
    ncaas: tuple[ResidueId, ...] = ()
    ligands: tuple[ResidueId, ...] = ()
    convertible: tuple[ResidueId, ...] = ()
    solvent: tuple[ResidueId, ...] = ()
    additives: tuple[ResidueId, ...] = ()
    salts: tuple[ResidueId, ...] = ()
    metals: tuple[ResidueId, ...] = ()

    def of_severity(self, severity: str) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.severity == severity)

    @property
    def fatal(self) -> tuple[Finding, ...]:
        return self.of_severity("fatal")

    @property
    def tleap_ready(self) -> bool:
        return not self.fatal

    @property
    def blocking(self) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.fatal if not finding.resolved)

    @property
    def fixable(self) -> bool:
        return not self.blocking

    @staticmethod
    def _shown(items: Sequence[object]) -> str:
        if not items:
            return "None"
        shown = ", ".join(str(item) for item in items[:8])
        return shown + (f" (+{len(items) - 8} more)" if len(items) > 8 else "")

    def summary(self) -> str:
        lines = [f"pdb_check: {self.pdb}"]
        lines.append(f"  {len(self.residues)} residue(s)")
        lines.append("  Flagged atoms:")
        for category in ("solvent", "additives", "salts", "metals"):
            lines.append(f"    {category}: {self._shown(self.atom_flags[category])}")
        lines.append("  Flagged residues:")
        lines.append(f"    hydrogenation state: {self.hydrogen_state}")
        conversion_text = tuple(
            f"{source} -> {target}" for source, target in self.conversions
        )
        lines.append(f"    conversions: {self._shown(conversion_text)}")
        lines.append(
            "    names lacking library parameters: "
            f"{self._shown(self.unparameterised_names)}"
        )
        lines.append("  Flagged records:")
        for record in ("MODEL", "altLocs", "ANISOU", "SIGATM", "SIGUIJ", "CONECT"):
            lines.append(f"    {record}: {self.record_counts[record]}")

        lines.append("  detailed findings:")
        if self.findings:
            lines.extend(f"    {finding}" for finding in self.findings)
        else:
            lines.append("    None")

        lines.append("  planned edits:")
        if self.notes:
            lines.extend(f"    {note}" for note in self.notes)
        else:
            lines.append("    None")

        if self.tleap_ready:
            verdict = f"{self.pdb.stem} is ready for tleap as it stands"
        elif self.fixable:
            verdict = (
                f"{self.pdb.stem} is NOT ready as it stands; the planned edits "
                "should resolve all blocking findings"
            )
        else:
            reasons = "; ".join(finding.detail for finding in self.blocking[:2])
            verdict = f"{self.pdb.stem} is NOT ready; {reasons}"
        lines.append(f"  verdict: {verdict}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def _normalise_checker_config(
    *,
    remove_atoms: Iterable[str] | None,
    remove_records: Iterable[str] | None,
    keep_model: int,
    convert_res: Mapping[str, str] | None,
    resolve_nonunique_resids: ResidueResolution,
    keep_altloc: str,
    library: ResidueLibrary,
) -> CheckerConfig:
    atom_values = (
        (remove_atoms,)
        if isinstance(remove_atoms, str)
        else remove_atoms
    )
    atoms = _DEFAULT_REMOVE_ATOMS if atom_values is None else frozenset(
        str(value).strip().lower() for value in atom_values
    )
    unknown_atoms = atoms - _ATOM_REMOVALS
    if unknown_atoms:
        raise ValueError(
            f"unknown remove_atoms categories: {sorted(unknown_atoms)}; "
            f"expected {sorted(_ATOM_REMOVALS)}"
        )

    raw_records = (
        _DEFAULT_REMOVE_RECORDS
        if remove_records is None
        else ((remove_records,) if isinstance(remove_records, str) else remove_records)
    )
    records: set[str] = set()
    unknown_records: list[str] = []
    for value in raw_records:
        token = str(value).strip().lower()
        if token in _RECORD_NAMES:
            records.add(_RECORD_NAMES[token])
        else:
            unknown_records.append(str(value))
    if unknown_records:
        raise ValueError(
            f"unknown remove_records values: {sorted(unknown_records)}; expected "
            "altLocs, ANISOU, SIGATM, SIGUIJ, or CONECT"
        )
    if not isinstance(keep_model, int) or isinstance(keep_model, bool) or keep_model < 1:
        raise ValueError("keep_model must be a positive MODEL serial")
    if resolve_nonunique_resids not in ("auto", "chain", "resnum"):
        raise ValueError(
            "resolve_nonunique_resids must be 'auto', 'chain', or 'resnum'"
        )
    preferred = str(keep_altloc).strip().upper()
    if len(preferred) != 1:
        raise ValueError("keep_altloc must be one alternate-location character")

    requested = _DEFAULT_CONVERT_RES if convert_res is None else convert_res
    conversions: list[tuple[str, str]] = []
    for raw_source, raw_target in requested.items():
        source = str(raw_source).strip().upper()
        target = str(raw_target).strip().upper()
        if not source or not target or len(source) > 3 or len(target) > 3:
            raise ValueError(
                f"conversion residue names must be one to three characters: "
                f"{raw_source!r} -> {raw_target!r}"
            )
        if not is_canonical(target) and target not in library:
            raise ValueError(
                f"conversion target {target!r} is neither canonical nor present "
                "in the resolved residue library"
            )
        category = _public_atom_category(source)
        if category is not None and category in atoms:
            raise ValueError(
                f"contradictory preprocessing options: {source} is explicitly "
                f"converted but its {category!r} category is selected for removal"
            )
        conversions.append((source, target))

    return CheckerConfig(
        remove_atoms=frozenset(atoms),
        remove_records=frozenset(records),
        keep_model=keep_model,
        convert_res=tuple(sorted(conversions)),
        resolve_nonunique_resids=resolve_nonunique_resids,
        keep_altloc=preferred,
    )


def _record_name(line: str) -> str:
    return line[:6].upper().rstrip()


def _model_serial(line: str, ordinal: int) -> int:
    raw = line[10:14].strip()
    return int(raw) if raw.isdigit() else ordinal


def _model_membership(lines: Sequence[str]) -> tuple[list[int | None], list[int]]:
    membership: list[int | None] = []
    serials: list[int] = []
    current: int | None = None
    ordinal = 0
    for line in lines:
        record = _record_name(line)
        if record == "MODEL":
            ordinal += 1
            current = _model_serial(line, ordinal)
            serials.append(current)
            membership.append(None)
        elif record == "ENDMDL":
            membership.append(None)
            current = None
        else:
            membership.append(current)
    return membership, serials


def _selected_line(
    line: str,
    membership: int | None,
    *,
    has_models: bool,
    keep_model: int,
) -> bool:
    if not has_models:
        return True
    if _record_name(line) in ("MODEL", "ENDMDL"):
        return False
    return membership is None or membership == keep_model


def read_residues(
    pdb: PathLike,
    *,
    keep_model: int = 1,
) -> tuple[list[ResidueRecord], dict[str, Any]]:
    """Read residues from one actual MODEL serial and collect exact raw counts."""
    path = resolve_path(pdb, kind="input pdb")
    lines = path.read_text(encoding="utf-8").splitlines()
    membership, serials = _model_membership(lines)
    if serials and keep_model not in serials:
        raise ValueError(
            f"MODEL serial {keep_model} is not present in {path}; available: {serials}"
        )

    names = ("MODEL", "altLocs", "ANISOU", "SIGATM", "SIGUIJ", "CONECT")
    counts = Counter({name: 0 for name in names})
    for line in lines:
        record = _record_name(line)
        if record in ("MODEL", "ANISOU", "SIGATM", "SIGUIJ", "CONECT"):
            counts[record] += 1
        if is_atom_line(line) and line[16:17].strip():
            counts["altLocs"] += 1

    residues: list[ResidueRecord] = []
    chain_ends: set[int] = set()
    current_key: tuple[str, int | None, str, str] | None = None
    segment = 0
    has_models = bool(serials)
    for line_number, (line, model) in enumerate(zip(lines, membership), start=1):
        if not _selected_line(
            line, model, has_models=has_models, keep_model=keep_model
        ):
            continue
        record = _record_name(line)
        if record == "TER":
            if residues:
                chain_ends.add(len(residues) - 1)
            current_key = None
            segment += 1
            continue
        if not is_atom_line(line):
            continue

        name = str(pdb_extract_info(line, "residue_name", line_number=line_number) or "")
        atom = str(pdb_extract_info(line, "atom_name", line_number=line_number) or "")
        chain = str(pdb_extract_info(line, "chain_id", line_number=line_number) or "")
        icode = str(pdb_extract_info(line, "insertion_code", line_number=line_number) or "")
        number_field = PDB_FIELDS["residue_number"]
        raw_number = line[number_field.start:number_field.stop]
        resnum = (
            int(pdb_extract_info(line, "residue_number", line_number=line_number))
            if raw_number.strip()
            else None
        )
        key = (chain, resnum, icode, name)
        if key != current_key:
            residues.append(
                ResidueRecord(
                    id=ResidueId(chain, resnum, icode, name),
                    atoms=(atom,),
                    lines=(line,),
                    terminus="",
                    first_line=line_number,
                    line_numbers=(line_number,),
                    segment=segment,
                )
            )
        else:
            previous = residues[-1]
            residues[-1] = ResidueRecord(
                id=previous.id,
                atoms=previous.atoms + (atom,),
                lines=previous.lines + (line,),
                terminus=previous.terminus,
                first_line=previous.first_line,
                line_numbers=previous.line_numbers + (line_number,),
                segment=previous.segment,
            )
        current_key = key

    residues = _assign_termini(residues, chain_ends)
    facts: dict[str, Any] = {
        "models": len(serials) if serials else 1,
        "model_serials": serials,
        "record_counts": dict(counts),
        "alt_locs": sorted(
            {
                line[16:17].strip()
                for line, model in zip(lines, membership)
                if is_atom_line(line)
                and line[16:17].strip()
                and _selected_line(
                    line, model, has_models=has_models, keep_model=keep_model
                )
            }
        ),
        "has_anisou": any(counts[name] for name in ("ANISOU", "SIGATM", "SIGUIJ")),
    }
    return residues, facts


def _assign_termini(
    residues: list[ResidueRecord], chain_ends: set[int]
) -> list[ResidueRecord]:
    polymer = [index for index, record in enumerate(residues) if is_canonical(record.id.name)]
    if not polymer:
        return residues
    starts: set[int] = set()
    ends: set[int] = set()
    previous: int | None = None
    for index in polymer:
        previous_number = residues[previous].id.number if previous is not None else None
        number = residues[index].id.number
        new_chain = (
            previous is None
            or residues[index].id.chain != residues[previous].id.chain
            or residues[index].segment != residues[previous].segment
            or (
                number is not None
                and previous_number is not None
                and number < previous_number
            )
            or any(previous <= end < index for end in chain_ends)
        )
        if new_chain:
            starts.add(index)
            if previous is not None:
                ends.add(previous)
        previous = index
    if previous is not None:
        ends.add(previous)

    result = list(residues)
    for index in starts | ends:
        terminus = "N" if index in starts else "C"
        record = result[index]
        result[index] = ResidueRecord(
            id=record.id,
            atoms=record.atoms,
            lines=record.lines,
            terminus=terminus,
            first_line=record.first_line,
            line_numbers=record.line_numbers,
            segment=record.segment,
        )
    return result


def _directory_pdbs(directory: Path, suffix: str = TRDY_SUFFIX) -> list[Path]:
    pdbs = sorted(path for path in directory.glob("*.pdb") if path.is_file())
    if not pdbs:
        raise FileNotFoundError(f"no .pdb files in {directory}")
    fresh = [path for path in pdbs if not path.stem.endswith(suffix)]
    if not fresh:
        raise FileNotFoundError(
            f"every .pdb in {directory} already ends in {suffix!r}"
        )
    names = [path.stem for path in fresh]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate PDB System names in {directory}: {duplicates}")
    return [path.resolve() for path in fresh]


def pdb_check(
    pdb_source: PathLike,
    *,
    remove_atoms: Iterable[str] | None = None,
    remove_records: Iterable[str] | None = None,
    keep_model: int = 1,
    convert_res: Mapping[str, str] | None = None,
    resolve_nonunique_resids: ResidueResolution = "auto",
    keep_altloc: str = "A",
    report: bool = True,
    library: ResidueLibrary | None = None,
    experiment_dir: PathLike | None = None,
    extra_lib_dirs: Iterable[PathLike] = (),
) -> PreparationPlan:
    """Inspect one PDB or directory and return a keyed preparation plan.

    ``None`` selects the immutable default for ``remove_atoms``,
    ``remove_records``, and ``convert_res``. Passing an empty iterable or
    mapping disables the corresponding operation.
    """
    source = Path(pdb_source).expanduser()
    if not source.exists():
        raise FileNotFoundError(f"pdb source does not exist: {source}")
    resolved_library = library or load_libraries(
        extra_lib_dirs, experiment_dir=experiment_dir
    )
    config = _normalise_checker_config(
        remove_atoms=remove_atoms,
        remove_records=remove_records,
        keep_model=keep_model,
        convert_res=convert_res,
        resolve_nonunique_resids=resolve_nonunique_resids,
        keep_altloc=keep_altloc,
        library=resolved_library,
    )
    pdbs = _directory_pdbs(source) if source.is_dir() else [resolve_path(source, kind="input pdb")]
    plan: PreparationPlan = {}
    for pdb in pdbs:
        checked = _check_one(
            pdb, report=report, library=resolved_library, config=config
        )
        if pdb.stem in plan:
            raise ValueError(f"duplicate PDB System name {pdb.stem!r}")
        plan[pdb.stem] = [list(instruction) for instruction in checked.instructions]
    return plan


def _default_config(library: ResidueLibrary) -> CheckerConfig:
    return _normalise_checker_config(
        remove_atoms=None,
        remove_records=None,
        keep_model=1,
        convert_res=None,
        resolve_nonunique_resids="auto",
        keep_altloc="A",
        library=library,
    )


def _check_one(
    pdb: Path,
    *,
    report: bool,
    library: ResidueLibrary,
    config: CheckerConfig | None = None,
) -> PdbReport:
    config = config or _default_config(library)
    lines = pdb.read_text(encoding="utf-8").splitlines()
    membership, model_serials = _model_membership(lines)
    if model_serials and config.keep_model not in model_serials:
        raise ValueError(
            f"MODEL serial {config.keep_model} is not present in {pdb}; "
            f"available: {model_serials}"
        )
    residues, facts = read_residues(pdb, keep_model=config.keep_model)
    record_counts = facts["record_counts"]
    conversions = config.conversions
    findings: list[Finding] = []
    notes: list[str] = []
    edits: dict[int, list[tuple[str, str]]] = defaultdict(list)
    deletes: set[int] = set()

    def delete(line_number: int) -> None:
        deletes.add(line_number)
        edits.pop(line_number, None)

    def edit(line_number: int, feature: str, value: str) -> None:
        if line_number not in deletes and (feature, value) not in edits[line_number]:
            edits[line_number].append((feature, value))

    if model_serials:
        for line_number, (line, model) in enumerate(zip(lines, membership), start=1):
            record = _record_name(line)
            if record in ("MODEL", "ENDMDL") or (
                model is not None and model != config.keep_model
            ):
                delete(line_number)
        findings.append(
            Finding(
                "models",
                "fatal" if len(model_serials) > 1 else "info",
                f"MODEL serials {model_serials}; selected {config.keep_model}",
                resolved=True,
            )
        )
        notes.append(
            f"keep MODEL serial {config.keep_model} and remove all MODEL/ENDMDL markers"
        )

    selected_numbers = {
        number
        for number, (line, model) in enumerate(zip(lines, membership), start=1)
        if _selected_line(
            line,
            model,
            has_models=bool(model_serials),
            keep_model=config.keep_model,
        )
    }

    if facts["alt_locs"]:
        enabled = "altlocs" in config.remove_records
        findings.append(
            Finding(
                "alternate_locations",
                "fatal",
                f"alternate conformations {facts['alt_locs']} occur on "
                f"{record_counts['altLocs']} atom line(s)",
                resolved=enabled,
            )
        )
        if enabled:
            residue_by_line = {
                line_number: residue_index
                for residue_index, residue in enumerate(residues)
                for line_number in residue.line_numbers
            }
            changed = _plan_altlocs(
                lines,
                selected_numbers,
                residue_by_line=residue_by_line,
                preferred=config.keep_altloc,
                edit=edit,
                delete=delete,
            )
            notes.append(
                f"resolve {changed} alternate-location atom line(s), preferring "
                f"{config.keep_altloc}"
            )

    for record in ("ANISOU", "SIGATM", "SIGUIJ", "CONECT"):
        count = record_counts[record]
        if count:
            enabled = record in config.remove_records
            findings.append(
                Finding(
                    record.lower(),
                    "info",
                    f"{count} {record} record(s) present",
                    resolved=enabled,
                )
            )
            if enabled:
                for line_number, line in enumerate(lines, start=1):
                    if _record_name(line) == record:
                        delete(line_number)
                notes.append(f"remove {count} {record} record(s)")

    atom_groups: dict[str, list[ResidueRecord]] = {
        "solvent": [],
        "additives": [],
        "salts": [],
        "metals": [],
    }
    for residue in residues:
        category = _public_atom_category(residue.id.name)
        if category is not None:
            atom_groups[category].append(residue)

    for category, grouped in atom_groups.items():
        if not grouped:
            continue
        removing = category in config.remove_atoms
        findings.append(
            Finding(
                f"{category}_atoms",
                "warning",
                f"{len(grouped)} {category} residue(s) present",
                resolved=removing,
            )
        )
        if removing:
            count = 0
            for residue in grouped:
                for line_number in residue.line_numbers:
                    delete(line_number)
                    count += 1
            notes.append(f"remove {count} {category} atom line(s)")

    identity_residues = [
        residue
        for residue in residues
        if _public_atom_category(residue.id.name) not in config.remove_atoms
    ]
    duplicates = _duplicate_identifiers(identity_residues)
    blank_numbers = [
        record for record in identity_residues if record.id.number is None
    ]
    if duplicates or blank_numbers:
        strategy, repair = _plan_identifier_repair(
            identity_residues, config.resolve_nonunique_resids
        )
        for line_number, feature, value in repair:
            edit(int(line_number), str(feature), str(value))
        examples = [str(records[0].id) for records in duplicates.values()]
        examples.extend(str(record.id) for record in blank_numbers)
        findings.append(
            Finding(
                "nonunique_residue_identifiers",
                "fatal",
                "blank or repeated chain/residue-number/insertion-code identities: "
                + ", ".join(examples[:4]),
                resolved=bool(repair),
            )
        )
        notes.append(
            f"repair residue identifiers using {strategy} ({len(repair)} atom-line edit(s))"
        )

    ncaas: list[ResidueId] = []
    ligands: list[ResidueId] = []
    convertible: list[ResidueId] = []
    conversion_pairs: set[tuple[str, str]] = set()
    unparameterised_names: set[str] = set()
    hydrogen_states: list[bool] = []

    for residue in residues:
        category = _public_atom_category(residue.id.name)
        # These names are supplied by Amber's solvent/ion scripts rather than
        # the protein residue library. They remain visible in Flagged atoms,
        # but are not misreported as unparameterised ligands when retained.
        if category is not None:
            continue
        source_name = residue.id.name.upper()
        target = conversions.get(source_name)
        if target is not None:
            ncaas.append(residue.id)
            convertible.append(residue.id)
            conversion_pairs.add((source_name, target))
            if source_name not in library:
                unparameterised_names.add(source_name)
            findings.append(
                Finding(
                    "convertible_residue",
                    "fatal",
                    f"{source_name} is planned for conversion to {target}",
                    residue.id,
                    resolved=True,
                )
            )
            _plan_conversion(residue, source_name, target, edit=edit, delete=delete)
            continue

        if not is_canonical(source_name):
            ncaas.append(residue.id)
            entry = library.get(source_name)
            if entry is None:
                ligands.append(residue.id)
                unparameterised_names.add(source_name)
                findings.append(
                    Finding(
                        "unparameterised_residue",
                        "fatal",
                        f"{source_name} is not canonical and has no residue-library entry",
                        residue.id,
                    )
                )
            else:
                findings.append(
                    Finding(
                        "library_residue",
                        "info",
                        f"parameters found: {entry.describe()}",
                        residue.id,
                    )
                )
                if entry.atoms:
                    unexpected = sorted(set(residue.atoms) - entry.atoms)
                    if unexpected:
                        findings.append(
                            Finding(
                                "unexpected_atoms",
                                "fatal",
                                f"atom(s) {unexpected} are absent from the {source_name} library unit",
                                residue.id,
                            )
                        )
                if not entry.has_parameters:
                    findings.append(
                        Finding(
                            "no_frcmod",
                            "warning",
                            f"{source_name} has a unit but no frcmod",
                            residue.id,
                        )
                    )
            continue

        if source_name in PDB_RESIDUE_ALIASES:
            findings.append(
                Finding(
                    "residue_alias",
                    "info",
                    f"{source_name} will be built as {canonical_name(source_name)}",
                    residue.id,
                )
            )
        hydrogen_states.append(_check_canonical(residue, findings, config))

    for source, target in sorted(conversion_pairs):
        converted_lines = sum(
            len(residue.line_numbers)
            for residue in residues
            if residue.id.name.upper() == source
        )
        notes.append(
            f"convert {converted_lines} {source} atom line(s) to {target}"
        )

    hydrogen_state = _hydrogen_state(hydrogen_states)
    if "hydrogens" in config.remove_atoms:
        removed_hydrogens = 0
        for residue in residues:
            for line_number, atom, line in residue.indexed_atom_lines():
                element = pdb_extract_info(line, "element", line_number=line_number)
                if is_hydrogen(atom, residue.id.name, element):
                    delete(line_number)
                    removed_hydrogens += 1
        if removed_hydrogens:
            notes.append(f"remove {removed_hydrogens} hydrogen atom line(s)")
    if hydrogen_state == "partial":
        findings.append(
            Finding(
                "partial_hydrogens",
                "warning",
                "the selected model is only partially hydrogenated",
                resolved="hydrogens" in config.remove_atoms,
            )
        )

    atom_deletions = any(
        is_atom_line(lines[line_number - 1]) for line_number in deletes
    )
    if record_counts["CONECT"] and "CONECT" not in config.remove_records and atom_deletions:
        findings.append(
            Finding(
                "stale_conect",
                "warning",
                "CONECT is retained while atom deletion may leave stale serial references",
            )
        )

    instructions = _finalise_instructions(lines, edits, deletes)
    result = PdbReport(
        pdb=pdb,
        residues=tuple(residues),
        findings=tuple(_sorted(findings)),
        instructions=tuple(instructions),
        notes=tuple(notes),
        hydrogen_state=hydrogen_state,
        record_counts=MappingProxyType(dict(record_counts)),
        atom_flags=MappingProxyType(
            {
                category: tuple(record.id for record in grouped)
                for category, grouped in atom_groups.items()
            }
        ),
        conversions=tuple(sorted(conversion_pairs)),
        unparameterised_names=tuple(sorted(unparameterised_names)),
        ncaas=tuple(ncaas),
        ligands=tuple(ligands),
        convertible=tuple(convertible),
        solvent=tuple(record.id for record in atom_groups["solvent"]),
        additives=tuple(record.id for record in atom_groups["additives"]),
        salts=tuple(record.id for record in atom_groups["salts"]),
        metals=tuple(record.id for record in atom_groups["metals"]),
    )
    if report:
        print(result.summary())
    return result


def _public_atom_category(residue_name: str) -> str | None:
    category = solvent_category(residue_name)
    if category == "waters":
        return "solvent"
    if category in ("ions", "salts"):
        return "salts"
    return category


def _check_canonical(
    residue: ResidueRecord,
    findings: list[Finding],
    config: CheckerConfig,
) -> bool:
    template = residue_template(residue.id.name, residue.terminus)  # type: ignore[arg-type]
    if template is None:
        template = residue_template(residue.id.name)
    if template is None:
        return False
    found = set(residue.atoms)
    unexpected = sorted(found - template.all_atoms)
    if unexpected:
        unexpected_lines = [
            (number, atom, line)
            for number, atom, line in residue.indexed_atom_lines()
            if atom in unexpected
        ]
        resolved = bool(unexpected_lines) and "hydrogens" in config.remove_atoms and all(
            is_hydrogen(
                atom,
                residue.id.name,
                pdb_extract_info(line, "element", line_number=number),
            )
            for number, atom, line in unexpected_lines
        )
        findings.append(
            Finding(
                "unexpected_atoms",
                "fatal",
                f"atom(s) {unexpected} are absent from the {template.name} template",
                residue.id,
                resolved=resolved,
            )
        )
    missing = sorted(atom for atom in template.heavy - found if atom != "OXT")
    if missing:
        findings.append(
            Finding(
                "missing_heavy_atoms",
                "warning",
                f"missing {missing}; tleap will build them using inferred geometry",
                residue.id,
            )
        )
    return bool(residue.hydrogens)


def _hydrogen_state(states: Sequence[bool]) -> str:
    if not states or not any(states):
        return "none"
    return "all" if all(states) else "partial"


def _sorted(findings: Iterable[Finding]) -> list[Finding]:
    return sorted(
        findings,
        key=lambda finding: (
            SEVERITIES.index(finding.severity),
            finding.kind,
            str(finding.residue),
        ),
    )


def _duplicate_identifiers(
    residues: Sequence[ResidueRecord],
) -> dict[tuple[str, int | None, str], list[ResidueRecord]]:
    grouped: dict[tuple[str, int | None, str], list[ResidueRecord]] = defaultdict(list)
    for residue in residues:
        if residue.id.number is not None:
            grouped[residue.id.identity].append(residue)
    return {
        identity: records
        for identity, records in grouped.items()
        if len(records) > 1
    }


def _plan_identifier_repair(
    residues: Sequence[ResidueRecord], mode: ResidueResolution
) -> tuple[str, list[PreparationInstruction]]:
    duplicates = _duplicate_identifiers(residues)
    blanks = any(residue.id.number is None for residue in residues)
    cross_ter_only = bool(duplicates) and not blanks and all(
        len({record.segment for record in records}) == len(records)
        for records in duplicates.values()
    )
    strategy = mode
    if mode == "auto":
        strategy = "chain" if cross_ter_only else "resnum"
    if strategy == "chain":
        try:
            return "chain", _plan_chain_repair(residues)
        except ValueError:
            if mode == "chain":
                raise
            return "resnum", _plan_resnum_repair(residues)
    return "resnum", _plan_resnum_repair(residues)


def _plan_chain_repair(
    residues: Sequence[ResidueRecord],
) -> list[PreparationInstruction]:
    if any(residue.id.number is None for residue in residues):
        raise ValueError("chain repair cannot resolve blank residue numbers")
    by_segment: dict[int, list[ResidueRecord]] = defaultdict(list)
    for residue in residues:
        by_segment[residue.segment].append(residue)
    used = {residue.id.chain for residue in residues if residue.id.chain}
    seen: set[tuple[str, int | None, str]] = set()
    instructions: list[PreparationInstruction] = []
    for segment in sorted(by_segment):
        records = by_segment[segment]
        identities = [record.id.identity for record in records]
        if len(set(identities)) != len(identities):
            raise ValueError(
                "chain repair cannot resolve duplicate residue identifiers within "
                f"TER-delimited segment {segment + 1}"
            )
        conflicts = any(identity in seen for identity in identities)
        if conflicts:
            target = next(
                (candidate for candidate in string.ascii_uppercase if candidate not in used),
                None,
            )
            if target is None:
                raise ValueError("chain labels A-Z are exhausted")
            used.add(target)
            for record in records:
                for line_number in record.line_numbers:
                    instructions.append([line_number, "chain_id", target])
            identities = [
                (target, record.id.number, record.id.icode) for record in records
            ]
        seen.update(identities)
    return instructions


def _plan_resnum_repair(
    residues: Sequence[ResidueRecord],
) -> list[PreparationInstruction]:
    highest = max(
        (residue.id.number for residue in residues if residue.id.number is not None),
        default=0,
    )
    seen: set[tuple[str, int | None, str]] = set()
    instructions: list[PreparationInstruction] = []
    for residue in residues:
        identity = residue.id.identity
        if residue.id.number is None or identity in seen:
            highest += 1
            for line_number in residue.line_numbers:
                instructions.append([line_number, "residue_number", str(highest)])
            identity = (residue.id.chain, highest, residue.id.icode)
        seen.add(identity)
    return instructions


def _altloc_key(
    line: str,
    line_number: int,
    residue_by_line: Mapping[int, int],
) -> tuple[int, str]:
    return (
        residue_by_line.get(line_number, line_number),
        str(pdb_extract_info(line, "atom_name", line_number=line_number) or ""),
    )


def _plan_altlocs(
    lines: Sequence[str],
    selected_numbers: set[int],
    *,
    residue_by_line: Mapping[int, int],
    preferred: str,
    edit: Any,
    delete: Any,
) -> int:
    choices: dict[tuple[int, str], str] = {}
    for line_number, line in enumerate(lines, start=1):
        if line_number not in selected_numbers or not is_atom_line(line):
            continue
        altloc = line[16:17].strip().upper()
        if not altloc:
            continue
        key = _altloc_key(line, line_number, residue_by_line)
        if key not in choices or (choices[key] != preferred and altloc == preferred):
            choices[key] = altloc
    changed = 0
    for line_number, line in enumerate(lines, start=1):
        if line_number not in selected_numbers or not is_atom_line(line):
            continue
        altloc = line[16:17].strip().upper()
        if not altloc:
            continue
        if choices[_altloc_key(line, line_number, residue_by_line)] == altloc:
            edit(line_number, "alt_loc", " ")
        else:
            delete(line_number)
        changed += 1
    return changed


def _plan_conversion(
    residue: ResidueRecord,
    source: str,
    target: str,
    *,
    edit: Any,
    delete: Any,
) -> None:
    mse_to_met = source == "MSE" and target == "MET"
    for line_number, atom, _line in residue.indexed_atom_lines():
        if not mse_to_met and atom.upper() not in _BACKBONE:
            delete(line_number)
            continue
        edit(line_number, "record_type", "ATOM")
        edit(line_number, "residue_name", target)
        if mse_to_met and atom.upper() == "SE":
            edit(line_number, "element", "S")
            edit(line_number, "atom_name", "SD")


def _finalise_instructions(
    lines: Sequence[str],
    edits: Mapping[int, Sequence[tuple[str, str]]],
    deletes: set[int],
) -> list[PreparationInstruction]:
    instructions: list[PreparationInstruction] = []
    for line_number in sorted(set(edits) | deletes):
        if not 1 <= line_number <= len(lines):
            raise ValueError(
                f"preparation instruction targets invalid source line {line_number}"
            )
        if line_number in deletes:
            instructions.append([line_number, DELETE, ""])
            continue
        for feature, value in edits[line_number]:
            if feature not in PDB_FIELDS:
                raise ValueError(f"preparation instruction uses unknown field {feature!r}")
            instructions.append([line_number, feature, value])
    return instructions


__all__ = [
    "CheckerConfig",
    "Finding",
    "PdbReport",
    "PreparationInstruction",
    "PreparationPlan",
    "ResidueId",
    "ResidueRecord",
    "TRDY_SUFFIX",
    "pdb_check",
    "read_residues",
]
