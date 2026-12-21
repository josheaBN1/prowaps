"""Immutable scientific configuration and rendering helpers for tleap."""

from __future__ import annotations

import re
import warnings
from math import isfinite
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core import PathLike
from ..pdbtools import ResidueLibrary, read_residues


SOLVENT_COORDS: dict[str, str] = {
    "tip3p": "TIP3PBOX",
    "opc": "OPCBOX",
    "opc3": "OPC3BOX",
    "tip4pew": "TIP4PEWBOX",
    "spce": "SPCBOX",
    "fb3": "FB3BOX",
    "fb4": "FB4BOX",
}

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.+\-]+$")
_SAFE_UNIT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _name(value: str, *, field: str) -> str:
    result = str(value).strip()
    if not result or not _SAFE_NAME.fullmatch(result):
        raise ValueError(f"{field} must be a non-empty tleap name, got {value!r}")
    return result


def _geometry(value: Sequence[object]) -> tuple[str, float, float | None]:
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 3):
        raise ValueError(
            "solvent_geometry must be a two- or three-item list/tuple: "
            "('Oct'|'Box', positive buffer[, positive closeness])"
        )
    raw_kind, raw_buffer, *raw_closeness = value
    kind = str(raw_kind).strip().lower()
    if kind not in ("oct", "box"):
        raise ValueError("solvent_geometry geometry must be 'Oct' or 'Box'")
    try:
        buffer = float(raw_buffer)
    except (TypeError, ValueError) as error:
        raise ValueError("solvent_geometry buffer must be positive") from error
    if not isfinite(buffer) or buffer <= 0:
        raise ValueError("solvent_geometry buffer must be positive")
    closeness: float | None = None
    if raw_closeness:
        try:
            closeness = float(raw_closeness[0])
        except (TypeError, ValueError) as error:
            raise ValueError("solvent_geometry closeness must be positive") from error
        if not isfinite(closeness) or closeness <= 0:
            raise ValueError("solvent_geometry closeness must be positive")
    return kind.title(), buffer, closeness


def _normalise_ion_frcmod(value: str | None) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        raise ValueError("ion_frcmod cannot be empty")
    path = Path(raw)
    name = path.name
    if name.lower().startswith("frcmod."):
        name = name[7:]
    if not name or not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"invalid ion_frcmod name {value!r}")
    normalised = f"frcmod.{name}"
    return str(path.with_name(normalised)) if path.parent != Path(".") else normalised


def _quote(value: PathLike | str) -> str:
    # AmberTools accepts forward slashes on Windows.  They avoid the ambiguous
    # backslash escaping rules in tleap input files and keep retained scripts
    # portable and readable on both supported platforms.
    text = str(value).replace("\\", "/")
    if "\n" in text or "\r" in text:
        raise ValueError("tleap paths cannot contain newlines")
    return '"' + text.replace('"', '\\"') + '"'


@dataclass(frozen=True)
class TleapConfig:
    """One validated set of scientific tleap options."""

    ff: str
    solvent_ff: str
    solvent_coords: str
    solvent_geometry: tuple[str, float, float | None]
    ion_frcmod: str | None
    ion1: str
    ion2: str

    @classmethod
    def create(
        cls,
        *,
        ff: str = "ff14SB",
        solvent_ff: str = "tip3p",
        solvent_coords: str = "model-paired",
        solvent_geometry: Sequence[object] = ("Oct", 10.0),
        ion_frcmod: str | None = None,
        ion1: str = "Na+",
        ion2: str = "Cl-",
    ) -> "TleapConfig":
        force_field = _name(ff, field="ff")
        solvent = _name(solvent_ff, field="solvent_ff").lower()
        paired = SOLVENT_COORDS.get(solvent)
        requested_coords = str(solvent_coords).strip()
        if requested_coords == "model-paired":
            if paired is None:
                raise ValueError(
                    f"custom solvent_ff {solvent_ff!r} requires explicit solvent_coords"
                )
            coords = paired
        else:
            if not _SAFE_UNIT.fullmatch(requested_coords):
                raise ValueError(
                    f"solvent_coords must be a tleap unit name, got {solvent_coords!r}"
                )
            coords = requested_coords
            if paired is not None and coords.upper() != paired:
                warnings.warn(
                    f"solvent_coords {coords!r} does not match solvent_ff "
                    f"{solvent!r} (model-paired coordinates are {paired})",
                    UserWarning,
                    stacklevel=3,
                )
        frcmod = _normalise_ion_frcmod(ion_frcmod)
        if frcmod is not None:
            lower = Path(frcmod).name.lower()
            recognised = next(
                (
                    model
                    for model in SOLVENT_COORDS
                    if lower.endswith(f"_{model}")
                ),
                None,
            )
            if recognised is not None and recognised != solvent:
                warnings.warn(
                    f"ion_frcmod {frcmod!r} appears parameterised for {recognised}, "
                    f"not solvent_ff {solvent!r}",
                    UserWarning,
                    stacklevel=3,
                )
        return cls(
            ff=force_field,
            solvent_ff=solvent,
            solvent_coords=coords,
            solvent_geometry=_geometry(solvent_geometry),
            ion_frcmod=frcmod,
            ion1=_name(ion1, field="ion1"),
            ion2=_name(ion2, field="ion2"),
        )

    @property
    def solvation_command(self) -> str:
        geometry, buffer, closeness = self.solvent_geometry
        command = f"solvate{geometry} sys {self.solvent_coords} {buffer}"
        return command if closeness is None else f"{command} {closeness}"

    @property
    def ion_parameter_command(self) -> str:
        if self.ion_frcmod is None:
            return ""
        argument = (
            self.ion_frcmod
            if _SAFE_NAME.fullmatch(self.ion_frcmod)
            else _quote(self.ion_frcmod)
        )
        return f"loadAmberParams {argument}"


def library_load_commands(pdb: Path, library: ResidueLibrary) -> str:
    """Render only the residue-library entries used by ``pdb``."""
    residues, _ = read_residues(pdb)
    names = list(dict.fromkeys(record.id.name.upper() for record in residues))
    unit_files: list[Path] = []
    frcmod_files: list[Path] = []
    seen_units: set[Path] = set()
    seen_frcmods: set[Path] = set()
    for name in names:
        entry = library.get(name)
        if entry is None:
            continue
        for path in entry.unit_files:
            resolved = path.resolve()
            if resolved not in seen_units:
                seen_units.add(resolved)
                unit_files.append(resolved)
        for path in entry.frcmod_files:
            resolved = path.resolve()
            if resolved not in seen_frcmods:
                seen_frcmods.add(resolved)
                frcmod_files.append(resolved)

    commands: list[str] = []
    for path in unit_files:
        command = "loadoff" if path.suffix.lower() in (".lib", ".off") else "loadAmberPrep"
        commands.append(f"{command} {_quote(path)}")
    commands.extend(f"loadAmberParams {_quote(path)}" for path in frcmod_files)
    return "\n".join(commands)


__all__: list[str] = []
