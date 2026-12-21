"""Transactional version-5 System Builds."""

from __future__ import annotations

import logging
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..core import LayoutError, PathLike, ProwapsError, ensure_dir
from ..pdbtools import ResidueLibrary, TRDY_SUFFIX, load_libraries
from ..MD import build_system, read_prmtop_flag
from ..MD._numbering import _restore_build_numbering
from ..MD._tleap import TleapConfig
from .layout import SystemLayout, system_name_for_pdb
from .subjects import SystemSubjects, normalize_system_subjects

if TYPE_CHECKING:
    from .experiment import Experiment

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildFailure:
    """One failed System Build retained for inspection."""

    system: str
    source: Path
    quarantine: Path
    error: Exception


class BuildAggregateError(ProwapsError):
    """Raised after every requested PDB has been attempted."""

    def __init__(
        self,
        successful_systems: Sequence[str],
        failures: Sequence[BuildFailure],
    ) -> None:
        self.successful_systems = tuple(successful_systems)
        self.failures = tuple(failures)
        summary = "; ".join(
            f"{failure.system}: {type(failure.error).__name__}: {failure.error}"
            for failure in self.failures
        )
        super().__init__(f"{len(self.failures)} System Build(s) failed after all attempts: {summary}")


class _BuildAttemptFailed(Exception):
    def __init__(self, quarantine: Path, error: Exception) -> None:
        self.quarantine = quarantine
        self.error = error
        super().__init__(str(error))


def _prefer_original(pdbs: Sequence[Path]) -> list[tuple[str, Path]]:
    by_system: dict[str, Path] = {}
    for pdb in pdbs:
        name = system_name_for_pdb(pdb)
        prepared = pdb.stem.endswith(TRDY_SUFFIX)
        if name not in by_system or not prepared:
            by_system[name] = pdb.resolve()
    return [(name, by_system[name]) for name in sorted(by_system)]


def _prepared_name(source: Path) -> str:
    return f"input_{source.name}" if source.name == "system.pdb" else source.name


def _quarantine_path(system_dir: Path) -> Path:
    first = system_dir / "build_failed"
    if not first.exists():
        return first
    index = 2
    while (candidate := system_dir / f"build_failed_{index:02d}").exists():
        index += 1
    return candidate


_TEXT_ARTIFACT_SUFFIXES = frozenset({".in", ".json", ".jsonl", ".log", ".md", ".out", ".txt"})


def _rebase_retained_paths(directory: Path, source: Path, destination: Path) -> None:
    """Rewrite staging paths before text artifacts become durable records."""
    old = str(source.resolve()).replace("\\", "/")
    new = str(destination.resolve()).replace("\\", "/")
    forbidden = ("/.build_pending_", "/.build_previous_", "/prowaps_")
    for artifact in directory.rglob("*"):
        if not artifact.is_file() or artifact.suffix.lower() not in _TEXT_ARTIFACT_SUFFIXES:
            continue
        try:
            text = artifact.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        updated = text.replace(old, new)
        if any(token in updated for token in forbidden):
            raise LayoutError(
                f"retained Build artifact {artifact} contains a temporary path"
            )
        if updated != text:
            artifact.write_text(updated, encoding="utf-8")


class ExperimentBuild:
    """Own isolation, validation, quarantine, and atomic Build promotion."""

    def __init__(self, experiment: "Experiment") -> None:
        self.experiment = experiment

    def build(
        self,
        pdb_source: PathLike | None = None,
        *,
        force: bool = False,
        subjects: SystemSubjects = None,
        ff: str = "ff14SB",
        solvent_ff: str = "tip3p",
        solvent_coords: str = "model-paired",
        solvent_geometry: Sequence[object] = ("Oct", 10.0),
        ion_frcmod: str | None = None,
        ion1: str | None = None,
        ion2: str | None = None,
        library: ResidueLibrary | None = None,
        extra_lib_dirs: Iterable[PathLike] = (),
    ) -> dict[str, SystemLayout]:
        config = TleapConfig.create(
            ff=ff,
            solvent_ff=solvent_ff,
            solvent_coords=solvent_coords,
            solvent_geometry=solvent_geometry,
            ion_frcmod=ion_frcmod,
            ion1=self.experiment.ion1 if ion1 is None else ion1,
            ion2=self.experiment.ion2 if ion2 is None else ion2,
        )
        resolved_library = library or load_libraries(
            extra_lib_dirs, experiment_dir=self.experiment.layout.root
        )
        candidates = self._candidates(pdb_source, subjects)
        successes: dict[str, SystemLayout] = {}
        failures: list[BuildFailure] = []
        for name, source in candidates:
            try:
                successes[name] = self._build_one(
                    name,
                    source,
                    force=force,
                    config=config,
                    library=resolved_library,
                )
            except _BuildAttemptFailed as attempt:
                error = attempt.error
                quarantine = attempt.quarantine
                failures.append(
                    BuildFailure(name, source, quarantine, error)
                )
                self.experiment.log.record(
                    "build_failed",
                    f"{name}: {type(error).__name__}: {error}",
                    system=name,
                    phase="build",
                    status="failed",
                    source=source,
                    quarantine=quarantine,
                )
        if successes:
            self.experiment._persist_settings()
        if failures:
            raise BuildAggregateError(tuple(successes), failures)
        return successes

    def _candidates(
        self,
        pdb_source: PathLike | None,
        subjects: SystemSubjects,
    ) -> list[tuple[str, Path]]:
        if pdb_source is None:
            candidates = [
                (system.name, system.prepared_source)
                for system in self.experiment.layout.require_systems()
            ]
        else:
            source = Path(pdb_source).expanduser()
            if not source.exists():
                raise FileNotFoundError(f"PDB source does not exist: {source}")
            if source.is_dir():
                pdbs = sorted(path for path in source.glob("*.pdb") if path.is_file())
                if not pdbs:
                    raise LayoutError(f"no PDB files in {source}")
                candidates = _prefer_original(pdbs)
            else:
                candidates = [(system_name_for_pdb(source), source.resolve())]
        wanted = normalize_system_subjects(subjects, field="subjects")
        if wanted is None:
            return candidates
        available = {name for name, _ in candidates}
        missing = [name for name in wanted if name not in available]
        if missing:
            raise LayoutError(f"requested Systems did not match the PDB source: {missing}")
        by_name = dict(candidates)
        return [(name, by_name[name]) for name in wanted]

    def _build_one(
        self,
        name: str,
        source: Path,
        *,
        force: bool,
        config: TleapConfig,
        library: ResidueLibrary,
    ) -> SystemLayout:
        system = self.experiment.layout.system(name)
        if system.is_built and not force:
            log.info("%s: reusing validated Build", name)
            return system

        if system.is_built and force and system.sims():
            raise LayoutError("cannot replace a topology used by simulations; build under a new system name")
        ensure_dir(system.dir)
        pending = Path(tempfile.mkdtemp(prefix=".build_pending_", dir=system.dir))
        try:
            self.experiment.log.record(
                "build_started",
                f"{name}: building from {source.name}",
                system=name,
                phase="build",
                status="in-progress",
                source=source,config=vars(config),libraries=list(library),
            )
            prepared = pending / _prepared_name(source)
            shutil.copy2(source, prepared)
            files = build_system(
                prepared,
                pending,
                out_prefix="system",
                library=library,
                experiment_dir=self.experiment.layout.root,
                executor=self.experiment.executor,
                _config=config,
            )
            _restore_build_numbering(
                files.topology,
                files.pdb,
                prepared,
                executor=self.experiment.executor,
            )
            self._validate_pending(pending, prepared)
            _rebase_retained_paths(pending, pending, system.build_dir)
            previous=self._promote(pending, system.build_dir)
        except Exception as error:
            quarantine = _quarantine_path(system.dir)
            if pending.exists():
                try:
                    _rebase_retained_paths(pending, pending, quarantine)
                except Exception as rebase_error:
                    error = LayoutError(
                        f"{error}; failed to make quarantined path records durable: "
                        f"{rebase_error}"
                    )
                pending.replace(quarantine)
            raise _BuildAttemptFailed(quarantine, error) from error

        self.experiment.log.record(
            "build_completed",
            f"{name}: promoted validated Build from {source.name}",
            system=name,
            phase="build",
            status="completed",
            source=source,
            topology=system.topology,
            previous=previous.name if previous else None,
            coordinates=system.coordinates,
            solvated_pdb=system.solvated_pdb,
            numbering_restored=True,
        )
        return system

    @staticmethod
    def _validate_embedded_numbering(topology: Path) -> None:
        labels = read_prmtop_flag(topology, "RESIDUE_LABEL")
        numbers = read_prmtop_flag(topology, "RESIDUE_NUMBER")
        if not labels or len(numbers) != len(labels):
            raise LayoutError(
                f"renumbered topology {topology} has invalid embedded RESIDUE_NUMBER data"
            )
        try:
            chains = read_prmtop_flag(
                topology,
                "RESIDUE_CHAINID",
                preserve_empty=True,
            )
        except KeyError:
            return
        if len(chains) < len(labels):
            raise LayoutError(
                f"renumbered topology {topology} has invalid embedded RESIDUE_CHAINID data"
            )

    @staticmethod
    def _validate_pending(pending: Path, prepared: Path) -> None:
        required = (
            prepared,
            pending / "system.prmtop",
            pending / "system.inpcrd",
            pending / "system.pdb",
            pending / "system.tleap.in",
            pending / "system.leap.log",
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise LayoutError(f"Build validation failed; missing artifacts: {missing}")
        ExperimentBuild._validate_embedded_numbering(pending / "system.prmtop")

    @staticmethod
    def _promote(pending: Path, destination: Path) -> Path | None:
        previous: Path | None = None
        if destination.exists():
            previous = destination.with_name(f".build_previous_{uuid.uuid4().hex}")
            destination.replace(previous)
        try:
            pending.replace(destination)
        except BaseException:
            if previous is not None and previous.exists() and not destination.exists():
                previous.replace(destination)
            raise
        return previous


__all__ = ["BuildAggregateError", "BuildFailure", "ExperimentBuild"]
