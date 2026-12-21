"""The flat, opinionated Experiment interface."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import pandas as pd

from ..cpptraj import (
    alpha,
    beta,
    c2p,
    chi,
    delta,
    epsilon,
    gamma,
    h1p,
    nucleic_chi,
    omega,
    pchi,
    phi,
    psi,
    zeta,
)
from ..core import (
    DEFAULT_NTWX,
    DEFAULT_TIMESTEP_PS,
    Executor,
    LayoutError,
    LocalExecutor,
    PathLike,
    compute_ns_per_frame,
    ensure_dir,
)
from ..pdbtools import (
    PreparationPlan,
    ResidueLibrary,
    load_libraries,
    pdb_check as check_pdb,
    prep_pdb4tleap as prepare_pdbs,
)
from .analysis import ExperimentAnalysis
from .build import ExperimentBuild, BuildAggregateError
from .sources import analysis_command
from .info import ExperimentInfo as LegacyInfo
from .index import ExperimentInfo
from .layout import ExperimentLayout, Sim, SystemLayout
from .log import ExperimentLog, tracked,current
from .simulation import DEFAULT_ENGINE, ExperimentSimulation
from .subjects import (
    AnalysisResults,
    CreatedSubjects,
    SubjectResolver,
    Subjects,
    SystemSubjects,
)

LAYOUT_VERSION = 5
DEFAULT_LOG_FORMAT = "%(asctime)s  %(message)s"
DEFAULT_LOG_DATEFMT = "%H:%M:%S"


def _ensure_default_logging(level: int) -> None:
    prowaps_log = logging.getLogger("prowaps")
    if prowaps_log.handlers or logging.root.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(DEFAULT_LOG_FORMAT, datefmt=DEFAULT_LOG_DATEFMT))
    prowaps_log.addHandler(handler)
    prowaps_log.setLevel(level)
    prowaps_log.propagate = False


def _read_settings(layout: ExperimentLayout) -> dict[str, Any]:
    if not layout.settings_path.exists():
        return {}
    try:
        value = json.loads(layout.settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LayoutError(f"cannot read Experiment settings {layout.settings_path}") from error
    if not isinstance(value, dict):
        raise LayoutError(f"Experiment settings {layout.settings_path} must be an object")
    return value


def _write_settings(layout: ExperimentLayout, settings: Mapping[str, Any]) -> None:
    ensure_dir(layout.root)
    pending = layout.settings_path.with_name(".experiment.json.pending")
    pending.write_text(json.dumps(dict(settings), indent=2) + "\n", encoding="utf-8")
    pending.replace(layout.settings_path)


def _reject_legacy_layout(layout: ExperimentLayout) -> None:
    old_markers = (
        layout.root / "project.log",
        layout.root / "project.index.jsonl",
        layout.root / "project.json",
        layout.root / "experiment.index.jsonl",
    )
    if any(path.exists() for path in old_markers):
        raise LayoutError("pre-v5 Experiment roots are not migrated; use a new directory")
    if layout.settings_path.exists():
        version = _read_settings(layout).get("layout_version")
        if version != LAYOUT_VERSION:
            raise LayoutError(
                f"Experiment layout version {version!r} is incompatible; version 5 is required"
            )
    elif layout.root.exists():
        legacy_sources = list(layout.root.glob("*/system.pdb"))
        if (layout.root / "build").is_dir() or legacy_sources:
            raise LayoutError("pre-v5 Build artifacts are not migrated; use a new directory")
    legacy_sims = list(layout.root.glob("**/sim_*")) if layout.root.exists() else []
    if any(path.is_dir() for path in legacy_sims):
        raise LayoutError("legacy Simulation names are not accepted; version 5 uses sim01")


class Experiment:
    """A synchronous molecular experiment rooted at one directory."""

    def __init__(
        self,
        root: PathLike,
        *,
        executor: Executor | None = None,
        ion1: str | None = None,
        ion2: str | None = None,
        log_level: int = logging.INFO,
    ) -> None:
        self.layout = ExperimentLayout(root)
        _reject_legacy_layout(self.layout)
        _ensure_default_logging(log_level)
        recorded = _read_settings(self.layout)

        self.executor = executor or LocalExecutor()
        self.experiment_name = self.layout.root.name
        self.ion1 = ion1 if ion1 is not None else str(recorded.get("ion1", "Na+"))
        self.ion2 = ion2 if ion2 is not None else str(recorded.get("ion2", "Cl-"))
        self.temp = float(recorded.get("temp", 300.0))
        self.ntwx = int(recorded.get("ntwx", DEFAULT_NTWX))
        self.timestep_ps = float(recorded.get("timestep_ps", DEFAULT_TIMESTEP_PS))
        self.ns_per_frame = compute_ns_per_frame(self.timestep_ps, self.ntwx)

        self.log = ExperimentLog(self.layout)
        self.subjects = SubjectResolver(self.layout)
        self._build = ExperimentBuild(self)
        self._simulation = ExperimentSimulation(self)
        self._analysis = ExperimentAnalysis(self)
        self.log.record(
            "experiment_opened",
            f"opened Experiment {self.experiment_name!r}",
            phase="experiment",
            root=self.layout.root,
            layout_version=LAYOUT_VERSION,
        )

    @property
    def systems(self) -> list[str]:
        return [system.name for system in self.layout.systems()]

    def _system_of(self, sim: Sim) -> SystemLayout:
        return self.layout.system(sim.system)

    def _persist_settings(self) -> None:
        _write_settings(
            self.layout,
            {
                "layout_version": LAYOUT_VERSION,
                "experiment_name": self.experiment_name,
                "ion1": self.ion1,
                "ion2": self.ion2,
                "temp": self.temp,
                "ntwx": self.ntwx,
                "timestep_ps": self.timestep_ps,
            },
        )

    @tracked
    def pdb_check(
        self,
        pdb_source: PathLike,
        *,
        remove_atoms: Iterable[str] | None = None,
        remove_records: Iterable[str] | None = None,
        keep_model: int = 1,
        convert_res: Mapping[str, str] | None = None,
        resolve_nonunique_resids: Literal["auto", "chain", "resnum"] = "auto",
        keep_altloc: str = "A",
        report: bool = True,
        library: ResidueLibrary | None = None,
        extra_lib_dirs: Iterable[PathLike] = (),
    ) -> PreparationPlan:
        instructions = check_pdb(
            pdb_source,
            remove_atoms=remove_atoms,
            remove_records=remove_records,
            keep_model=keep_model,
            convert_res=convert_res,
            resolve_nonunique_resids=resolve_nonunique_resids,
            keep_altloc=keep_altloc,
            report=report,
            library=library,
            experiment_dir=self.layout.root,
            extra_lib_dirs=extra_lib_dirs,
        )
        self.log.record(
            "pdb_checked",
            f"checked {pdb_source}",
            phase="preparation",
            source=Path(pdb_source),
        )
        return instructions

    @tracked
    def prep_pdb4tleap(
        self,
        pdb_source: PathLike,
        instructions: PreparationPlan,
        *,
        out_dir: PathLike | None = None,
    ) -> Path | dict[str, Path]:
        prepared = prepare_pdbs(pdb_source, instructions, out_dir=out_dir)
        self.log.record(
            "pdb_prepared",
            f"prepared {pdb_source}",
            phase="preparation",
            source=Path(pdb_source),
            outputs=prepared,
            instructions=instructions,
        )
        return prepared

    @tracked
    def pdb2prmtop(
        self,
        pdb_source: PathLike,
        *,
        force: bool = False,
        overwrite: bool = False,
        subjects: SystemSubjects = None,
        remove_atoms: Iterable[str] | None = None,
        remove_records: Iterable[str] | None = None,
        keep_model: int = 1,
        convert_res: Mapping[str, str] | None = None,
        resolve_nonunique_resids: Literal["auto", "chain", "resnum"] = "auto",
        keep_altloc: str = "A",
        report: bool = True,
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
        """Try the supplied PDB first. Authorise preparation on failure with overwrite=True."""
        if type(overwrite) is not bool:
            raise TypeError("overwrite must be a bool")
        extra_lib_dirs = tuple(extra_lib_dirs)
        source = Path(pdb_source).expanduser()
        resolved_library = library or load_libraries(
            extra_lib_dirs, experiment_dir=self.layout.root
        )
        options = dict(
            force=force,
            ff=ff,
            solvent_ff=solvent_ff,
            solvent_coords=solvent_coords,
            solvent_geometry=solvent_geometry,
            ion_frcmod=ion_frcmod,
            ion1=ion1,
            ion2=ion2,
            library=resolved_library,
            extra_lib_dirs=extra_lib_dirs,
        )
        explicit = any(
            (
                remove_atoms is not None,
                remove_records is not None,
                convert_res is not None,
                keep_model != 1,
                keep_altloc != "A",
                resolve_nonunique_resids != "auto",
            )
        )
        successes = {}
        failures = []
        for name, pdb in self._build._candidates(source, subjects):
            if not explicit:
                try:
                    successes.update(self.tleap(pdb, **options))
                    continue
                except BuildAggregateError as exc:
                    if not overwrite or pdb.stem.endswith("_trdy"):
                        failures.extend(exc.failures)
                        continue
                    original_errors = exc.failures
            instructions = self.pdb_check(
                pdb,
                remove_atoms=remove_atoms,
                remove_records=remove_records,
                keep_model=keep_model,
                convert_res=convert_res if explicit else {},
                resolve_nonunique_resids=resolve_nonunique_resids,
                keep_altloc=keep_altloc,
                report=report,
                library=resolved_library,
                extra_lib_dirs=extra_lib_dirs,
            )
            if not explicit and not any(instructions.values()):
                failures.extend(original_errors)
                continue
            prepared = self.prep_pdb4tleap(
                pdb,
                instructions,
                out_dir=self.layout.root / name / "preparation" / current.get().id,
            )
            if not explicit and prepared.read_text() == pdb.read_text():
                failures.extend(original_errors)
                continue
            try:
                successes.update(self.tleap(prepared, **options))
            except BuildAggregateError as exc:
                failures.extend(exc.failures)
        if failures:
            raise BuildAggregateError(tuple(successes), failures)
        return successes

    @tracked
    def tleap(
        self,
        pdb_source: PathLike | None = None,
        *,
        overwrite: bool = False,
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
        if overwrite:
            if pdb_source is None or type(overwrite) is not bool:
                raise ValueError(
                    "overwrite=True for a prepared retry requires a PDB source"
                )
            return self.pdb2prmtop(
                pdb_source,
                overwrite=True,
                force=force,
                subjects=subjects,
                ff=ff,
                solvent_ff=solvent_ff,
                solvent_coords=solvent_coords,
                solvent_geometry=solvent_geometry,
                ion_frcmod=ion_frcmod,
                ion1=ion1,
                ion2=ion2,
                library=library,
                extra_lib_dirs=extra_lib_dirs,
            )
        return self._build.build(
            pdb_source,
            force=force,
            subjects=subjects,
            ff=ff,
            solvent_ff=solvent_ff,
            solvent_coords=solvent_coords,
            solvent_geometry=solvent_geometry,
            ion_frcmod=ion_frcmod,
            ion1=ion1,
            ion2=ion2,
            library=library,
            extra_lib_dirs=extra_lib_dirs,
        )

    @tracked
    def runMD(
        self,
        *,
        preprod: str = "RBsimple",
        production: str = "default",
        repeats: int = 1,
        duration_ns: float = 10.0,
        engine: str = DEFAULT_ENGINE,
        subjects: SystemSubjects = None,
        temp: float | None = None,
        timestep_ps: float | None = None,
        **amber_cntrl: Any,
    ) -> CreatedSubjects:
        return self._simulation.runMD(
            preprod=preprod,
            production=production,
            repeats=repeats,
            duration_ns=duration_ns,
            engine=engine,
            subjects=subjects,
            temp=temp,
            timestep_ps=timestep_ps,
            amber_cntrl=amber_cntrl,
        )

    @tracked
    def extend(
        self,
        *,
        subjects: Subjects,
        ns: float,
        engine: str | None = None,
    ) -> CreatedSubjects:
        return self._simulation.extend(subjects=subjects, ns=ns, engine=engine)

    def strip(self, *, sele=":WAT,Na+,Cl-", subjects=None):
        """Remove selected atoms, retaining one output and topology per simulation."""
        from .trajectory import strip

        return strip(self, sele, subjects)

    def concatenate(
        self,
        *,
        subjects=None,
        frames=None,
        concatenations=None,
        bools=None,
        value=True,
        combine="and",
        source="auto",
        ns_window=None,
        stride=1,
        name=None,
        dry_run=False,
    ):
        """Extract ordered one-based frames with their original simulation coordinates."""
        from .trajectory import concatenate

        return concatenate(
            self,
            subjects,
            frames,
            concatenations,
            bools,
            value,
            combine,
            source,
            ns_window,
            stride,
            name,
            dry_run,
        )

    def info(self, subjects: Subjects = None) -> ExperimentInfo:
        """Read linked history. Filtering keeps stable, fully qualified simulation IDs."""
        from .index import snapshot

        return snapshot(self, subjects)

    @property
    def analyses(self):
        return self.info().analyses

    @property
    def bools(self):
        return self.info().bools

    @property
    def concatenations(self):
        return self.info().concatenations

    @property
    def strippings(self):
        return self.info().strippings

    def info_legacy(self, subjects: Subjects = None) -> LegacyInfo:
        """Read the selector-shaped pre-index view."""
        return LegacyInfo.read(self, subjects)

    @analysis_command
    def rmsd(
        self,
        *,
        sele: str = "@CA",
        ref_structure: PathLike | Literal["self"] = "self",
        ref_frame: int = 1,
        name: str | None = None,
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._analysis.rmsd(
            sele=sele,
            ref_structure=ref_structure,
            ref_frame=ref_frame,
            name=name,
            subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def distance(
        self,
        *,
        sele_list: Sequence[str] | None = None,
        sele: str | None = None,
        point: Sequence[float] | None = None,
        references: Mapping[str, PathLike] | None = None,
        reference: bool = False,
        ref: str | Literal[False] = False,
        refindex: int | bool = False,
        name: str | None = None,
        geom: bool = True,
        noimage: bool = True,
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._analysis.distance(
            sele_list=sele_list,
            sele=sele,
            point=point,
            references=references,
            reference=reference,
            ref=ref,
            refindex=refindex,
            name=name,
            geom=geom,
            noimage=noimage,
            subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def dihedral(
        self,
        *,
        sele_list: Sequence[str],
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._analysis.dihedral(
            sele_list=sele_list,
            name=name,
            range360=range360,
            angle_type=angle_type,
            subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    def _daughter_dihedral(
        self,
        metric: Callable[..., pd.DataFrame],
        kind: str,
        sele: str,
        *,
        name: str | None,
        range360: bool,
        angle_type: Literal["degrees", "radians"],
        subjects: Subjects,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._analysis.daughter_dihedral(
            metric=metric,
            kind=kind,
            sele=sele,
            name=name,
            range360=range360,
            angle_type=angle_type,
            subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def alpha(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            alpha, "alpha", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def beta(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            beta, "beta", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def gamma(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            gamma, "gamma", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def delta(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            delta, "delta", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def epsilon(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            epsilon, "epsilon", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def zeta(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            zeta, "zeta", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def nucleic_chi(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            nucleic_chi, "nucleic_chi", sele, name=name,
            range360=range360, angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def c2p(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            c2p, "c2p", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def h1p(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            h1p, "h1p", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def phi(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            phi, "phi", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def psi(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            psi, "psi", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def omega(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            omega, "omega", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def chi(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            chi, "chi", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def pchi(
        self,
        sele: str,
        *,
        name: str | None = None,
        range360: bool = True,
        angle_type: Literal["degrees", "radians"] = "degrees",
        subjects: Subjects = None,
        source: str = "auto",
        concatenations=None,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._daughter_dihedral(
            pchi, "pchi", sele, name=name, range360=range360,
            angle_type=angle_type, subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )


__all__ = ["Experiment", "LAYOUT_VERSION"]
