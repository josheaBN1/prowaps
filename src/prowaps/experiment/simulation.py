"""Synchronous Simulation lifecycle orchestration."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from ..core import LayoutError, compute_ns_per_frame
from ..MD import (
    MDStage,
    preprod_mask_fields,
    render_production,
    run_md,
    run_preprod,
)
from ..MD.conditions import _production_configuration
from ..MD.protocols import preproduction_stages
from .layout import Sim, SystemLayout
from .subjects import CreatedSubjects, Subjects, SystemSubjects

if TYPE_CHECKING:
    from .experiment import Experiment

log = logging.getLogger(__name__)

DEFAULT_ENGINE = "pmemd.cuda"
PRODUCTION_NAME = "prod"
_MDIN_VALUE = re.compile(r"\b(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<value>[^,\n/]+)")


def _mdin_value(text: str, key: str, *, integer: bool = False) -> int | float | None:
    values = {match.group("key"): match.group("value").strip() for match in _MDIN_VALUE.finditer(text)}
    if key not in values:
        return None
    return int(float(values[key])) if integer else float(values[key])


def _mdin_facts(mdin: Path) -> dict[str, Any]:
    if not mdin.exists():
        return {}
    text = mdin.read_text(encoding="utf-8")
    nstlim = _mdin_value(text, "nstlim", integer=True)
    ntwx = _mdin_value(text, "ntwx", integer=True)
    timestep = _mdin_value(text, "dt")
    duration = None
    sampling = None
    if nstlim is not None and timestep is not None:
        duration = float(nstlim) * float(timestep) / 1000.0
    if ntwx is not None and timestep is not None and ntwx > 0:
        sampling = compute_ns_per_frame(float(timestep), int(ntwx))
    return {
        "duration_ns": duration,
        "nstlim": nstlim,
        "ntwx": ntwx,
        "timestep_ps": timestep,
        "ns_per_frame": sampling,
        "frames_expected": (
            max(int(nstlim) // int(ntwx), 1)
            if nstlim is not None and ntwx is not None and ntwx > 0
            else None
        ),
        "minimisation": bool(_mdin_value(text, "imin", integer=True) == 1),
    }


class ExperimentSimulation:
    """Own allocation, preproduction, production, extension, and lifecycle events."""

    def __init__(self, experiment: "Experiment") -> None:
        self.experiment = experiment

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
        amber_cntrl: Mapping[str, Any] | None = None,
    ) -> CreatedSubjects:
        if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
            raise ValueError("repeats must be a positive integer")
        if not math.isfinite(float(duration_ns)) or duration_ns <= 0:
            raise ValueError("duration_ns must be a positive finite number")
        stages = preproduction_stages(preprod)
        conditions, description = _production_configuration(
            production,
            temp=temp,
            timestep_ps=timestep_ps,
            **dict(amber_cntrl or {}),
        )
        render_production(float(duration_ns), conditions, restart=False, description=description)
        systems = self.experiment.subjects.systems(subjects)
        created: CreatedSubjects = {system.name: [] for system in systems}
        for system in systems:
            next_index = max((sim.index for sim in system.sims()), default=0) + 1
            for offset in range(repeats):
                sim = system.make_sim(next_index + offset)
                created[system.name].append(sim.index)
                self._run_new_simulation(
                    system,
                    sim,
                    preprod=preprod,
                    production=production,
                    duration_ns=float(duration_ns),
                    engine=engine,
                    conditions=conditions,
                    stages=stages,
                    description=description,
                )
        return created

    def extend(
        self,
        *,
        subjects: Subjects,
        ns: float,
        engine: str | None = None,
    ) -> CreatedSubjects:
        if not math.isfinite(float(ns)) or ns <= 0:
            raise ValueError("ns must be a positive finite number")
        sims = self.experiment.subjects.simulations(subjects, require_trajectories=True)
        created: CreatedSubjects = {}
        for sim in sims:
            state = self._latest_state(sim)
            conditions = state.get("resolved_conditions")
            if not isinstance(conditions, dict):
                raise LayoutError(f"{sim.key}: production conditions are absent from experiment.log")
            selected_engine = engine or str(state.get("engine") or DEFAULT_ENGINE)
            before = float(state.get("duration_ns") or 0.0)
            reference = state.get("production_reference")
            description = str(state.get("production_description") or "")
            if reference is not None and (not isinstance(reference, str) or Path(reference).name != reference):
                raise LayoutError(f"{sim.key}: invalid production reference in experiment.log")
            ref = sim.dir / reference if reference else None
            if int(conditions.get("ntr", 0)) == 1 and (ref is None or not ref.is_file()):
                raise LayoutError(f"{sim.key}: production reference is missing")
            name = sim.next_extension_name
            reference_fields = {"production_reference": reference, "production_description": description}
            presets = state.get("presets")
            self.experiment.log.record(
                "extension_started",
                f"{sim.key}: extending by {ns:g} ns",
                system=sim.system,
                simulation=sim.name,
                phase="extension",
                presets=presets,
                status="in-progress",
                duration_ns=before,
                engine=selected_engine,
                resolved_conditions=conditions,
                **reference_fields,
            )
            try:
                result = run_md(
                    name=name,
                    top=sim.topology,
                    coords=sim.latest_restart,
                    out_dir=sim.dir,
                    mdin_text=render_production(float(ns), conditions, restart=True, description=description),
                    ref=ref,
                    engine=selected_engine,
                    executor=self.experiment.executor,
                )
            except BaseException as error:
                self._record_failure(
                    sim,
                    phase="extension",
                    status="failed_prod",
                    error=error,
                    presets=presets,
                    duration_ns=before,
                    engine=selected_engine,
                    resolved_conditions=conditions,
                    **reference_fields,
                )
                raise
            duration = before + float(ns)
            self._record_stage(sim, name, "extension", result.mdin, result.trajectory, selected_engine)
            self.experiment.log.record(
                "extension_completed",
                f"{sim.key}: completed {name}; total {duration:g} ns",
                system=sim.system,
                simulation=sim.name,
                phase="extension",
                presets=presets,
                status="completed",
                duration_ns=duration,
                engine=selected_engine,
                resolved_conditions=conditions,
                **reference_fields,
            )
            created.setdefault(sim.system, []).append(sim.index)
        return created

    def _run_new_simulation(
        self,
        system: SystemLayout,
        sim: Sim,
        *,
        preprod: str,
        production: str,
        duration_ns: float,
        engine: str,
        conditions: dict[str, Any],
        stages: list[MDStage],
        description: str,
    ) -> None:
        presets = {"preprod": preprod, "production": production}
        self.experiment.log.record(
            "simulation_allocated",
            f"{sim.key}: allocated",
            system=sim.system,
            simulation=sim.name,
            phase="allocation",
            presets=presets,
            status="in-progress",
            duration_ns=0.0,
            engine=engine,
            resolved_conditions=conditions,
        )
        restart = self._run_preproduction(
            system,
            sim,
            preset=preprod,
            production=production,
            engine=engine,
            temp=float(conditions.get("temp0", 300.0)),
            stages=stages,
            resolved_conditions=conditions,
        )
        self._run_production(
            system,
            sim,
            restart=restart,
            preprod=preprod,
            production=production,
            duration_ns=duration_ns,
            engine=engine,
            conditions=conditions,
            description=description,
        )

    def _run_preproduction(
        self,
        system: SystemLayout,
        sim: Sim,
        *,
        preset: str,
        production: str,
        engine: str,
        temp: float,
        stages: list[MDStage],
        resolved_conditions: dict[str, Any],
    ) -> Path:
        presets = {"preprod": preset, "production": production}
        self.experiment.log.record(
            "preprod_started",
            f"{sim.key}: starting {preset}",
            system=sim.system,
            simulation=sim.name,
            phase="preprod",
            presets=presets,
            status="in-progress",
            duration_ns=0.0,
            engine=engine,
            resolved_conditions=resolved_conditions,
        )
        try:
            results = run_preprod(
                top=system.topology,
                coords=system.coordinates,
                out_dir=sim.dir,
                stages=stages,
                sequence=preset,
                engine=engine,
                executor=self.experiment.executor,
                common_fields={
                    **preprod_mask_fields(ion1=self.experiment.ion1, ion2=self.experiment.ion2),
                    "temp": temp,
                },
            )
        except BaseException as error:
            self._record_failure(
                sim,
                phase="preprod",
                status="failed_preprod",
                error=error,
                presets=presets,
                duration_ns=0.0,
                engine=engine,
                resolved_conditions=resolved_conditions,
            )
            raise
        for index, stage in enumerate(stages, start=1):
            name = f"preprod_{preset}_{index:02d}_{stage.stage_type}"
            result = results[stage.name]
            self._record_stage(sim, name, "preprod", result.mdin, result.trajectory, engine)
        self.experiment.log.record(
            "preprod_completed",
            f"{sim.key}: completed {preset}",
            system=sim.system,
            simulation=sim.name,
            phase="preprod",
            presets=presets,
            status="in-progress",
            duration_ns=0.0,
            engine=engine,
            resolved_conditions=resolved_conditions,
        )
        return results[stages[-1].name].restart

    def _run_production(
        self,
        system: SystemLayout,
        sim: Sim,
        *,
        restart: Path,
        preprod: str,
        production: str,
        duration_ns: float,
        engine: str,
        conditions: dict[str, Any],
        description: str,
    ) -> None:
        ref = restart if int(conditions.get("ntr", 0)) == 1 else None
        context = {
            "production_reference": ref.name if ref is not None else None,
            "production_description": description,
        }
        presets = {"preprod": preprod, "production": production}
        self.experiment.log.record(
            "production_started",
            f"{sim.key}: starting {duration_ns:g} ns production",
            system=sim.system,
            simulation=sim.name,
            phase="prod",
            presets=presets,
            status="in-progress",
            duration_ns=0.0,
            engine=engine,
            resolved_conditions=conditions,
            **context,
        )
        try:
            result = run_md(
                name=PRODUCTION_NAME,
                top=system.topology,
                coords=restart,
                out_dir=sim.dir,
                mdin_text=render_production(duration_ns, conditions, restart=False, description=description),
                ref=ref,
                engine=engine,
                executor=self.experiment.executor,
            )
        except BaseException as error:
            self._record_failure(
                sim,
                phase="prod",
                status="failed_prod",
                error=error,
                presets=presets,
                duration_ns=0.0,
                engine=engine,
                resolved_conditions=conditions,
                **context,
            )
            raise
        self._record_stage(sim, PRODUCTION_NAME, "prod", result.mdin, result.trajectory, engine)
        self.experiment.log.record(
            "production_completed",
            f"{sim.key}: completed {duration_ns:g} ns production",
            system=sim.system,
            simulation=sim.name,
            phase="prod",
            presets=presets,
            status="completed",
            duration_ns=duration_ns,
            engine=engine,
            resolved_conditions=conditions,
            **context,
        )

    def _latest_state(self, sim: Sim) -> dict[str, Any]:
        latest: dict[str, Any] | None = None
        for record in self.experiment.log.records():
            if record.get("system") == sim.system and record.get("simulation") == sim.name:
                if record.get("status") in {
                    "completed",
                    "in-progress",
                    "failed_preprod",
                    "failed_prod",
                }:
                    latest = record
        if latest is None:
            raise LayoutError(f"{sim.key}: no Simulation lifecycle record in experiment.log")
        return latest

    def _record_stage(
        self,
        sim: Sim,
        stage: str,
        phase: str,
        mdin: Path,
        trajectory: Path | None,
        engine: str,
    ) -> None:
        facts = _mdin_facts(mdin)
        self.experiment.log.record(
            "md_stage_completed",
            f"{sim.key}: completed {stage}",
            system=sim.system,
            simulation=sim.name,
            phase=phase,
            status=None,
            stage=stage,
            engine=engine,
            trajectory=trajectory,
            mdin=mdin,
            **facts,
        )

    def _record_failure(
        self,
        sim: Sim,
        *,
        phase: str,
        status: str,
        error: BaseException,
        presets: Any,
        duration_ns: float,
        engine: str,
        resolved_conditions: dict[str, Any],
        **context: Any,
    ) -> None:
        self.experiment.log.record(
            "simulation_failed",
            f"{sim.key}: {phase} failed: {type(error).__name__}: {error}",
            system=sim.system,
            simulation=sim.name,
            phase=phase,
            presets=presets,
            status=status,
            duration_ns=duration_ns,
            engine=engine,
            resolved_conditions=resolved_conditions,
            error_type=type(error).__name__,
            **context,
        )


__all__ = ["DEFAULT_ENGINE", "ExperimentSimulation", "_mdin_facts"]
