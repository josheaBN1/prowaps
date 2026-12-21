"""Typed views replayed from the Experiment lifecycle record."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

from ..core import LayoutError
from .layout import Sim, SystemLayout
from .subjects import AnalysisResults, Subjects
from ..MD._numbering import _plan

if TYPE_CHECKING:
    from .experiment import Experiment

SimulationStatus: TypeAlias = Literal[
    "completed",
    "in-progress",
    "failed_preprod",
    "failed_prod",
]
_STATUSES = frozenset({"completed", "in-progress", "failed_preprod", "failed_prod"})


def _simulation_status(value: object) -> SimulationStatus:
    if value == "completed":
        return "completed"
    if value == "in-progress":
        return "in-progress"
    if value == "failed_preprod":
        return "failed_preprod"
    if value == "failed_prod":
        return "failed_prod"
    raise LayoutError(f"invalid lifecycle status {value!r}")


@dataclass(frozen=True)
class SimulationRecord:
    preprod: str
    prod: str
    status: SimulationStatus
    duration_ns: float


@dataclass(frozen=True)
class SystemInfo:
    """The original-PDB to topology residue mapping for one built System."""

    name: str
    opdb_reslist: list[str]
    ind1_reslist: list[int]


@dataclass(frozen=True)
class ExperimentInfo:
    """Immutable snapshot of selected System and Simulation state."""

    systems: list[str]
    system: SystemInfo | dict[str, SystemInfo]
    simulations: AnalysisResults[SimulationRecord]

    @classmethod
    def read(cls, experiment: "Experiment", subjects: Subjects = None) -> "ExperimentInfo":
        selected_systems = _selected_systems(experiment, subjects)
        selected = experiment.subjects.simulations(subjects, require_trajectories=False)
        wanted = {(sim.system, sim.name) for sim in selected}
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for event in experiment.log.records():
            key = (event.get("system"), event.get("simulation"))
            if key in wanted and event.get("status") in _STATUSES:
                latest[(str(key[0]), str(key[1]))] = event

        records: list[tuple[Sim, SimulationRecord]] = []
        for sim in selected:
            latest_event = latest.get((sim.system, sim.name))
            if latest_event is None:
                raise LayoutError(f"{sim.key}: no lifecycle status in experiment.log")
            presets = latest_event.get("presets")
            if not isinstance(presets, dict):
                raise LayoutError(f"{sim.key}: lifecycle record has no protocol presets")
            preprod = presets.get("preprod")
            production = presets.get("production")
            if not isinstance(preprod, str) or not preprod:
                raise LayoutError(f"{sim.key}: lifecycle record has no preprod preset")
            if not isinstance(production, str) or not production:
                raise LayoutError(f"{sim.key}: lifecycle record has no production preset")
            status = _simulation_status(latest_event.get("status"))
            record = SimulationRecord(
                preprod=preprod,
                prod=production,
                status=status,
                duration_ns=float(latest_event.get("duration_ns") or 0.0),
            )
            records.append((sim, record))

        systems = [selected.name for selected in selected_systems]
        system_info = {selected.name: _system_info(selected) for selected in selected_systems}
        return cls(
            systems=systems,
            system=next(iter(system_info.values())) if len(system_info) == 1 else system_info,
            simulations=experiment.subjects.shape_results(subjects, records),
        )

    def _single(self) -> SimulationRecord:
        if isinstance(self.simulations, SimulationRecord):
            return self.simulations
        records: list[SimulationRecord] = []
        for value in self.simulations.values():
            if isinstance(value, SimulationRecord):
                records.append(value)
            else:
                records.extend(value.values())
        if len(records) != 1:
            raise ValueError("scalar information requires exactly one selected Simulation")
        return records[0]

    @property
    def duration_ns(self) -> float:
        return self._single().duration_ns

    @property
    def status(self) -> SimulationStatus:
        return self._single().status

    @property
    def preprod(self) -> str:
        return self._single().preprod

    @property
    def prod(self) -> str:
        return self._single().prod

    def as_dict(self) -> dict[str, Any]:
        def serialize(value: AnalysisResults[SimulationRecord]) -> Any:
            if isinstance(value, SimulationRecord):
                return asdict(value)
            return {name: serialize(item) for name, item in value.items()}

        return {
            "systems": list(self.systems),
            "system": _serialize_system(self.system),
            "simulations": serialize(self.simulations),
        }


def _selected_systems(experiment: "Experiment", subjects: Subjects):
    if isinstance(subjects, dict):
        return experiment.subjects.systems(list(subjects))
    return experiment.subjects.systems(subjects)


def _system_info(system: "SystemLayout") -> SystemInfo:
    plan = _plan(system.topology, system.prepared_source)
    mappings = plan.mappings
    return SystemInfo(
        name=system.name,
        opdb_reslist=[mapping.opdb_selector for mapping in mappings if mapping.origin == "input"],
        ind1_reslist=[mapping.topology_index for mapping in mappings],
    )


def _serialize_system(value: SystemInfo | dict[str, SystemInfo]) -> Any:
    if isinstance(value, SystemInfo):
        return asdict(value)
    return {name: asdict(item) for name, item in value.items()}


__all__ = ["ExperimentInfo", "SimulationRecord", "SimulationStatus", "SystemInfo"]
