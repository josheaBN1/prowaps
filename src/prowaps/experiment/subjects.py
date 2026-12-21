"""Canonical Subject validation and selector-driven result shaping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, TypeAlias, TypeVar

from ..core import LayoutError
from .layout import ExperimentLayout, Sim, SystemLayout

Subjects: TypeAlias = str | list[str] | dict[str, list[int]] | None
SystemSubjects: TypeAlias = str | list[str] | None
CreatedSubjects: TypeAlias = dict[str, list[int]]

T = TypeVar("T")
AnalysisResults: TypeAlias = T | dict[str, T] | dict[str, dict[str, T]]


def _system_name(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("System names must be non-empty strings")
    return value


def _system_names(values: list[str], *, field: str = "subjects") -> list[str]:
    if not values:
        raise ValueError(f"{field} list must contain at least one System name")
    names = [_system_name(value) for value in values]
    if len(names) != len(set(names)):
        raise ValueError(f"{field} contains duplicate System names")
    return names


def normalize_system_subjects(
    subjects: SystemSubjects,
    *,
    field: str = "subjects",
) -> list[str] | None:
    """Validate and normalize an optional ordered System selection."""
    if subjects is None:
        return None
    if isinstance(subjects, str):
        names = [_system_name(subjects)]
    elif isinstance(subjects, list):
        names = _system_names(subjects, field=field)
    else:
        raise TypeError(f"{field} must be None, a System name, or a list of names")
    return names


@dataclass(frozen=True)
class SubjectResolver:
    """Resolve every public Subject form through one validation path."""

    layout: ExperimentLayout

    def systems(self, subjects: SystemSubjects = None) -> list[SystemLayout]:
        available = {system.name: system for system in self.layout.require_systems()}
        names = normalize_system_subjects(subjects) or list(available)
        unknown = [name for name in names if name not in available]
        if unknown:
            raise LayoutError(f"unknown Systems in Experiment: {unknown}")
        return [available[name] for name in names]

    def simulations(
        self,
        subjects: Subjects = None,
        *,
        require_trajectories: bool,
    ) -> list[Sim]:
        systems = {system.name: system for system in self.layout.require_systems()}
        by_system = {name: system.sims() for name, system in systems.items()}
        explicit_simulations = isinstance(subjects, dict)

        if subjects is None:
            selected = [sim for sims in by_system.values() for sim in sims]
        elif isinstance(subjects, str):
            name = _system_name(subjects)
            self._require_known(name, systems)
            selected = list(by_system[name])
        elif isinstance(subjects, list):
            names = _system_names(subjects)
            for name in names:
                self._require_known(name, systems)
            selected = [sim for name in names for sim in by_system[name]]
        elif isinstance(subjects, dict):
            selected = self._exact_simulations(subjects, systems, by_system)
        else:
            raise TypeError(
                "subjects must be None, a System name, a list of System names, "
                "or a mapping of System names to Simulation indices"
            )

        if not require_trajectories:
            return selected
        if explicit_simulations:
            missing = [sim.key for sim in selected if not sim.has_production]
            if missing:
                raise LayoutError(f"requested Simulations have no completed production: {missing}")
            return selected
        completed = [sim for sim in selected if sim.has_production]
        if subjects is not None and not completed:
            raise LayoutError("the requested Systems have no completed Simulations")
        return completed

    @staticmethod
    def shape_results(
        subjects: Subjects,
        items: Iterable[tuple[Sim, T]],
    ) -> AnalysisResults[T]:
        """Shape result leaves according to the public selector contract."""
        materialized = list(items)
        tree: dict[str, dict[str, T]] = {}
        for sim, value in materialized:
            tree.setdefault(sim.system, {})[sim.name] = value

        if isinstance(subjects, str):
            return tree.get(subjects, {})
        if isinstance(subjects, dict) and len(subjects) == 1:
            simulations = next(iter(tree.values()), {})
            if sum(len(indices) for indices in subjects.values()) == 1:
                if len(materialized) != 1:
                    raise LayoutError("single-Simulation selector did not resolve one result")
                return materialized[0][1]
            return simulations
        return tree

    @staticmethod
    def _require_known(name: str, systems: dict[str, SystemLayout]) -> None:
        if name not in systems:
            raise LayoutError(f"unknown System {name!r} in Experiment")

    def _exact_simulations(
        self,
        subjects: dict[str, list[int]],
        systems: dict[str, SystemLayout],
        by_system: dict[str, list[Sim]],
    ) -> list[Sim]:
        if not subjects:
            raise ValueError("subjects mapping must not be empty")
        selected: list[Sim] = []
        for raw_name, indices in subjects.items():
            name = _system_name(raw_name)
            self._require_known(name, systems)
            if not isinstance(indices, list) or not indices:
                raise ValueError(f"subjects[{name!r}] must be a non-empty list of indices")
            if len(indices) != len(set(indices)):
                raise ValueError(f"subjects[{name!r}] contains duplicate indices")
            available = {sim.name: sim for sim in by_system[name]}
            for index in indices:
                sim_name = systems[name].sim_name(index)
                if sim_name not in available:
                    raise LayoutError(f"requested Simulation {name}/{sim_name} does not exist")
                selected.append(available[sim_name])
        return selected


__all__ = [
    "AnalysisResults",
    "CreatedSubjects",
    "normalize_system_subjects",
    "SubjectResolver",
    "Subjects",
    "SystemSubjects",
]
