"""Replay Experiment facts into linked, read-only information views."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from ..MD.prmtop import read_prmtop_flag
from .conditions import combine
from .info import _STATUSES, _system_info
from .sources import measurement, original


class Registry(dict):
    """Ordered lookup sealed when the snapshot is published."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("snapshot registry is read-only")

    __delitem__ = pop = popitem = clear = update = setdefault = __ior__ = _readonly

    def __setitem__(self, key, value):
        if getattr(self, "sealed", False):
            self._readonly()
        super().__setitem__(key, value)

    def latest(self, operation):
        for entry in reversed(self.values()):
            if entry.operation == operation:
                return entry
        raise KeyError(operation)


@dataclass(frozen=True, repr=False, eq=False)
class Node:
    id: str

    def __repr__(self):
        return f"{type(self).__name__}({self.id!r})"


@dataclass(frozen=True, repr=False, eq=False)
class TopologyInfo(Node):
    path: Path

    @property
    def residues(self):
        names = read_prmtop_flag(self.path, "RESIDUE_LABEL")
        data = pd.DataFrame({"index": range(1, len(names) + 1), "name": names})
        for key, flag in [
            ("chain", "RESIDUE_CHAINID"),
            ("number", "RESIDUE_NUMBER"),
            ("insertion", "RESIDUE_ICODE"),
        ]:
            try:
                values = read_prmtop_flag(self.path, flag, preserve_empty=True)
                if len(values) == len(names):
                    data[key] = values
            except (KeyError, ValueError):
                pass
        return data

    @property
    def atoms(self):
        names = read_prmtop_flag(self.path, "ATOM_NAME")
        indices = np.arange(1, len(names) + 1)
        return pd.DataFrame(
            {
                "index": indices,
                "name": names,
                "residue": np.searchsorted(
                    read_prmtop_flag(self.path, "RESIDUE_POINTER"),
                    indices,
                    side="right",
                ),
            }
        )

    @property
    def atom_count(self):
        return len(read_prmtop_flag(self.path, "ATOM_NAME"))


@dataclass(frozen=True, repr=False, eq=False)
class TrajectoryInfo(Node):
    topology: TopologyInfo
    segments: tuple
    kind: str
    sampling: float | None
    data: dict

    @property
    def frame_count(self):
        return self.data.get("frame_count")

    @property
    def time_basis(self):
        return "physical" if self.sampling else "frame"


@dataclass(frozen=True, repr=False, eq=False)
class BuildInfo(Node):
    system: str
    source: Path
    status: str
    config: dict
    topology: TopologyInfo | None
    quarantine: Path | None
    error: str | None
    preparation: tuple
    libraries: tuple

    @property
    def prepared_path(self):
        return self.source if self.source.stem.endswith("_trdy") else None

    @property
    def ff(self):
        return self.config.get("ff")

    @property
    def solvent_geometry(self):
        return self.config.get("solvent_geometry")


@dataclass(frozen=True, repr=False, eq=False)
class SystemInfo(Node):
    layout: Any
    builds: dict = field(default_factory=dict)
    simulations: dict = field(default_factory=dict)

    @property
    def name(self):
        return self.id

    @property
    def active_build(self):
        return next(
            (b for b in reversed(self.builds.values()) if b.status == "completed"), None
        )

    @property
    def original_pdb(self):
        for b in self.builds.values():
            if b.preparation:
                return Path(b.preparation[0]["source"])
            if not b.source.stem.endswith("_trdy"):
                return b.source
        return None

    @property
    def opdb_reslist(self):
        return _system_info(self.layout).opdb_reslist

    @property
    def ind1_reslist(self):
        return _system_info(self.layout).ind1_reslist

    @property
    def atoms(self):
        return self.active_build.topology.atoms

    @property
    def residues(self):
        return self.active_build.topology.residues


@dataclass(frozen=True, repr=False, eq=False)
class ExtensionInfo(Node):
    start_ns: float
    duration_ns: float
    path: Path
    restart_in: Path
    status: str
    frame_range: tuple | None


@dataclass(frozen=True, repr=False, eq=False)
class SimulationInfo(Node):
    system: str
    simnum: int
    build: BuildInfo | None
    status: str
    duration_ns: float
    preprod: str | None
    prod: str | None
    prod_path: Path
    stages: tuple
    original: TrajectoryInfo | None
    extensions: dict = field(default_factory=dict)
    strippings: dict = field(default_factory=dict)
    analyses: dict = field(default_factory=dict)
    bools: Registry = field(default_factory=Registry)
    concatenations: dict = field(default_factory=dict)

    @property
    def preprod_paths(self):
        return tuple(
            self.prod_path.parent / Path(x["mdin"]).name
            for x in self.stages
            if x.get("mdin") and x["phase"] == "preprod"
        )

    @property
    def source(self):
        for strip in reversed(self.strippings.values()):
            pair = strip.results[self.id]
            if self.original and pair.input.id == self.original.id:
                from .sources import verify

                try:
                    verify(self.prod_path.parents[2], pair.output.data)
                except ValueError:
                    continue
                return pair.output
        return self.original

    @property
    def derived_analyses(self):
        return {
            k: v for c in self.concatenations.values() for k, v in c.analyses.items()
        }

    @property
    def derived_bools(self):
        return {k: v for c in self.concatenations.values() for k, v in c.bools.items()}


@dataclass(frozen=True)
class StripResult:
    input: TrajectoryInfo
    output: TrajectoryInfo

    @property
    def removed_atoms(self):
        return json.loads(
            self.output.topology.path.with_name("removed.json").read_text()
        )

    @property
    def retained_atoms(self):
        removed = set(self.removed_atoms)
        return tuple(
            n for n in range(1, self.input.topology.atom_count + 1) if n not in removed
        )


@dataclass(frozen=True, repr=False, eq=False)
class StripInfo(Node):
    selection: str
    results: dict


@dataclass(frozen=True, repr=False, eq=False)
class ConcatenationInfo(Node):
    experiment: Any
    output: TrajectoryInfo
    parents: dict
    contributors: tuple
    name: str | None = None
    children: dict = field(default_factory=dict)
    analyses: dict = field(default_factory=dict)
    bools: Registry = field(default_factory=Registry)

    @property
    def simulations(self):
        return self._simulations

    _simulations: dict = field(default_factory=dict)

    @property
    def out_path(self):
        return self.output.segments[0]

    @property
    def in_path(self):
        return self.out_path.with_suffix(".in")

    @property
    def frames(self):
        from .trajectory import read_frames

        return read_frames(self.out_path.parent / "frames.json")

    @property
    def components(self):
        result = {}
        for row in self.frames:
            result.setdefault(row["simulation"], []).append(row["frame"])
        return result

    def frame(self, index):
        if index < 1:
            raise IndexError(index)
        return self.frames[index - 1]

    def rmsd(self, **kw):
        return self.experiment.rmsd(concatenations=[self.id], **kw)

    def distance(self, **kw):
        return self.experiment.distance(concatenations=[self.id], **kw)

    def dihedral(self, **kw):
        return self.experiment.dihedral(concatenations=[self.id], **kw)


@dataclass(frozen=True, repr=False, eq=False)
class AnalysisResultInfo(Node):
    analysis_id: str
    subject: str
    trajectory: TrajectoryInfo | None
    dat_path: Path
    columns: tuple
    rows: int | None
    selection: Any
    digest: str | None
    root: Path
    bools: Registry = field(default_factory=Registry)

    @property
    def script_path(self):
        return self.dat_path.with_suffix(".in")

    @property
    def frame_map(self):
        table = self.load()
        return table[[k for k in ("Frame", "Time (ns)") if k in table]]

    @property
    def availability(self):
        if not self.dat_path.is_file():
            return "missing"
        if not self.digest:
            return "unverified"
        return (
            "available"
            if measurement(pd.read_csv(self.dat_path, sep="\t")) == self.digest
            else "changed"
        )

    def load(self):
        table = pd.read_csv(self.dat_path, sep="\t")
        table.attrs.update(dat_path=self.dat_path, script_path=self.script_path)
        if self.digest:
            if measurement(table) != self.digest:
                raise ValueError(f"changed result {self.id}")
            table.attrs.update(
                analysis_id=self.analysis_id,
                subject=self.subject,
                experiment_root=self.root,
                measurement=self.digest,
                frame_only="Time (ns)" not in self.columns,
            )
        return table


@dataclass(frozen=True, repr=False, eq=False)
class AnalysisInfo(Node):
    kind: str
    command: dict
    results: dict = field(default_factory=dict)
    simulations: dict = field(default_factory=dict)
    bools: Registry = field(default_factory=Registry)

    @property
    def parameters(self):
        return self.command.get("arguments", {})

    def load(self):
        return {k: v.load() for k, v in self.results.items()}


@dataclass(frozen=True, repr=False, eq=False)
class BoolInfo(Node):
    experiment: Any
    operation: str
    parameters: dict
    analysis: AnalysisInfo | None
    operands: tuple
    path: Path
    subjects: tuple

    @property
    def domains(self):
        return json.loads(self.path.read_text(encoding="utf8"))

    @property
    def values(self):
        return {k: v["value"] for k, v in self.domains.items()}

    @property
    def simulations(self):
        if self.analysis:
            return {
                k: v for k, v in self.analysis.simulations.items() if k in self.subjects
            }
        return self.operands[0].simulations

    @property
    def ns_window(self):
        return self.parameters.get("ns_window")

    def __and__(self, b):
        return combine(self, "and", b)

    def __or__(self, b):
        return combine(self, "or", b)

    def __xor__(self, b):
        return combine(self, "xor", b)

    def __invert__(self):
        return combine(self, "not")

    def __bool__(self):
        values = list(self.values.values())
        if len(values) != 1 or type(values[0]) is not bool:
            raise ValueError("ambiguous boolean")
        return values[0]


@dataclass(frozen=True, repr=False, eq=False)
class PlotInfo(Node):
    results: dict
    configuration: dict
    outputs: tuple


@dataclass(frozen=True)
class ExperimentInfo:
    path: Path
    settings: dict
    log: tuple
    systems: dict
    simulations: dict
    builds: dict
    analyses: dict
    bools: Registry
    trajectories: dict
    strippings: dict
    concatenations: dict
    plots: dict

    @property
    def layout_version(self):
        return self.settings.get("layout_version")

    @property
    def name(self):
        return self.path.name

    @property
    def revision(self):
        return self.log[-1]["number"] if self.log else 0

    @property
    def system(self):
        return (
            next(iter(self.systems.values()))
            if len(self.systems) == 1
            else self.systems
        )

    def single(self):
        if len(self.simulations) != 1:
            raise ValueError("requires exactly one selected Simulation")
        return next(iter(self.simulations.values()))

    @property
    def duration_ns(self):
        return self.single().duration_ns

    @property
    def preprod(self):
        return self.single().preprod

    @property
    def prod(self):
        return self.single().prod

    @property
    def status(self):
        return self.single().status

    def as_dict(self):
        return {
            "name": self.name,
            "revision": self.revision,
            "systems": list(self.systems),
            "simulations": {
                k: dict(
                    status=v.status,
                    duration_ns=v.duration_ns,
                    analyses=list(v.analyses),
                    bools=list(v.bools),
                    concatenations=list(v.concatenations),
                )
                for k, v in self.simulations.items()
            },
            "analyses": {k: list(v.results) for k, v in self.analyses.items()},
            "bools": list(self.bools),
            "concatenations": list(self.concatenations),
            "strippings": list(self.strippings),
        }

    def __repr__(self):
        return f"{self.name}: {len(self.systems)} systems, {len(self.simulations)} simulations, {sum(s.duration_ns for s in self.simulations.values()):g} ns total production"

    def _repr_html_(self):
        return pd.DataFrame(
            [
                dict(
                    subject=s.id,
                    status=s.status,
                    duration_ns=s.duration_ns,
                    source=s.source.kind if s.source else None,
                    analyses=len(s.analyses),
                    bools=len(s.bools),
                    concats=len(s.concatenations),
                )
                for s in self.simulations.values()
            ]
        ).to_html(index=False)


def snapshot(e, subjects=None):
    root = e.layout.root
    events = tuple(e.log.records())
    systems = {s.name: SystemInfo(s.name, s) for s in e.layout.systems()}
    builds, trajectories, sims, analyses, conditions, strips, concats, plots = (
        {},
        {},
        {},
        {},
        Registry(),
        {},
        {},
        {},
    )
    commands = {x["command_id"]: x for x in events if x["event"] == "command_started"}

    def trajectory(d):
        if d["id"] not in trajectories:
            trajectories[d["id"]] = TrajectoryInfo(
                d["id"],
                TopologyInfo(d["top"], root / d["top"]),
                tuple(root / p for p in d["paths"]),
                d["kind"],
                d["dt"],
                d,
            )
        return trajectories[d["id"]]

    starts = {}
    histories = {}
    prep = []
    for x in events:
        system = x.get("system")
        event = x["event"]
        if event == "pdb_prepared":
            prep.append(x)
        if event == "build_started":
            starts[system] = x
        if event in ("build_completed", "build_failed"):
            start = starts.get(system, x)
            source = Path(start["source"])
            layout = e.layout.system(system)
            key = f"build{len(builds) + 1:02d}"
            top = (
                TopologyInfo(key, layout.topology)
                if event == "build_completed"
                else None
            )
            related = tuple(p for p in prep if source.name in str(p.get("outputs")))
            if x.get("previous") and system in systems:
                from dataclasses import replace

                old = systems[system].active_build
                if old:
                    archived = replace(
                        old,
                        topology=TopologyInfo(
                            old.id, layout.dir / x["previous"] / "system.prmtop"
                        ),
                    )
                    builds[old.id] = systems[system].builds[old.id] = archived
            builds[key] = b = BuildInfo(
                key,
                system,
                source,
                "completed" if top else "failed",
                start.get("config", {}),
                top,
                Path(x["quarantine"]) if x.get("quarantine") else None,
                None if top else x["message"],
                related,
                tuple(start.get("libraries", ())),
            )
            systems.setdefault(system, SystemInfo(system, layout)).builds[key] = b
        if x.get("simulation"):
            histories.setdefault(f"{system}/{x['simulation']}", []).append(x)

    for system in systems.values():
        if not system.layout.is_built:
            continue
        for sim in system.layout.sims():
            history = histories.get(sim.key, [])
            last = next(
                (x for x in reversed(history) if x.get("status") in _STATUSES), {}
            )
            presets = last.get("presets") or {}
            stages = tuple(x for x in history if x["event"] == "md_stage_completed")
            orig = trajectory(original(e, sim)) if sim.has_production else None
            sims[sim.key] = system.simulations[sim.name] = s = SimulationInfo(
                sim.key,
                sim.system,
                sim.index,
                system.active_build,
                last.get("status", "unknown"),
                last.get("duration_ns") or 0,
                presets.get("preprod"),
                presets.get("production"),
                sim.prod_traj,
                stages,
                orig,
            )
            before = 0
            for x in history:
                if x["event"] == "production_completed":
                    before = x["duration_ns"]
                if x["event"] != "extension_completed":
                    continue
                n = len(s.extensions) + 1
                key = f"{sim.key}/ext{n:02d}"
                end = x["duration_ns"]
                dt = orig.sampling if orig else None
                s.extensions[key] = ExtensionInfo(
                    key,
                    before,
                    end - before,
                    sim.dir / f"ext{n}.nc",
                    sim.prod_restart if n == 1 else sim.dir / f"ext{n - 1}.rst7",
                    "completed",
                    (round(before / dt) + 1, round(end / dt)) if dt else None,
                )
                before = end
    seen = set()

    def attach(aid, kind, sid, path, x):
        run = analyses.setdefault(aid, AnalysisInfo(aid, kind, commands.get(aid, {})))
        run.results[sid] = AnalysisResultInfo(
            f"{aid}/{sid}",
            aid,
            sid,
            trajectory(x["source"]) if x else None,
            path,
            tuple(x.get("columns", ())),
            x.get("rows"),
            x.get("selection"),
            x.get("measurement"),
            root,
        )
        seen.add(path)
        if sid in sims:
            run.simulations[sid] = sims[sid]
            sims[sid].analyses[aid] = run
        elif sid in concats:
            concats[sid].analyses[aid] = run

    for x in events:
        key = x.get("command_id")
        event = x["event"]
        if event == "stripped":
            pairs = {
                sid: StripResult(trajectory(v["input"]), trajectory(v["output"]))
                for sid, v in x["results"].items()
            }
            strips[key] = strip = StripInfo(key, x["selection"], pairs)
            for sid in pairs:
                if sid in sims:
                    sims[sid].strippings[key] = strip
        elif event == "concatenated":
            parents = {
                sid: concats.get(sid) or trajectory(d)
                for sid, d in x["parents"].items()
            }
            concats[key] = c = ConcatenationInfo(
                key,
                e,
                trajectory(x["output"]),
                parents,
                tuple(x["contributors"]),
                commands[key]["arguments"].get("name"),
            )
            for sid in c.contributors:
                if sid in sims:
                    sims[sid].concatenations[key] = c
                    c._simulations[sid] = sims[sid]
            for sid in parents:
                if sid in concats:
                    concats[sid].children[key] = c
        elif event == "analysis" and x.get("dat"):
            attach(key, x["analysis"], x["subject"], root / x["dat"], x)
        elif event == "boolean":
            run = analyses.get(x["analysis_id"])
            conditions[key] = b = BoolInfo(
                key,
                e,
                x["operation"],
                commands[key]["arguments"],
                run,
                tuple(conditions[k] for k in x["operands"]),
                root / x["path"],
                tuple(x["subjects"]),
            )
            if run:
                run.bools[key] = b
            for sid in b.subjects:
                if run:
                    run.results[sid].bools[key] = b
                target = sims.get(sid) or concats.get(sid)
                if target:
                    target.bools[key] = b
        elif event in ("analysis_plot", "plot"):
            pid = f"plot{len(plots) + 1:02d}"
            outputs = (
                tuple(root / p for p in x.get("outputs", []))
                if event == "analysis_plot"
                else ()
            )
            linked = (
                analyses[key].results
                if key in analyses
                else {
                    r.id: r
                    for run in analyses.values()
                    for r in run.results.values()
                    if str(r.dat_path) in x.get("dats", [])
                }
            )
            plots[pid] = PlotInfo(
                pid, linked, x, outputs or tuple(Path(p) for p in x.get("outputs", []))
            )
    for system in systems.values():
        for path in sorted(system.layout.analysis_dir.glob("*/*.dat")):
            if (
                path.parent.name.startswith(".")
                or path in seen
                or not path.with_suffix(".in").is_file()
            ):
                continue
            sid = f"{system.id}/{path.name.split('_')[0]}"
            if sid in sims:
                attach(
                    "legacy/" + path.relative_to(root).as_posix(),
                    path.parent.name,
                    sid,
                    path,
                    {},
                )
    if subjects is not None:
        chosen = e.subjects.simulations(subjects, require_trajectories=False)
        names = list(subjects) if not isinstance(subjects, str) else [subjects]
        systems = {k: systems[k] for k in names}
        sims = {s.key: sims[s.key] for s in chosen}
        builds = {k: v for k, v in builds.items() if v.system in systems}
        concats = {
            k: v for k, v in concats.items() if set(sims).intersection(v.contributors)
        }
        targets = sims.keys() | concats.keys()
        analyses = {k: v for k, v in analyses.items() if targets & v.results.keys()}
        conditions = Registry(
            (k, v) for k, v in conditions.items() if targets.intersection(v.subjects)
        )
        strips = {k: v for k, v in strips.items() if targets & v.results.keys()}
        trajectories = {
            k: v for k, v in trajectories.items() if v.data["subject"] in targets
        }
        plots = {k: v for k, v in plots.items() if targets & v.results.keys()}
    settings = (
        json.loads(e.layout.settings_path.read_text())
        if e.layout.settings_path.exists()
        else {}
    )
    info = ExperimentInfo(
        root,
        settings,
        events,
        systems,
        sims,
        builds,
        analyses,
        conditions,
        trajectories,
        strips,
        concats,
        plots,
    )
    visited = set()

    def seal(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        for key, value in vars(node).items():
            if isinstance(value, dict):
                if isinstance(value, Registry):
                    value.sealed = True
                else:
                    object.__setattr__(node, key, MappingProxyType(value))
                for obj in value.values():
                    if isinstance(obj, Node):
                        seal(obj)
            elif isinstance(value, Node):
                seal(value)

    seal(info)
    return info
