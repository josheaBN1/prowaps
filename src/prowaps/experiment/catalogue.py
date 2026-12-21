"""Discover plottable analyses from the durable Experiment layout."""

from __future__ import annotations

import json
import logging
import re
import shlex
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import PathLike, read_dat
from ..plot.catalogue import (
    CatalogueDat,
    CatalogueExperiment,
    CatalogueNc,
    CatalogueSystem,
    TrajectoryRole,
    value_columns,
)
from ..plot.model import NcRef
from .log import ExperimentLog
from .layout import ANALYSIS_DIR_NAMES, ExperimentLayout

log = logging.getLogger(__name__)

DISCOVERY_DEPTH = 3
_EXT_RE = re.compile(r"^ext\d+\.nc$")


def find_experiments(
    start: PathLike = ".", *, depth: int = DISCOVERY_DEPTH
) -> list[Path]:
    """Experiment roots at or below ``start``, identified by ``experiment.json``."""
    root = Path(start).expanduser().resolve()
    found: list[Path] = []

    def walk(directory: Path, level: int) -> None:
        if level > depth:
            return
        try:
            if (directory / "experiment.json").is_file():
                found.append(directory)
                return
            children = sorted(path for path in directory.iterdir() if path.is_dir())
        except OSError:
            return
        for child in children:
            if child.name.startswith(".") or child.name in {
                "build",
                "plots",
                "analysis",
            }:
                continue
            walk(child, level + 1)

    if root.is_file():
        root = root.parent
    walk(root, 0)
    return found


def _role(path: Path) -> TrajectoryRole:
    if "concatenations" in path.parts:
        return TrajectoryRole.CONCAT
    if "stripped" in path.parts:
        return TrajectoryRole.STRIP
    if path.name == "prod.nc":
        return TrajectoryRole.PROD
    if _EXT_RE.fullmatch(path.name):
        return TrajectoryRole.EXTENSION
    if path.name.startswith("preprod_"):
        return TrajectoryRole.PREPROD
    return TrajectoryRole.UNKNOWN


def _script_inputs(script: Path) -> tuple[Path, ...]:
    inputs: list[Path] = []
    for raw in script.read_text(encoding="utf-8").splitlines():
        pieces = raw.split(maxsplit=1)
        if len(pieces) >= 2 and pieces[0].lower() == "trajin":
            path = Path(shlex.split(pieces[1])[0]).expanduser()
            inputs.append(
                path if path.is_absolute() else (script.parent / path).resolve()
            )
    return tuple(inputs)


def _script_params(script: Path, kind: str) -> dict[str, object]:
    """Recover useful display parameters from the rendered cpptraj input."""
    raw_lines = script.read_text(encoding="utf-8").splitlines()
    lines = [line.split() for line in raw_lines]
    if kind == "rmsd":
        action = next(
            (parts for parts in lines if parts[:2] == ["rms", "rmsd_calc"]), None
        )
        reference = next(
            (
                shlex.split(raw)
                for raw, parts in zip(raw_lines, lines)
                if parts[:1] == ["reference"]
            ),
            (),
        )
        params: dict[str, object] = {}
        if action and len(action) > 2:
            params["sele"] = action[2]
        if reference and len(reference) > 2:
            params["ref"] = f"{Path(reference[1]).name}:{reference[2]}"
        return params
    if kind == "distance":
        action = next(
            (parts for parts in lines if parts[:2] == ["distance", "distance_calc"]),
            None,
        )
        if not action:
            return {}
        try:
            stop = action.index("out")
        except ValueError:
            stop = len(action)
        return {"target": " ".join(action[2:stop])}
    action = next(
        (parts for parts in lines if parts[:2] == ["dihedral", "dihedral_calc"]), None
    )
    if not action:
        return {}
    try:
        stop = action.index("out")
    except ValueError:
        stop = len(action)
    return {"sele_list": action[2:stop], "range360": "range360" in action}


def _sampling(path: Path) -> float:
    frame = read_dat(path)
    if "Frame" not in frame or "Time (ns)" not in frame:
        raise ValueError(
            f"{path}: standard analysis data requires Frame and Time (ns) columns"
        )
    numbers = pd.to_numeric(frame["Frame"], errors="raise").to_numpy(dtype=float)
    times = pd.to_numeric(frame["Time (ns)"], errors="raise").to_numpy(dtype=float)
    if len(frame) > 1:
        delta_frames = np.diff(numbers)
        valid = delta_frames != 0
        if valid.any():
            return float(np.median(np.diff(times)[valid] / delta_frames[valid]))
    if len(frame) == 1 and numbers[0] != 0:
        return float(times[0] / numbers[0])
    raise ValueError(f"{path}: cannot infer sampling from the persisted table")


def _dat(dat: Path, script: Path, system: str) -> CatalogueDat:
    kind = dat.parent.name
    inputs = _script_inputs(script)
    folder = script.parents[2]

    def moved(path):
        if path.is_file():
            return path
        for i, part in enumerate(path.parts):
            if part == folder.name:
                candidate = folder.joinpath(*path.parts[i + 1 :])
                if candidate.is_file():
                    return candidate
        return path

    inputs = tuple(moved(p) for p in inputs)
    table = read_dat(dat)
    return CatalogueDat(
        path=dat,
        ns_per_frame=_sampling(dat),
        kind=kind,
        params=_script_params(script, kind),
        columns=tuple(value_columns(dat)),
        inputs_nc=tuple(
            NcRef(path=str(path), role=_role(path).value, present=path.exists())
            for path in inputs
        ),
        t0_ns=float(table["Time (ns)"].iloc[0]) if len(table) else 0.0,
        n_rows=len(table),
        system=system,
        ns_per_frame_source="dat",
        simulation=inputs[0].parent.name if inputs else "",
    )


def catalogue_from_experiment(root: PathLike) -> CatalogueExperiment:
    """Read versioned results and supplement them with paired legacy tables."""
    root = Path(root).expanduser().resolve()
    if root.is_file():
        root = root.parent
    layout = ExperimentLayout(root)
    if not layout.settings_path.exists():
        raise FileNotFoundError(
            f"not an Experiment root (missing {layout.settings_path})"
        )
    try:
        name = str(
            json.loads(layout.settings_path.read_text()).get("experiment_name")
            or root.name
        )
    except (OSError, ValueError):
        name = root.name

    history = list(ExperimentLog(layout).records())
    commands = {
        r["command_id"]: r["arguments"]
        for r in history
        if r["event"] == "command_started"
    }
    logged = defaultdict(list)
    derived = defaultdict(set)
    known = set()
    for event in history:
        if event["event"] == "analysis" and event.get("dat"):
            source = event["source"]
            path = root / event["dat"]
            known.add(path)
            if not path.is_file():
                continue
            inputs = [root / p for p in source["paths"]]
            params = dict(commands.get(event["command_id"], {}))
            params.update(id=event["command_id"], selection=event.get("selection"))
            if event["analysis"] == "rmsd":
                ref = params.get("ref_structure", "self")
                label = inputs[0].name if ref == "self" else Path(ref).name
                params["ref"] = f"{label}:{params.get('ref_frame', 1)}"
            logged[event["system"]].append(
                CatalogueDat(
                    path=path,
                    ns_per_frame=source["dt"] or 1.0,
                    kind=event["analysis"],
                    params=params,
                    columns=(event["columns"][-1],),
                    inputs_nc=tuple(
                        NcRef(path=str(p), role=_role(p).value, present=p.exists())
                        for p in inputs
                    ),
                    t0_ns=(source["dt"] or 0.0) + source.get("offset", 0),
                    n_rows=event["rows"],
                    system=event["system"],
                    ns_per_frame_source="frame" if source["dt"] is None else "dat",
                    simulation=event["simulation"],
                )
            )
        if event["event"] == "concatenated":
            d = event["output"]
            derived[d["system"]].add(root / d["paths"][0])
        if event["event"] == "stripped":
            for result in event["results"].values():
                d = result["output"]
                derived[d["system"]].add(root / d["paths"][0])
    systems: list[CatalogueSystem] = []
    for system in layout.systems():
        analyses: list[CatalogueDat] = logged[system.name]
        for kind in sorted(ANALYSIS_DIR_NAMES):
            directory = system.analysis_dir / kind
            if not directory.is_dir():
                continue
            for dat_path in sorted(directory.glob("*.dat")):
                if dat_path in known:
                    continue
                script = dat_path.with_suffix(".in")
                if not script.is_file():
                    log.warning(
                        "%s: ignoring analysis without paired .in file", dat_path
                    )
                    continue
                try:
                    analyses.append(
                        _dat(dat_path.resolve(), script.resolve(), system.name)
                    )
                except (OSError, ValueError) as exc:
                    log.warning("%s: ignoring unreadable analysis (%s)", dat_path, exc)

        dats_by_nc: dict[Path, list[CatalogueDat]] = defaultdict(list)
        for analysis in analyses:
            for source in analysis.inputs_nc:
                dats_by_nc[Path(source.path).resolve()].append(analysis)

        trajectories = {
            path.resolve() for sim in system.sims() for path in sim.dir.glob("*.nc")
        }
        trajectories.update(derived[system.name])
        trajectories.update(dats_by_nc)
        ncs = []
        for trajectory in sorted(trajectories):
            role = _role(trajectory)
            extension_count = 0
            if role is TrajectoryRole.PROD:
                extension_count = len(list(trajectory.parent.glob("ext*.nc")))
            try:
                relative = trajectory.relative_to(root).as_posix()
            except ValueError:
                relative = str(trajectory)
            attached = tuple(
                sorted(dats_by_nc.get(trajectory, ()), key=lambda item: str(item.path))
            )
            sampling = attached[0].ns_per_frame if attached else None
            ncs.append(
                CatalogueNc(
                    path=trajectory,
                    role=role,
                    ns_per_frame=sampling,
                    t0_ns=0.0,
                    present=trajectory.exists(),
                    dats=attached,
                    display_path=f"{name}/{relative}",
                    extension_count=extension_count,
                )
            )

        # An analysis whose script has no trajin is still inspectable.
        unattached = tuple(dat for dat in analyses if not dat.inputs_nc)
        if unattached:
            ncs.append(
                CatalogueNc(
                    path=system.analysis_dir,
                    present=False,
                    dats=unattached,
                    display_path=f"{name}/{system.name}/analysis",
                )
            )
        systems.append(CatalogueSystem(name=system.name, ncs=tuple(ncs)))
    return CatalogueExperiment(name=name, root=root, systems=tuple(systems))


def plot_builder(
    *experiments,
    out_dir: PathLike | None = None,
    backend: str | None = None,
    keys: str | None = None,
    search_from: PathLike = ".",
    on_written=None,
):
    """Start the interactive plot builder over discovered Experiment data."""
    from ..plot.tui.run import build_plot

    experiment_objects = [
        item for item in experiments if hasattr(item, "layout") and hasattr(item, "log")
    ]
    roots = [
        item.layout.root if item in experiment_objects else item for item in experiments
    ]
    loaded = [catalogue_from_experiment(path) for path in roots]
    if out_dir is None and experiment_objects:
        out_dir = experiment_objects[0].layout.plots_dir

    def record_written(runner):
        dats = sorted(
            {series.source.dat for series in runner.state.spec.series.values()}, key=str
        )
        for experiment in experiment_objects:
            experiment.log.record(
                "plot",
                f"generated {len(runner.written)} file(s) from {len(dats)} .dat file(s)",
                dats=dats,
                outputs=list(runner.written),
            )
        if on_written is not None:
            on_written(runner)

    return build_plot(
        loaded,
        load_catalogue=catalogue_from_experiment,
        discovered=[] if loaded else find_experiments(search_from),
        out_dir=out_dir,
        backend=backend,
        keys=keys,
        on_written=record_written
        if experiment_objects or on_written is not None
        else None,
    )
