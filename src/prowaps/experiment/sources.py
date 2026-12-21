"""Versioned coordinate sources shared by analyses and frame extraction."""

from __future__ import annotations
from contextlib import ExitStack

import hashlib
import logging
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from pathlib import Path

import pandas as pd

from .layout import Sim
from .log import writer
from .simulation import _mdin_facts


def identity(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def measurement(frame):
    n = 3 if "Time (ns)" in frame else 2
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame.iloc[:, :n], index=False).values.tobytes()
    ).hexdigest()


def describe(root, key, top, paths, dt, system, kind="original"):
    files = [top, *paths]
    data = dict(
        subject=key,
        system=system,
        kind=kind,
        top=top.relative_to(root).as_posix(),
        paths=[p.relative_to(root).as_posix() for p in paths],
        versions=[identity(p) for p in files],
        dt=dt,
    )
    data["id"] = key + "@" + hashlib.sha256(repr(data).encode()).hexdigest()[:16]
    return data


def original(e, sim):
    dt = _mdin_facts(sim.dir / "prod.in").get("ns_per_frame") or e.ns_per_frame
    data = describe(
        e.layout.root, sim.key, sim.topology, sim.trajectories, dt, sim.system
    )
    counts = [
        _mdin_facts(p.with_suffix(".in")).get("frames_expected")
        for p in sim.trajectories
    ]
    if all(counts):
        data["frame_count"] = sum(counts)
    return data


def verify(root, data):
    paths = [root / p for p in [data["top"], *data["paths"]]]
    if (
        any(not p.is_file() for p in paths)
        or [identity(p) for p in paths] != data["versions"]
    ):
        raise ValueError(f"missing or modified trajectory or topology for {data['id']}")


def choose(e, base, source, events):
    if source == "original" or base["kind"] == "concat":
        verify(e.layout.root, base)
        return base
    for event in reversed(events):
        if event["event"] != "stripped" or base["subject"] not in event["results"]:
            continue
        item = event["results"][base["subject"]]
        if source == event["command_id"] or (
            source == "auto" and item["input"]["id"] == base["id"]
        ):
            try:
                verify(e.layout.root, item["output"])
            except ValueError:
                if source != "auto":
                    raise
                logging.getLogger(__name__).warning(
                    "ignoring missing or modified %s", event["command_id"]
                )
                continue
            return item["output"]
        if source == "auto":
            logging.getLogger(__name__).warning(
                "%s strip is outdated, using original", base["subject"]
            )
            break
    if source != "auto":
        raise ValueError(f"unknown strip {source} for {base['subject']}")
    verify(e.layout.root, base)
    return base


def resolve(e, subjects, concatenations, source):
    events = list(e.log.records())
    data = {}
    if concatenations is None or subjects is not None:
        for sim in e.subjects.simulations(subjects, require_trajectories=True):
            data[sim.key] = choose(e, original(e, sim), source, events)
    if concatenations is not None:
        if not isinstance(concatenations, (list, tuple)):
            concatenations = [concatenations]
        available = {
            x["command_id"]: x["output"] for x in events if x["event"] == "concatenated"
        }
        for obj in concatenations:
            key = getattr(obj, "id", obj)
            if (
                hasattr(obj, "experiment")
                and obj.experiment.layout.root != e.layout.root
            ):
                raise ValueError("concatenation belongs to a different Experiment")
            if key not in available or key in data:
                raise ValueError(f"unknown or duplicate concatenation {key}")
            data[key] = available[key]
            verify(e.layout.root, data[key])
    if not data:
        raise ValueError("no completed trajectories selected")
    return data


@dataclass(frozen=True)
class Input(Sim):
    inputs: tuple[Path, ...]
    subject: str

    @property
    def key(self):
        return self.subject

    @property
    def analysis_trajectories(self):
        return self.inputs


def analysis_command(fn):
    @wraps(fn)
    def run(self, *args, **kw):
        from .log import current

        owner = self
        if fn.__name__ == "daughter_dihedral":
            if current.get() is not None:
                return fn(self, *args, **kw)
            self = owner.experiment
        bound = signature(fn).bind(owner, *args, **kw)
        bound.apply_defaults()
        params = dict(bound.arguments)
        params.pop("self")
        subjects = params.pop("subjects")
        concats = params.pop("concatenations", None)
        source = params.pop("source", "auto")
        root = self.layout.root
        with writer(root):
            sources = resolve(self, subjects, concats, source)
            inputs = dict(sources)
            refs = dict(params.get("references") or {})
            if params.get("ref_structure", "self") != "self":
                refs["reference"] = params["ref_structure"]
            for name, path in refs.items():
                if Path(path).is_file():
                    inputs["reference:" + name] = identity(Path(path))
            with self.log.command(
                params.get("kind", fn.__name__), params, inputs
            ) as cmd:
                cmd.sources = sources
                cmd.selected = []
                for key, d in sources.items():
                    paths = tuple(root / p for p in d["paths"])
                    directory = root / key if "/" in key else paths[0].parent
                    cmd.selected.append(
                        Input(
                            directory.name,
                            d["system"],
                            directory,
                            root / d["top"],
                            paths,
                            key,
                        )
                    )
                with ExitStack() as pending:
                    cmd.pending = pending
                    return fn(owner, *args, **kw)

    return run
