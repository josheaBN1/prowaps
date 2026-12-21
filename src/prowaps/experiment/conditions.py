"""Durable scalar verdicts and frame masks for Experiment analyses."""

from __future__ import annotations

import json
from functools import wraps
from inspect import signature
from pathlib import Path

import pandas as pd

from .layout import ExperimentLayout
from .log import ExperimentLog, writer
from .sources import measurement


def save(log, cmd, operation, domains, analysis=None, operands=()):
    root = log.layout.root
    path = root / "bools" / f"{cmd.id}.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(domains, f, separators=(",", ":"))
    log.record(
        "boolean",
        f"{cmd.id}: {operation}",
        operation=operation,
        analysis_id=analysis,
        subjects=list(domains),
        operands=operands,
        path=path.relative_to(root).as_posix(),
    )


def registered(fn):
    @wraps(fn)
    def evaluate(data, *args, **kwargs):
        from ..bools import _iter_leaves, _window_selection

        leaves = list(_iter_leaves(data))
        linked = [
            v
            for _, v in leaves
            if isinstance(v, pd.DataFrame) and "analysis_id" in v.attrs
        ]
        if not linked:
            return fn(data, *args, **kwargs)
        if (
            len(linked) != len(leaves)
            or len(
                {(v.attrs["experiment_root"], v.attrs["analysis_id"]) for v in linked}
            )
            != 1
        ):
            raise ValueError("evaluate each linked analysis separately")
        attrs = linked[0].attrs
        root = Path(attrs["experiment_root"])
        aid = attrs["analysis_id"]
        log = ExperimentLog(ExperimentLayout(root))
        bound = signature(fn).bind(data, *args, **kwargs)
        bound.apply_defaults()
        params = dict(bound.arguments)
        params.pop("data")
        subjects = [v.attrs["subject"] for v in linked]
        with writer(root):
            records = {
                r["subject"]: r
                for r in log.records()
                if r.get("command_id") == aid and r["event"] == "analysis"
            }
            if len(set(subjects)) != len(subjects):
                raise ValueError("duplicate analysis subjects")
            for v in linked:
                r = records[v.attrs["subject"]]
                path = root / r["dat"]
                if Path(v.attrs["dat_path"]) != path or any(
                    measurement(df) != r["measurement"]
                    for df in (v, pd.read_csv(path, sep="\t"))
                ):
                    raise ValueError(f"changed or transformed analysis data: {path}")
                if fn.__name__ == "is_stable" and v.attrs.get("frame_only"):
                    raise ValueError("stability requires continuous physical time")
            with log.command(aid + "_" + fn.__name__, params, subjects) as cmd:
                result = fn(data, *args, **kwargs)
                domains = {}
                for (_, v), (_, answer) in zip(leaves, _iter_leaves(result)):
                    sid = v.attrs["subject"]
                    active = v
                    if params.get("ns_window") is not None:
                        active = v.loc[
                            _window_selection(
                                v["Time (ns)"].to_numpy(), params["ns_window"]
                            )
                        ]
                    source = records[sid]["source"]
                    domains[sid] = dict(
                        frames=active["Frame"].astype(int).tolist(),
                        value=answer.tolist()
                        if isinstance(answer, pd.Series)
                        else bool(answer),
                        source=source,
                        column=v.attrs.get("bool_column")
                        if params.get("write")
                        else None,
                    )
                    v.attrs["bool_id"] = cmd.id
                save(log, cmd, fn.__name__, domains, aid)
                return result

    return evaluate


def mask(domain):
    values = domain["value"]
    if isinstance(values, bool):
        values = [values] * len(domain["frames"])
    return dict(zip(domain["frames"], values, strict=True))


def combine(left, op, right=None):
    from operator import and_, or_, xor

    from .index import BoolInfo

    operands = [left.id]
    a = left.domains
    b = None
    if right is None and op != "not":
        raise TypeError("expected another BoolInfo")
    if right is not None:
        if (
            not isinstance(right, BoolInfo)
            or right.experiment.layout.root != left.experiment.layout.root
        ):
            raise ValueError("conditions must belong to one Experiment")
        b = right.domains
        if a.keys() != b.keys():
            raise ValueError("different subjects")
        operands.append(right.id)
    domains = {}
    for key, d in a.items():
        m = mask(d)
        if b is None:
            out = {f: not v for f, v in m.items()}
        else:
            other = b[key]
            if d["source"].get("origin", d["source"]["id"]) != other["source"].get(
                "origin", other["source"]["id"]
            ):
                raise ValueError("different trajectory versions")
            n = mask(other)
            func = {"and": and_, "or": or_, "xor": xor}[op]
            out = {f: func(v, n[f]) for f, v in m.items() if f in n}
            if not out:
                raise ValueError("no common evaluated frames")
        domains[key] = dict(
            frames=list(out), value=list(out.values()), source=d["source"]
        )
    e = left.experiment
    with e.log.command(op, {}, operands) as cmd:
        save(e.log, cmd, op, domains, operands=operands)
    return e.bools[cmd.id]
