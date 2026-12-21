"""Resolve logical frame selections to physical cpptraj input blocks."""

from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

from ..cpptraj.selections import selected_indices, trajectory_frame_count
from ..cpptraj.trajectory import extract
from ..cpptraj.trajectory import strip as raw_strip
from ..MD.prmtop import read_prmtop_flag
from .conditions import mask
from .index import BoolInfo
from .log import writer
from .sources import choose, describe, resolve, verify


def strip(e, sele, subjects):
    root = e.layout.root
    with writer(root):
        inputs = resolve(e, subjects, None, "original")
        with (
            e.log.command("strip", {"sele": sele}, inputs) as cmd,
            ExitStack() as stages,
        ):
            ready = []
            results = {}
            for sid, d in inputs.items():
                parent = root / sid / "stripped"
                parent.mkdir(exist_ok=True)
                dest = parent / cmd.id
                if dest.exists():
                    raise FileExistsError(dest)
                work = stages.enter_context(TemporaryDirectory(dir=parent))
                top = root / d["top"]
                removed = selected_indices(top, sele, executor=e.executor)
                newtop, nc = raw_strip(
                    top,
                    [root / p for p in d["paths"]],
                    sele=sele,
                    out_dir=work,
                    name=cmd.id,
                    executor=e.executor,
                )
                old_atoms = read_prmtop_flag(top, "ATOM_NAME")
                excluded = set(removed)
                kept = [a for j, a in enumerate(old_atoms, 1) if j not in excluded]
                if not kept or kept != read_prmtop_flag(newtop, "ATOM_NAME"):
                    raise ValueError("stripped atom order differs from selection")
                starts = read_prmtop_flag(top, "RESIDUE_POINTER") + [len(old_atoms) + 1]
                dropped = [
                    j
                    for j, (a, b) in enumerate(zip(starts, starts[1:]))
                    if all(n in excluded for n in range(a, b))
                ]
                (Path(work) / "removed.json").write_text(json.dumps(removed))
                ready.append((sid, d, work, dest, newtop, nc, dropped))
            for sid, d, work, dest, newtop, nc, dropped in ready:
                Path(work).rename(dest)
                output = describe(
                    root,
                    sid,
                    dest / newtop.name,
                    [dest / nc.name],
                    d["dt"],
                    d["system"],
                    "strip",
                )
                output.update(
                    dropped=dropped,
                    origin=d["id"],
                    original=d,
                    frame_count=d.get("frame_count"),
                )
                results[sid] = {"input": d, "output": output}
            e.log.record(
                "stripped",
                f"{cmd.id}: stripped {sele}",
                results=results,
                selection=sele,
            )
    return e.strippings[cmd.id]


def pack_frames(rows):
    """Keep contiguous segment runs compact and preserve reordered observations."""
    blocks = []
    for row in rows:
        if blocks:
            start, count = blocks[-1]
            if (
                row["parent"] == start["parent"]
                and row["original_version"] == start["original_version"]
                and row["file"] == start["file"]
                and all(
                    row[k] == start[k] + count for k in ("frame", "position", "local")
                )
            ):
                blocks[-1][1] += 1
                continue
        blocks.append([row, 1])
    return blocks


def read_frames(path):
    rows = []
    for start, count in json.loads(path.read_text(encoding="utf8")):
        for j in range(count):
            row = start.copy()
            for k in ("frame", "position", "local"):
                row[k] += j
            row["time_ns"] = row["frame"] * row["dt"]
            rows.append(row)
    return rows


def _topology(path):
    # Compare every parameter section, ignoring only version timestamps and titles.
    text = path.read_text(encoding="ascii")
    if "%FLAG ATOM_NAME" not in text:
        raise ValueError(f"invalid topology {path}")
    return {
        section.splitlines()[0].strip(): section.splitlines()[1:]
        for section in text.split("%FLAG ")[1:]
        if section.splitlines()[0].strip() != "TITLE"
    }


def _conditions(e, items, op):
    if items is None:
        return {}, []
    if isinstance(items, BoolInfo):
        items = [items]
    if not items or op not in ("and", "or"):
        raise ValueError("expected conditions and combine='and' or 'or'")
    domains = {}
    ids = []
    for b in items:
        if not isinstance(b, BoolInfo) or b.experiment.layout.root != e.layout.root:
            raise ValueError("expected BoolInfo from this Experiment")
        data = b.domains
        if ids and domains.keys() != data.keys():
            raise ValueError("different condition subjects")
        for sid, d in data.items():
            if b.analysis is not None:
                result = b.analysis.results[sid]
                table = result.load()
                if b.ns_window is not None:
                    from ..bools import _window_selection

                    table = table.loc[
                        _window_selection(table["Time (ns)"].to_numpy(), b.ns_window)
                    ]
                if (
                    table.Frame.tolist() != d["frames"]
                    or d["source"] != result.trajectory.data
                ):
                    raise ValueError("boolean domain disagrees with parent analysis")
            observed = mask(d)
            source = d["source"]
            if ids:
                previous, old = domains[sid]
                if previous.get("origin", previous["id"]) != source.get(
                    "origin", source["id"]
                ):
                    raise ValueError("different input versions")
                observed = {
                    n: (old[n] and v if op == "and" else old[n] or v)
                    for n, v in observed.items()
                    if n in old
                }
                if not observed:
                    raise ValueError("no common evaluated frames")
            domains[sid] = (source, observed)
        ids.append(b.id)
    return domains, ids


def _sources(e, subjects, concats, frames, conditions, source):
    events = list(e.log.records())
    if (
        subjects is not None
        or concats is not None
        or not (conditions or isinstance(frames, Mapping))
    ):
        sources = resolve(e, subjects, concats, source)
        if conditions and not sources.keys() <= conditions.keys():
            raise ValueError("requested subjects outside condition")
    else:
        sources = dict.fromkeys(frames if isinstance(frames, Mapping) else conditions)
    if isinstance(frames, Mapping) and frames.keys() != sources.keys():
        raise ValueError("frame keys must match subjects")
    for key in sources:
        if conditions:
            if key not in conditions:
                raise ValueError(f"{key} outside condition")
            measured = conditions[key][0]
            base = measured.get("original", measured)
            d = choose(e, base, source, events)
            if d.get("origin", d["id"]) != base["id"]:
                raise ValueError("strip is from another version")
            sources[key] = d
        elif sources[key] is None:
            info = e.info()
            if key in info.simulations:
                if info.simulations[key].original is None:
                    raise ValueError(f"{key} has no completed production")
                sources[key] = choose(
                    e, dict(info.simulations[key].original.data), source, events
                )
            elif key in info.concatenations:
                sources[key] = dict(info.concatenations[key].output.data)
            else:
                raise ValueError(f"unknown subject {key}")
    return sources


def _segments(e, d):
    root = e.layout.root
    end = 0
    segments = []
    for file in d["paths"]:
        count = trajectory_frame_count(
            root / d["top"], root / file, executor=e.executor
        )
        segments.append((file, end, end + count))
        end += count
    return segments


def _locate(segments, frame):
    for path, start, end in segments:
        if start < frame <= end:
            return path, frame - start
    raise ValueError(f"frame {frame} outside 1..{segments[-1][-1]}")


def concatenate(
    e,
    subjects,
    frames,
    concats,
    bools,
    value,
    combine,
    source,
    ns_window,
    stride,
    name,
    dry_run,
):
    if frames is not None:
        frames = (
            {k: list(v) for k, v in frames.items()}
            if isinstance(frames, Mapping)
            else list(frames)
        )
    if type(value) is not bool or type(stride) is not int or stride < 1:
        raise ValueError("expected boolean value and positive integer stride")
    if ns_window is not None:
        if (
            len(ns_window) != 2
            or not 0 <= ns_window[0] <= ns_window[1]
            or not math.isfinite(ns_window[1])
        ):
            raise ValueError("invalid ns_window")
    root = e.layout.root
    with writer(root):
        domains, ids = _conditions(e, bools, combine)
        sources = _sources(e, subjects, concats, frames, domains, source)
        requests = []
        mapping = []
        components = defaultdict(list)
        parents = {}
        topology = None
        for sid, d in sources.items():
            verify(root, d)
            segments = _segments(e, d)
            original_segments = (
                _segments(e, d["original"]) if "original" in d else segments
            )
            previous = None
            if d["kind"] == "concat":
                previous = read_frames((root / d["paths"][0]).with_name("frames.json"))
            numbers = frames[sid] if isinstance(frames, Mapping) else frames
            if numbers is None:
                numbers = range(1, segments[-1][-1] + 1)
            kept = 0
            for n in numbers:
                if isinstance(n, bool) or not isinstance(n, Integral):
                    raise ValueError("expected one-based integer frames")
                n = int(n)
                path, local = _locate(segments, n)
                if domains and domains[sid][1].get(n) is not value:
                    continue
                if previous is not None:
                    row = previous[n - 1].copy()
                else:
                    file, idx = _locate(original_segments, n)
                    row = dict(
                        simulation=sid,
                        frame=n,
                        file=file,
                        local=idx,
                        dt=d["dt"],
                        time_ns=n * d["dt"],
                    )
                if (
                    ns_window
                    and not ns_window[0] - 1e-10
                    <= row["time_ns"]
                    <= ns_window[1] + 1e-10
                ):
                    continue
                kept += 1
                if (kept - 1) % stride:
                    continue
                if sid not in parents:
                    candidate = _topology(root / d["top"])
                    if topology is not None and topology != candidate:
                        raise ValueError(f"incompatible topology for {sid}")
                    topology = candidate
                    parents[sid] = d
                row.update(parent=sid, position=n, version=d["id"])
                row.setdefault("original_version", d.get("origin", d["id"]))
                components[row["simulation"]].append(row["frame"])
                mapping.append(row)
                requests.append((root / path, local))
        if not requests:
            raise ValueError("no matching frames")
        if dry_run:
            return dict(
                count=len(mapping), components=dict(components), parents=list(parents)
            )
        params = dict(
            name=name,
            bools=ids,
            value=value,
            combine=combine,
            stride=stride,
            ns_window=ns_window,
            frames=frames,
        )
        with e.log.command("concat", params, sources) as cmd:
            parent = root / "concatenations"
            parent.mkdir(exist_ok=True)
            dest = parent / cmd.id
            if dest.exists():
                raise FileExistsError(dest)
            first = next(iter(parents.values()))
            with TemporaryDirectory(dir=parent) as work:
                top = Path(work) / (cmd.id + ".prmtop")
                shutil.copy2(root / first["top"], top)
                nc = extract(top, requests, work, cmd.id, e.executor)
                (Path(work) / "frames.json").write_text(
                    json.dumps(pack_frames(mapping), separators=(",", ":")),
                    encoding="utf8",
                )
                Path(work).rename(dest)
            continuous = all(
                row["original_version"] == mapping[0]["original_version"]
                and row["frame"] == mapping[0]["frame"] + j
                for j, row in enumerate(mapping)
            )
            dt = mapping[0]["dt"] if continuous else None
            output = describe(
                root,
                cmd.id,
                dest / top.name,
                [dest / nc.name],
                dt,
                first["system"],
                "concat",
            )
            output["dropped"] = first.get("dropped", [])
            output["frame_count"] = len(mapping)
            if dt is not None:
                output["offset"] = mapping[0]["time_ns"] - dt
            e.log.record(
                "concatenated",
                f"{cmd.id}: {len(mapping)} frames",
                output=output,
                contributors=list(components),
                parents=parents,
            )
    return e.concatenations[cmd.id]
