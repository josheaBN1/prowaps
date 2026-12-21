"""Ordered cpptraj coordinate extraction and solvent removal."""

import os
import re
from numbers import Integral
from pathlib import Path

from ..core.cpptraj import cpptraj_path, run_cpptraj
from .selections import trajectory_frame_count


def _prefix(out_dir, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("invalid trajectory name")
    folder = Path(out_dir).resolve()
    if any((folder / (name + ext)).exists() for ext in (".nc", ".in", ".top.in")):
        raise FileExistsError(folder / name)
    folder.mkdir(exist_ok=True, parents=True)
    return folder / name


def _path(path, cwd):
    return cpptraj_path(os.path.relpath(path, cwd), cwd=cwd)


def runs(requests):
    """Coalesce adjacent increasing frames without sorting or deduplication."""
    result = []
    for path, n in requests:
        if result and result[-1][0] == path and result[-1][2] + 1 == n:
            result[-1][2] = n
        else:
            result.append([path, n, n])
    return result


def concatenate(topology, trajectories, *, out_dir, name="concat", executor=None):
    requests = []
    for path, frames in trajectories.items():
        count = trajectory_frame_count(topology, path, executor=executor)
        for n in frames:
            if (
                isinstance(n, bool)
                or not isinstance(n, Integral)
                or not 1 <= n <= count
            ):
                raise ValueError(f"{path}: expected a frame in 1..{count}")
            requests.append((Path(path).resolve(), int(n)))
    return extract(topology, requests, out_dir, name, executor)


def extract(topology, requests, out_dir, name, executor):
    if not requests:
        raise ValueError("no frames selected")
    prefix = _prefix(out_dir, name)
    cwd = prefix.parent
    lines = ["parm " + _path(topology, cwd)]
    for path, start, end in runs(requests):
        lines.append(f"trajin {_path(path, cwd)} {start} {end}")
    return _execute(prefix, lines, topology, len(requests), executor)


def _execute(prefix, lines, top, count, executor):
    script = prefix.with_suffix(".in")
    output = prefix.with_suffix(".nc")
    lines.extend([f"trajout {output.name} netcdf", "run", "quit", ""])
    script.write_text("\n".join(lines), encoding="utf8")
    run_cpptraj(script, cwd=prefix.parent, executor=executor)
    if (
        not output.is_file()
        or trajectory_frame_count(top, output, executor=executor) != count
    ):
        raise ValueError("cpptraj output has wrong frame count")
    return output


def strip(topology, trajectories, *, sele, out_dir, name="strip", executor=None):
    if not sele or any(c.isspace() for c in sele):
        raise ValueError("expected a single cpptraj mask")
    prefix = _prefix(out_dir, name)
    cwd = prefix.parent
    parm = "parm " + _path(topology, cwd)
    top = prefix.with_suffix(".prmtop")
    if top.exists():
        raise FileExistsError(top)
    script = prefix.with_suffix(".top.in")
    script.write_text(
        f"{parm}\nparmstrip {sele}\nparmwrite out {top.name}\nquit\n", encoding="utf8"
    )
    run_cpptraj(script, cwd=cwd, executor=executor)
    if not top.is_file():
        raise ValueError("missing stripped topology")
    lines = [parm]
    count = 0
    for path in trajectories:
        count += trajectory_frame_count(topology, path, executor=executor)
        lines.append("trajin " + _path(path, cwd))
    lines.append("strip " + sele)
    return top, _execute(prefix, lines, top, count, executor)
