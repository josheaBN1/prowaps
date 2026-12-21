"""Agnostic RMSD.

This is a "nuclear" function: drop it anywhere, hand it a topology and one or
more trajectories, get a DataFrame back.

It knows **nothing** about ``analysis/``, ``simNN`` directories, or
``strip.md.nc``. Those are conventions, and conventions live one layer up in
:mod:`prowaps.experiment`. That separation is precisely what makes this function
reusable and what made the original ``rmsd()`` impossible to reuse.

Side effects are confined to ``out_dir``. If you do not give one, a temporary
directory is used and nothing is left behind in your CWD.

Always computes the full trace over every frame given -- no ``start``/``end``/
``stride`` windowing here. cpptraj has no native per-analysis frame-range
input for ``rms`` itself (only a per-file ``trajin`` one, local to that file
and awkward to make correct across a variable number of concatenated
``prod.nc``/``ext*.nc`` files), and windowing a trace for *display* is a
plotting-layer concern, not a compute-layer one -- it belongs with the
not-yet-built ``plot/`` module, operating on the full DataFrame this function
already returns.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Sequence

import pandas as pd

from ..core import (
    Executor,
    PathLike,
    cpptraj_path,
    ensure_dir,
    render_to_file,
    resolve_path,
    run_cpptraj,
)
from ..plot.export import raw_graph_formats, write_raw_graphs
from .selections import trajectory_frame_count, validate_sele


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise ValueError("name must be a non-empty output basename")
    if any(ch in name for ch in ("/", "\\", "\x00")) or any(ord(ch) < 32 for ch in name):
        raise ValueError("name must be a safe basename, not a path")
    return name


def rmsd(
    top: PathLike,
    traj: PathLike | Sequence[PathLike],
    *,
    sele: str,
    ref_structure: PathLike | Literal["self"],
    ref_frame: int,
    name: str,
    out_dir: PathLike | None = None,
    executor: Executor | None = None,
    graph_dir: PathLike | None = None,
    write_html: bool = False,
    write_png: bool = False,
    write_svg: bool = False,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Compute mass-weighted RMSD over one or more trajectories.

    Multiple trajectories are loaded as consecutive ``trajin`` lines, so an
    original run plus its extensions come back as one continuous frame series.
    This lets native Python re-check stability after extending. The
    trajectory is auto-imaged (``autoimage``) before the RMSD fit, so solvent
    re-wraps around the solute instead of visually scattering across the box,
    and the fit itself can't be thrown off by the solute crossing a periodic
    boundary.

    :param top: Topology (prmtop/pdb).
    :param traj: One trajectory, or a sequence of them in time order.
    :param sele: Native cpptraj atom selection, e.g. ``"@CA"`` or
        ``":1-50@C,CA,N"``.
    :param ref_structure: Reference structure, or ``"self"`` to use
        frame ``ref_frame`` of ``traj`` itself.
    :param ref_frame: Frame (1-based, cpptraj-native) of ``ref_structure`` to
        use as the reference.
    :param out_dir: Where the ``.in`` script and ``.dat`` output are written.
        Defaults to a temporary directory.
    :param name: Basename for the generated script/data files.
    :returns: cpptraj's table exactly as read, without renaming columns,
        adding time, converting units, or rewriting the output file.
    :raises FileNotFoundError: if ``top`` or any trajectory is missing.
    :raises CpptrajError: if cpptraj fails.
    """
    formats = raw_graph_formats(graph_dir, write_html, write_png, write_svg, overwrite)
    top = resolve_path(top, kind="topology")
    if isinstance(ref_frame, bool) or not isinstance(ref_frame, int) or ref_frame < 1:
        raise ValueError("ref_frame must be a positive 1-based integer")
    sele = validate_sele(top, sele, executor=executor)

    trajs = [traj] if isinstance(traj, (str, Path)) else list(traj)
    if not trajs:
        raise ValueError("rmsd() requires at least one trajectory")
    trajs = [resolve_path(t, kind="trajectory") for t in trajs]

    if ref_structure == "self":
        reference_path = trajs[0]
    else:
        reference_path = resolve_path(ref_structure, kind="reference")
    available_frames = trajectory_frame_count(top, reference_path, executor=executor)
    if ref_frame > available_frames:
        raise ValueError(
            f"ref_frame={ref_frame} is outside available reference frames 1..{available_frames}"
        )

    output_name = _validate_name(name)
    temporary = TemporaryDirectory(prefix="prowaps_") if out_dir is None else None
    if temporary is not None:
        output_dir = Path(temporary.name)
    else:
        assert out_dir is not None
        output_dir = ensure_dir(out_dir)

    dat_path = output_dir / f"{output_name}.dat"
    script_path = output_dir / f"{output_name}.in"

    trajin_lines = "\n".join(f"trajin {cpptraj_path(t, cwd=output_dir)}" for t in trajs)
    if ref_structure == "self":
        ref_line = f"reference {cpptraj_path(trajs[0], cwd=output_dir)} {ref_frame}"
    else:
        ref_line = f"reference {cpptraj_path(reference_path, cwd=output_dir)} {ref_frame}"

    try:
        render_to_file(
            "rmsd.in",
            script_path,
            top=cpptraj_path(top, cwd=output_dir),
            trajin_lines=trajin_lines,
            ref_line=ref_line,
            sele=sele,
            out=cpptraj_path(dat_path, cwd=output_dir),
        )
        run_cpptraj(script_path, cwd=output_dir, executor=executor)
        result = pd.read_csv(dat_path, sep=r"\s+", engine="python")
        write_raw_graphs(result, graph_dir, name, formats, overwrite, "rmsd_calc", "RMSD (Å)")
        return result
    finally:
        if temporary is not None:
            temporary.cleanup()
