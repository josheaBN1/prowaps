"""cpptraj-backed distance calculations.

The path-oriented :func:`distance` function accepts either two atom selections or
one sele and a Cartesian point.  It deliberately implements only cpptraj's
ordinary distance modes; NOE-specific options are not part of prowaps's API.
"""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Mapping, Sequence

import numpy as np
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
from .selections import validate_sele

def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise ValueError("name must be a non-empty output basename")
    if any(ch in name for ch in ("/", "\\", "\x00")) or any(ord(ch) < 32 for ch in name):
        raise ValueError("name must be a safe basename, not a path")
    return name


def _validate_seles_and_point(
    sele_list: Sequence[str] | None,
    sele: str | None,
    point: Sequence[float] | None,
) -> tuple[tuple[str, ...], tuple[float, float, float] | None]:
    if point is None:
        if sele is not None:
            raise ValueError("sele is only valid for distance() with point=")
        if sele_list is None or isinstance(sele_list, str):
            raise ValueError("distance() without point= requires sele_list with two selections")
        seles = tuple(sele_list)
        if any(not isinstance(item, str) or not item.strip() for item in seles):
            raise ValueError("sele_list must contain only non-empty sele strings")
        if len(seles) != 2:
            raise ValueError("distance() without point= requires exactly two selections in sele_list")
        return seles, None
    if sele_list is not None:
        raise ValueError("sele_list is invalid for distance() with point=; supply one sele")
    if not isinstance(sele, str) or not sele.strip():
        raise ValueError("distance() with point= requires one non-empty sele")
    if isinstance(point, (str, bytes)):
        raise ValueError("point must contain exactly three finite XYZ coordinates")
    try:
        coordinates = tuple(float(value) for value in point)
    except (TypeError, ValueError) as exc:
        raise ValueError("point must contain exactly three finite XYZ coordinates") from exc
    if len(coordinates) != 3 or not all(math.isfinite(value) for value in coordinates):
        raise ValueError("point must contain exactly three finite XYZ coordinates")
    return (sele,), coordinates  # type: ignore[return-value]


def _validate_references(
    references: Mapping[str, PathLike] | None,
    *,
    reference: bool,
    ref: str | Literal[False],
    refindex: int | Literal[False],
) -> tuple[list[tuple[str, Path]], str]:
    if not isinstance(reference, bool):
        raise TypeError("reference must be a bool")
    if ref is not False and (not isinstance(ref, str) or not ref):
        raise ValueError("ref must be a non-empty reference name or False")
    if isinstance(refindex, bool):
        if refindex:
            raise ValueError("refindex must be a non-negative integer or False")
    elif not isinstance(refindex, int) or refindex < 0:
        raise ValueError("refindex must be a non-negative integer or False")

    selectors = int(reference) + int(ref is not False) + int(not isinstance(refindex, bool))
    if references is None:
        if selectors:
            raise ValueError("reference, ref, and refindex require references={...}")
        return [], ""
    if not isinstance(references, Mapping) or not references:
        raise ValueError("references must be a non-empty ordered mapping of names to coordinate paths")
    if selectors != 1:
        raise ValueError("supply exactly one of reference=True, ref=..., or refindex=...")

    loaded: list[tuple[str, Path]] = []
    for reference_name, source in references.items():
        if (
            not isinstance(reference_name, str)
            or not reference_name
            or any(ch.isspace() for ch in reference_name)
            or any(ch in reference_name for ch in ("/", "\\", "\x00"))
        ):
            raise ValueError("reference names must be non-empty cpptraj-safe tokens")
        loaded.append((reference_name, resolve_path(source, kind="reference coordinates")))

    names = [name for name, _ in loaded]
    if ref is not False:
        if ref not in names:
            raise ValueError(f"ref={ref!r} is not one of the loaded references {names}")
        return loaded, f"ref {ref}"
    if not isinstance(refindex, bool):
        if refindex >= len(loaded):
            raise ValueError(f"refindex={refindex} is outside loaded reference indices 0..{len(loaded) - 1}")
        return loaded, f"refindex {refindex}"
    # cpptraj keeps the first loaded reference as its active distance reference.
    return loaded, "reference"


def _validate_flag(value: object, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a bool")
    return value


def distance(
    top: PathLike,
    traj: PathLike | Sequence[PathLike],
    *,
    sele_list: Sequence[str] | None = None,
    sele: str | None = None,
    name: str,
    point: Sequence[float] | None = None,
    references: Mapping[str, PathLike] | None = None,
    reference: bool = False,
    ref: str | Literal[False] = False,
    refindex: int | Literal[False] = False,
    out_dir: PathLike | None = None,
    geom: bool = True,
    noimage: bool = True,
    executor: Executor | None = None,
    graph_dir: PathLike | None = None,
    write_html: bool = False,
    write_png: bool = False,
    write_svg: bool = False,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Calculate an Ångström distance for every trajectory frame.

    ``sele_list`` selects two atom groups. With ``point=(x, y, z)``, ``sele``
    selects one group and ``sele_list`` is invalid. ``geom=True`` measures geometric centres; ``False``
    uses cpptraj's mass-weighted centres.  ``noimage=True`` disables periodic
    imaging.  Reference coordinates are loaded from an insertion-ordered
    ``references`` mapping and selected with exactly one of ``reference=True``
    (the active/first reference), ``ref=<name>``, or ``refindex=<zero-based
    index>``.  Reference and point modes are mutually exclusive.

    The returned DataFrame is cpptraj's table exactly as read. This raw layer
    does not rename columns, add time, convert units, or rewrite ``.dat``.
    """
    formats = raw_graph_formats(graph_dir, write_html, write_png, write_svg, overwrite)
    top_path = resolve_path(top, kind="topology")
    seles, coordinates = _validate_seles_and_point(sele_list, sele, point)
    seles = tuple(validate_sele(top_path, item, executor=executor) for item in seles)
    geom = _validate_flag(geom, field="geom")
    noimage = _validate_flag(noimage, field="noimage")
    if coordinates is not None and references is not None:
        raise ValueError("point= cannot be combined with reference coordinates")

    trajs = [traj] if isinstance(traj, (str, Path)) else list(traj)
    if not trajs:
        raise ValueError("distance() requires at least one trajectory")
    traj_paths = [resolve_path(item, kind="trajectory") for item in trajs]
    loaded_references, reference_selector = _validate_references(
        references, reference=reference, ref=ref, refindex=refindex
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
    target = (
        f"{seles[0]} point {' '.join(f'{value:g}' for value in coordinates)}"
        if coordinates is not None
        else " ".join(seles)
    )

    try:
        render_to_file(
            "distance.in",
            script_path,
            top=cpptraj_path(top_path, cwd=output_dir),
            trajin_lines="\n".join(f"trajin {cpptraj_path(path, cwd=output_dir)}" for path in traj_paths),
            reference_lines="\n".join(
                f"reference {cpptraj_path(path, cwd=output_dir)} 1 name {reference_name}"
                for reference_name, path in loaded_references
            ),
            distance_target=target,
            reference_selector=reference_selector,
            out=cpptraj_path(dat_path, cwd=output_dir),
            geom="geom" if geom else "",
            noimage="noimage" if noimage else "",
        )
        run_cpptraj(script_path, cwd=output_dir, executor=executor)

        result = pd.read_csv(dat_path, sep=r"\s+", engine="python")
        required = {"#Frame", "distance_calc"}
        if not required.issubset(result.columns):
            raise ValueError(
                f"cpptraj distance output must contain {sorted(required)}, got {list(result.columns)}"
            )
        frame = pd.to_numeric(result["#Frame"], errors="raise")
        values = pd.to_numeric(result["distance_calc"], errors="raise")
        if (
            result.empty
            or not np.isfinite(frame.to_numpy(dtype=float)).all()
            or not np.isfinite(values.to_numpy(dtype=float)).all()
        ):
            raise ValueError("cpptraj distance output must be non-empty and finite")
        write_raw_graphs(result, graph_dir, name, formats, overwrite, "distance_calc", "Distance (Å)")
        return result
    finally:
        if temporary is not None:
            temporary.cleanup()


__all__ = ["distance"]
