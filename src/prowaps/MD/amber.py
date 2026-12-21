"""Agnostic Amber wrappers: build a system, run one MD stage.

Like the metrics layer, these functions take explicit paths, write only into a
directory you name, and raise on failure. They know nothing about replicate
naming or experiment layout.

``run_md`` is deliberately the *single* MD entry point. Minimisation,
heating, production and extension are all "run an Amber engine with an mdin
against a coordinate file", differing only in inputs. Collapsing them into one
function is what makes extension a two-line operation rather than a
copy-pasted branch.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core import (
    Executor,
    LocalExecutor,
    PathLike,
    ensure_dir,
    render_to_file,
    resolve_path,
)
from ..pdbtools import ResidueLibrary, TRDY_SUFFIX, load_libraries
from ._tleap import TleapConfig, _quote, library_load_commands

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SystemFiles:
    """Output of :func:`build_system`."""

    topology: Path
    coordinates: Path
    pdb: Path


@dataclass(frozen=True)
class StageResult:
    """Output of :func:`run_md`."""

    name: str
    trajectory: Path | None
    restart: Path
    mdout: Path
    mdin: Path


def build_system(
    pdb: PathLike,
    out_dir: PathLike,
    *,
    out_prefix: str = "system",
    ff: str = "ff14SB",
    solvent_ff: str = "tip3p",
    solvent_coords: str = "model-paired",
    solvent_geometry: Sequence[object] = ("Oct", 10.0),
    ion_frcmod: str | None = None,
    ion1: str = "Na+",
    ion2: str = "Cl-",
    library: ResidueLibrary | None = None,
    extra_lib_dirs: Iterable[PathLike] = (),
    experiment_dir: PathLike | None = None,
    executor: Executor | None = None,
    _config: TleapConfig | None = None,
) -> SystemFiles:
    """Run tleap to solvate/neutralise ``pdb`` into a prmtop + inpcrd.

    Every file this writes -- the rendered script, tleap's own log, and the
    three output files -- is named from ``out_prefix``, not a fixed name.
    That is what makes it safe to call more than once into the *same*
    ``out_dir`` for different systems (different ``out_prefix`` values):
    nothing from one call is silently overwritten by the next.
    :func:`tleap` (this module) relies on exactly that to stay agnostic --
    it writes flat into one directory, never a subdirectory per system.

    :param solvent_geometry: ``("Oct"|"Box", buffer[, closeness])``.
    :raises ExternalToolError: if tleap fails or leaves no prmtop behind.
    """
    executor = executor or LocalExecutor()
    pdb = resolve_path(pdb, kind="input pdb")
    out_dir = ensure_dir(out_dir)

    config = _config or TleapConfig.create(
        ff=ff,
        solvent_ff=solvent_ff,
        solvent_coords=solvent_coords,
        solvent_geometry=solvent_geometry,
        ion_frcmod=ion_frcmod,
        ion1=ion1,
        ion2=ion2,
    )
    resolved_library = library or load_libraries(
        extra_lib_dirs, experiment_dir=experiment_dir
    )

    script = render_to_file(
        "tleap.in",
        out_dir / f"{out_prefix}.tleap.in",
        ff=config.ff,
        solvent_ff=config.solvent_ff,
        ion_parameter_command=config.ion_parameter_command,
        library_commands=library_load_commands(pdb, resolved_library),
        pdb=_quote(pdb),
        solvation_command=config.solvation_command,
        ion1=config.ion1,
        ion2=config.ion2,
        out_prefix=out_prefix,
        pdb_out=f"{out_prefix}.pdb",
    )

    executor.run(["tleap", "-f", script], cwd=out_dir)

    # tleap always names its own log "leap.log" in the cwd it ran in,
    # regardless of out_prefix -- not something a template placeholder can
    # control. Move it out of the way immediately so a second build sharing
    # this out_dir does not silently overwrite the first system's log.
    fixed_log = out_dir / "leap.log"
    log_path = out_dir / f"{out_prefix}.leap.log"
    if fixed_log.exists():
        fixed_log.replace(log_path)

    files = SystemFiles(
        topology=out_dir / f"{out_prefix}.prmtop",
        coordinates=out_dir / f"{out_prefix}.inpcrd",
        pdb=out_dir / f"{out_prefix}.pdb",
    )
    # tleap happily exits 0 having produced nothing useful. Verify.
    for f in (files.topology, files.coordinates, files.pdb):
        if not f.exists():
            raise FileNotFoundError(
                f"tleap exited cleanly but did not produce {f}. See {log_path}"
            )
    return files


def tleap(
    pdb_source: PathLike,
    out_dir: PathLike | None = None,
    *,
    out_prefix: str | None = None,
    ff: str = "ff14SB",
    solvent_ff: str = "tip3p",
    solvent_coords: str = "model-paired",
    solvent_geometry: Sequence[object] = ("Oct", 10.0),
    ion_frcmod: str | None = None,
    ion1: str = "Na+",
    ion2: str = "Cl-",
    library: ResidueLibrary | None = None,
    extra_lib_dirs: Iterable[PathLike] = (),
    executor: Executor | None = None,
) -> SystemFiles | dict[str, SystemFiles]:
    """:func:`build_system`, with ``pdb_check``/``prep_pdb4tleap``'s own
    file-or-directory handling.

    Deliberately agnostic like those two: this writes files, never a
    directory of its own beyond ``out_dir`` itself. There is no
    subdirectory per system for a directory of PDBs -- that is a layout
    decision, and layout decisions belong to the high-level
    :class:`~prowaps.experiment.Experiment`, not to this bare door. Multiple
    systems written into one shared ``out_dir`` do not collide, because
    every file :func:`build_system` writes is named from ``out_prefix``
    (see its own docstring), and this defaults ``out_prefix`` to each PDB's
    own stem for exactly that reason.

    :param pdb_source: A single ``.pdb``, or a directory of them.
    :param out_dir: Where the built files go, flat, one set per input.
        Defaults to beside each input -- the same default
        :func:`~prowaps.pdbtools.prep_pdb4tleap` uses.
    :param out_prefix: Override the per-file name. Only sensible for a
        single ``pdb_source``, or when every input already lands in its own
        ``out_dir`` --
        passed unchanged to every system in a directory otherwise, so a
        shared value there is a real collision waiting to happen.
    :returns: One :class:`SystemFiles` for a single PDB; ``{stem:
        SystemFiles}`` for a directory, in sorted order.
    """
    src = Path(pdb_source).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"pdb source does not exist: {src}")
    config = TleapConfig.create(
        ff=ff,
        solvent_ff=solvent_ff,
        solvent_coords=solvent_coords,
        solvent_geometry=solvent_geometry,
        ion_frcmod=ion_frcmod,
        ion1=ion1,
        ion2=ion2,
    )
    resolved_library = library or load_libraries(extra_lib_dirs)
    build_kw = dict(
        library=resolved_library,
        executor=executor,
        _config=config,
    )

    def prepared(path: Path) -> Path:
        if path.stem.endswith(TRDY_SUFFIX):
            return path
        candidate = path.with_name(f"{path.stem}{TRDY_SUFFIX}.pdb")
        return candidate if candidate.is_file() else path

    if src.is_dir():
        all_pdbs = sorted(p for p in src.glob("*.pdb") if p.is_file())
        originals = [p for p in all_pdbs if not p.stem.endswith(TRDY_SUFFIX)]
        pdbs = [prepared(p) for p in originals]
        if not originals:
            pdbs = all_pdbs
        if not pdbs:
            raise FileNotFoundError(f"no .pdb files in {src}")
        return {
            pdb.stem.removesuffix(TRDY_SUFFIX): build_system(
                pdb,
                out_dir if out_dir is not None else pdb.parent,
                out_prefix=(
                    out_prefix if out_prefix is not None
                    else pdb.stem.removesuffix(TRDY_SUFFIX)
                ),
                **build_kw,
            )
            for pdb in pdbs
        }

    pdb = prepared(resolve_path(src, kind="input pdb"))
    return build_system(
        pdb,
        out_dir if out_dir is not None else pdb.parent,
        out_prefix=(out_prefix if out_prefix is not None else pdb.stem.removesuffix(TRDY_SUFFIX)),
        **build_kw,
    )


def run_md(
    *,
    name: str,
    top: PathLike,
    coords: PathLike,
    out_dir: PathLike,
    mdin_template: str | None = None,
    mdin_fields: dict | None = None,
    mdin_text: str | None = None,
    engine: str = "pmemd.cuda",
    produces_trajectory: bool = True,
    ref: PathLike | None = None,
    executor: Executor | None = None,
) -> StageResult:
    """Run one Amber MD stage.

    :param name: Stage basename, e.g. ``"min"``, ``"heat"``, ``"prod"``, ``"ext1"``.
    :param coords: Input coordinates (``.inpcrd`` or a ``.rst7`` restart).
    :param mdin_template: Packaged template name, e.g. ``"prod.in"``.
    :param mdin_fields: Placeholder values for that template.
    :param engine: ``pmemd.cuda``, ``pmemd.MPI``, ``sander``...
    :raises ExternalToolError: if the engine fails.
    """
    executor = executor or LocalExecutor()
    top = resolve_path(top, kind="topology")
    coords = resolve_path(coords, kind="coordinates")
    out_dir = ensure_dir(out_dir)

    if (mdin_template is None) == (mdin_text is None):
        raise ValueError("pass exactly one of mdin_template= or mdin_text=")
    mdin = out_dir / f"{name}.in"
    if mdin_text is not None:
        mdin.write_text(mdin_text, encoding="utf-8")
    else:
        mdin = render_to_file(mdin_template, mdin, **(mdin_fields or {}))
    _validate_mdin_engine(engine, mdin.read_text(encoding="utf-8"))

    mdout = out_dir / f"{name}.out"
    restart = out_dir / f"{name}.rst7"
    traj = out_dir / f"{name}.nc" if produces_trajectory else None

    argv: list[PathLike] = [
        engine, "-O",
        "-i", mdin,
        "-p", top,
        "-c", coords,
        "-o", mdout,
        "-r", restart,
    ]
    if traj is not None:
        argv += ["-x", traj]
    if ref is not None:
        argv += ["-ref", resolve_path(ref, kind="reference coords")]

    try:
        executor.run(argv, cwd=out_dir)
    except BaseException:
        _quarantine_outputs(name, mdout, restart, traj)
        raise

    if not restart.exists():
        _quarantine_outputs(name, mdout, restart, traj)
        raise FileNotFoundError(f"{engine} produced no restart file {restart}; see {mdout}")

    return StageResult(name=name, trajectory=traj, restart=restart, mdout=mdout, mdin=mdin)


def _validate_mdin_engine(engine: str, text: str) -> None:
    """Check explicit incompatibilities in Amber26.pdf, sections 24.2 and 24.3."""
    from .namelist import read_mdin

    executable = Path(engine).name.lower()
    if not executable.startswith(("pmemd", "sander")):
        return
    try:
        _, values, _ = read_mdin(text)
    except ValueError:
        # Programmatic templates can contain additional AMBER input blocks.
        # The selected AMBER executable validates those templates.
        return
    if executable.startswith("pmemd"):
        if values.get("ntmin", 1) > 2:
            raise ValueError("This minimization method requires sander (Amber26 section 24.2)")
        if values.get("igb") == 10:
            raise ValueError("Poisson-Boltzmann is unsupported by pmemd (Amber26 section 24.2)")
    if values.get("midpoint") == 1 and executable not in {"pmemd.mpi", "pmemd.mpi.exe"}:
        raise ValueError("Midpoint domain decomposition requires pmemd.MPI (Amber26 section 23.7.1)")
    if any(key in values for key in ("es_cutoff", "vdw_cutoff")):
        if not executable.startswith("pmemd") or "cuda" in executable or "hip" in executable:
            raise ValueError("Separate direct cutoffs require CPU pmemd (Amber26 section 24.3)")
        if "cut" in values:
            raise ValueError("Use either cut or the separate es_cutoff and vdw_cutoff values")


def _quarantine_outputs(name: str, mdout: Path, restart: Path, traj: Path | None) -> None:
    """Keep failed output for inspection without presenting it as completed work."""
    token = time.time_ns()
    for path in (mdout, restart, traj):
        if path is not None and path.exists():
            path.replace(path.with_name(f"{name}.partial.{token}{path.suffix}"))
