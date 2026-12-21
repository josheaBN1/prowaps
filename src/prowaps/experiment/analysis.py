"""Private orchestration for layout-aware analyses."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Mapping, Sequence
from urllib.parse import quote

import numpy as np
import pandas as pd

from ..core import (
    LayoutError,
    PathLike,
    ValidationExecutor,
    ensure_dir,
    frames_to_ns,
    resolve_path,
)
from ..cpptraj.dihedral import _daughter_seles, dihedral as dihedral_metric
from ..cpptraj.distance import (
    _validate_flag,
    _validate_seles_and_point,
    _validate_references,
    distance as distance_metric,
)
from ..cpptraj.selections import trajectory_frame_count, validate_sele
from .info import _system_info
from .selection import convert_sele
from ..cpptraj.rmsd import rmsd as rmsd_metric
from .log import current
from .sources import measurement, analysis_command
from .layout import Sim
from .simulation import _mdin_facts
from .subjects import AnalysisResults, Subjects

if TYPE_CHECKING:
    from .experiment import Experiment

log = logging.getLogger(__name__)

# POSIX basename-safe and useful cpptraj-sele punctuation. Everything else is
# percent encoded byte-for-byte, which is reversible and collision-free.
_FILENAME_SAFE = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-:@,+="


def _filename_token(value: object) -> str:
    # ':' is useful and valid in POSIX filenames, but Windows reserves it for
    # drive letters and alternate data streams.  Preserve the historical POSIX
    # names while encoding it on Windows so a valid cpptraj selection never
    # prevents its analysis artifact from being created.
    safe = _FILENAME_SAFE.replace(":", "") if os.name == "nt" else _FILENAME_SAFE
    return quote(str(value), safe=safe, encoding="utf-8", errors="strict")


def _validate_custom_name(name: str | None) -> str | None:
    if name is None:
        return None
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise ValueError("name must be a non-empty output basename")
    forbidden = {"/", "\\", "\x00"}
    if os.name == "nt":
        forbidden.update('<>:"|?*')
    if any(ch in forbidden for ch in name) or any(ord(ch) < 32 for ch in name):
        raise ValueError("name must be a safe basename, not a path")
    if os.name == "nt" and name[-1] in {".", " "}:
        raise ValueError("name must be a Windows-safe basename")
    return name


def _output_name(sim: Sim, generated: str, name: str | None, out_dir: Path) -> str:
    custom = _validate_custom_name(name)
    suffix = custom if custom is not None else generated
    basename = f"{sim.name}_{suffix}"
    try:
        limit = os.pathconf(out_dir if out_dir.exists() else out_dir.parent, "PC_NAME_MAX")
    except (AttributeError, OSError, ValueError):
        limit = 255
    longest = max(len(f"{basename}.dat".encode()), len(f"{basename}.in".encode()))
    if longest > limit:
        if custom is None:
            raise ValueError(
                f"generated analysis filename is {longest} bytes, exceeding the filesystem "
                f"limit of {limit}; pass an explicit shorter name="
            )
        raise ValueError(f"name={name!r} produces a filename longer than the {limit}-byte limit")
    return basename


def _ref_token(ref_structure: PathLike | str) -> str:
    if ref_structure == "self":
        return "self"
    # Explicit references are identified by their complete filename stem,
    # rather than collapsing to an ambiguous generic token such as ``sys``.
    return _filename_token(Path(ref_structure).expanduser().stem)


def _sampling(sim: Sim, fallback: float) -> float:
    value = _mdin_facts(sim.dir / "prod.in").get("ns_per_frame") or fallback
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise LayoutError(f"{sim.key}: cannot determine a positive trajectory sampling interval")
    return float(value)


def _raw_column(frame: pd.DataFrame, *names: str) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise ValueError(f"cpptraj output must contain one of {list(names)}, got {list(frame.columns)}")


def _persist_table(
    raw: pd.DataFrame,
    dat: Path,
    *,
    value_sources: Sequence[str],
    value_heading: str,
    ns_per_frame: float,
    radians: bool = False,
) -> pd.DataFrame:
    """Standardise, persist as TSV, and return exactly what was persisted."""
    frame_col = _raw_column(raw, "#Frame", "Frame")
    value_col = _raw_column(raw, *value_sources)
    frames = pd.to_numeric(raw[frame_col], errors="raise")
    values = pd.to_numeric(raw[value_col], errors="raise")
    if raw.empty or not np.isfinite(frames.to_numpy(dtype=float)).all():
        raise ValueError("cpptraj analysis output must be non-empty with finite frame values")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("cpptraj analysis output contains non-finite values")
    if radians:
        values = np.deg2rad(values)
    table = pd.DataFrame(
        {
            "Frame": frames,
            "Time (ns)": frames_to_ns(frames, ns_per_frame),
            value_heading: values,
        }
    )
    table.to_csv(dat, sep="\t", index=False)
    persisted = pd.read_csv(dat, sep="\t")
    persisted.attrs["dat_path"] = dat
    persisted.attrs["script_path"] = dat.with_suffix(".in")
    return persisted


@dataclass(frozen=True)
class _AnalysisJob:
    sim: Sim
    out_dir: Path
    out_name: str
    trajectories: tuple[Path, ...]
    sampling: float


class ExperimentAnalysis:
    """Own subject selection, output naming, sampling, and persistence."""

    def __init__(self, experiment: "Experiment"):
        self.experiment = experiment

    def select(
        self,
        subjects: Subjects,
        *,
        require_trajectories: bool = True,
    ) -> list[Sim]:
        return current.get().selected

    def _selection_info(self, sim):
        info = _system_info(self.experiment._system_of(sim))
        dropped = set(current.get().sources[sim.key].get("dropped", ()))
        if dropped:
            from dataclasses import replace

            info = replace(
                info,
                opdb_reslist=[
                    x for j, x in enumerate(info.opdb_reslist) if j not in dropped
                ],
            )
        return info

    def _job(
        self,
        sim: Sim,
        *,
        kind: str,
        generated: str,
        name: str | None,
    ) -> _AnalysisJob:
        system = self.experiment._system_of(sim)
        system.require_built()
        trajectories = tuple(sim.analysis_trajectories)
        if not trajectories or any(not path.is_file() for path in trajectories):
            raise LayoutError(f"{sim.key}: analysis trajectories are missing")
        ctx = current.get()
        source = ctx.sources[sim.key]
        out_dir = (
            sim.dir / "analysis" if source["kind"] == "concat" else system.analysis_dir
        ) / kind
        out_name = _output_name(sim, generated, name, out_dir)
        if any(
            (out_dir / f"{out_name}{suffix}").exists() for suffix in (".dat", ".in")
        ):
            out_name += "_" + ctx.id
        if any(
            (out_dir / f"{out_name}{suffix}").exists() for suffix in (".dat", ".in")
        ):
            raise FileExistsError(out_name)
        writable_parent = next(
            parent
            for parent in (out_dir, system.analysis_dir, system.dir)
            if parent.exists()
        )
        if not os.access(writable_parent, os.W_OK):
            raise PermissionError(
                f"analysis output directory is not writable: {writable_parent}"
            )
        for suffix in (".dat", ".in"):
            target = out_dir / f"{out_name}{suffix}"
            if target.exists() and not os.access(target, os.W_OK):
                raise PermissionError(f"analysis output is not writable: {target}")
        return _AnalysisJob(
            sim=sim,
            out_dir=out_dir,
            out_name=out_name,
            trajectories=trajectories,
            sampling=source["dt"] or 1.0,
        )

    def _shape_results(
        self,
        subjects: Subjects,
        items: list[tuple[Sim, pd.DataFrame]],
    ) -> AnalysisResults[pd.DataFrame]:
        """Collapse an implicit one-simulation Experiment to its data table."""
        if any("/" not in sim.key for sim,_ in items):
            return items[0][1] if len(items)==1 else {sim.key:t for sim,t in items}
        all_simulations = self.experiment.subjects.simulations(
            require_trajectories=False,
        )
        if subjects is None and len(all_simulations) == len(items) == 1:
            return items[0][1]
        return self.experiment.subjects.shape_results(subjects, items)

    @staticmethod
    def _annotate_converted_sele(
        script: Path,
        original: str | Sequence[str],
        converted: str | Sequence[str],
    ) -> None:
        """Keep original-PDB selection provenance beside its cpptraj command."""
        original_values = (original,) if isinstance(original, str) else tuple(original)
        converted_values = (converted,) if isinstance(converted, str) else tuple(converted)
        if original_values == converted_values:
            return
        displayed = repr(original) if isinstance(original, str) else repr(list(original))
        comment = (
            "# selection converted from original-PDB numbering "
            f"{displayed} to cpptraj 1-indexed numbering"
        )
        lines = script.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.startswith(("rms ", "distance ", "dihedral ")):
                lines.insert(index, comment)
                break
        else:  # pragma: no cover - every analysis template has one calculation line
            lines.append(comment)
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _preflight_jobs(
        selected: Sequence[Sim],
        prepare: Callable[[Sim], _AnalysisJob],
    ) -> list[_AnalysisJob]:
        """Validate every selected Simulation and aggregate path-aware errors."""
        jobs: list[_AnalysisJob] = []
        errors: list[str] = []
        for sim in selected:
            try:
                jobs.append(prepare(sim))
            except (LayoutError, OSError, TypeError, ValueError) as error:
                errors.append(f"{sim.key}: {error}")
        if errors:
            raise ValueError("analysis preflight failed: " + "; ".join(errors))
        return jobs

    def rmsd(
        self,
        *,
        sele: str,
        ref_structure: PathLike | Literal["self"],
        ref_frame: int,
        name: str | None,
        subjects: Subjects,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        from ..plot.export import requested_formats

        formats = requested_formats(write_html, write_png, write_svg)
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a bool")
        selected = self.select(subjects)
        executor = ValidationExecutor(self.experiment.executor)
        if isinstance(ref_frame, bool) or not isinstance(ref_frame, int) or ref_frame < 1:
            raise ValueError("ref_frame must be a positive 1-based integer")
        explicit_reference = (
            None
            if ref_structure == "self"
            else resolve_path(ref_structure, kind="reference")
        )

        converted: dict[Sim, str] = {}

        def prepare(sim: Sim) -> _AnalysisJob:
            converted[sim] = convert_sele(sele, self._selection_info(sim))
            validate_sele(sim.topology, converted[sim], executor=executor)
            reference_path = (
                sim.analysis_trajectories[0]
                if explicit_reference is None
                else explicit_reference
            )
            frames = trajectory_frame_count(
                sim.topology,
                reference_path,
                executor=executor,
            )
            if ref_frame > frames:
                raise ValueError(
                    f"ref_frame={ref_frame} is outside available reference "
                    f"frames 1..{frames}"
                )
            generated = f"{_filename_token(sele)}_{_ref_token(ref_structure)}{ref_frame}"
            return self._job(sim, kind="rmsd", generated=generated, name=name)

        jobs = self._preflight_jobs(selected, prepare)

        items: list[tuple[Sim, pd.DataFrame]] = []
        for job in jobs:
            job = self._stage(job)
            raw = rmsd_metric(
                job.sim.topology,
                job.trajectories,
                sele=converted[job.sim],
                ref_structure=ref_structure,
                ref_frame=ref_frame,
                name=job.out_name,
                out_dir=job.out_dir,
                executor=executor,
            )
            self._annotate_converted_sele(
                job.out_dir / f"{job.out_name}.in",
                sele,
                converted[job.sim],
            )
            result = _persist_table(
                raw,
                job.out_dir / f"{job.out_name}.dat",
                value_sources=("rmsd_calc",),
                value_heading="RMSD (A)",
                ns_per_frame=job.sampling,
            )
            result.attrs["sele"] = sele
            items.append((job.sim, result))
            self._record(job.sim, "rmsd", job.out_name, result)
        self._write_graphs('rmsd', jobs, items, formats, overwrite)
        return self._shape_results(subjects, items)

    def distance(
        self,
        *,
        sele_list: Sequence[str] | None,
        sele: str | None,
        point: Sequence[float] | None,
        references: Mapping[str, PathLike] | None,
        reference: bool,
        ref: str | Literal[False],
        refindex: int | bool,
        name: str | None,
        geom: bool,
        noimage: bool,
        subjects: Subjects,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        from ..plot.export import requested_formats

        formats = requested_formats(write_html, write_png, write_svg)
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a bool")
        seles, coordinates = _validate_seles_and_point(sele_list, sele, point)
        _validate_flag(geom, field="geom")
        _validate_flag(noimage, field="noimage")
        _validate_references(
            references,
            reference=reference,
            ref=ref,
            refindex=refindex,
        )
        if coordinates is not None and references is not None:
            raise ValueError("point= cannot be combined with reference coordinates")
        selected = self.select(subjects)
        executor = ValidationExecutor(self.experiment.executor)

        converted: dict[Sim, tuple[str, ...]] = {}

        def prepare(sim: Sim) -> _AnalysisJob:
            converted[sim] = tuple(
                convert_sele(item, self._selection_info(sim))
                for item in seles
            )
            for selected_sele in converted[sim]:
                validate_sele(sim.topology, selected_sele, executor=executor)
            target = list(seles) if coordinates is None else [
                seles[0], "point", *(f"{value:g}" for value in coordinates)
            ]
            tokens = ["-".join(_filename_token(item) for item in target)]
            if references:
                tokens.append(
                    "refs-" + "-".join(
                        f"{_filename_token(reference_name)}-{_filename_token(Path(source).name)}"
                        for reference_name, source in references.items()
                    )
                )
            if reference:
                tokens.append("reference")
            elif ref is not False:
                tokens.append(f"ref-{_filename_token(ref)}")
            elif refindex is not False:
                tokens.append(f"refindex-{refindex}")
            tokens.extend(("geom" if geom else "mass", "noimage" if noimage else "image"))
            return self._job(
                sim,
                kind="distance",
                generated="_".join(tokens),
                name=name,
            )

        jobs = self._preflight_jobs(selected, prepare)

        items: list[tuple[Sim, pd.DataFrame]] = []
        for job in jobs:
            job = self._stage(job)
            raw = distance_metric(
                job.sim.topology,
                job.trajectories,
                sele_list=converted[job.sim] if coordinates is None else None,
                sele=converted[job.sim][0] if coordinates is not None else None,
                name=job.out_name,
                point=coordinates,
                references=references,
                reference=reference,
                ref=ref,
                refindex=refindex,
                out_dir=job.out_dir,
                geom=geom,
                noimage=noimage,
                executor=executor,
            )
            self._annotate_converted_sele(
                job.out_dir / f"{job.out_name}.in",
                seles,
                converted[job.sim],
            )
            result = _persist_table(
                raw,
                job.out_dir / f"{job.out_name}.dat",
                value_sources=("distance_calc",),
                value_heading="Distance (A)",
                ns_per_frame=job.sampling,
            )
            if coordinates is None:
                result.attrs["sele_list"] = tuple(seles)
            else:
                result.attrs["sele"] = seles[0]
            items.append((job.sim, result))
            self._record(job.sim, "distance", job.out_name, result)
        self._write_graphs('distance', jobs, items, formats, overwrite)
        return self._shape_results(subjects, items)

    def dihedral(
        self,
        *,
        sele_list: Sequence[str],
        name: str | None,
        range360: bool,
        angle_type: Literal["degrees", "radians"],
        subjects: Subjects,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._dihedral_common(
            metric=dihedral_metric,
            kind="dihedral",
            sele_list=sele_list,
            sele=None,
            name=name,
            range360=range360,
            angle_type=angle_type,
            subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    @analysis_command
    def daughter_dihedral(
        self,
        *,
        metric: Callable[..., pd.DataFrame],
        kind: str,
        sele: str,
        name: str | None,
        range360: bool,
        angle_type: Literal["degrees", "radians"],
        subjects: Subjects,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        return self._dihedral_common(
            metric=metric,
            kind=kind,
            sele_list=None,
            sele=sele,
            name=name,
            range360=range360,
            angle_type=angle_type,
            subjects=subjects,
            write_html=write_html, write_png=write_png, write_svg=write_svg, overwrite=overwrite,
        )

    def _dihedral_common(
        self,
        *,
        metric: Callable[..., pd.DataFrame],
        kind: str,
        sele_list: Sequence[str] | None,
        sele: str | None,
        name: str | None,
        range360: bool,
        angle_type: Literal["degrees", "radians"],
        subjects: Subjects,
        write_html: bool = False,
        write_png: bool = False,
        write_svg: bool = False,
        overwrite: bool = False,
    ) -> AnalysisResults[pd.DataFrame]:
        from ..plot.export import requested_formats

        formats = requested_formats(write_html, write_png, write_svg)
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a bool")
        if angle_type not in ("degrees", "radians"):
            raise ValueError("angle_type must be 'degrees' or 'radians'")
        if not isinstance(range360, bool):
            raise TypeError("range360 must be a bool")
        if sele is None:
            if sele_list is None or isinstance(sele_list, str) or len(sele_list) != 4:
                raise ValueError("dihedral() requires exactly four selections in sele_list")
            seles = tuple(sele_list)
            if any(not isinstance(item, str) or not item.strip() for item in seles):
                raise ValueError("sele_list must contain only non-empty sele strings")
        else:
            seles = ()
        selected = self.select(subjects)
        executor = ValidationExecutor(self.experiment.executor)

        converted: dict[Sim, tuple[str, ...] | str] = {}

        def prepare(sim: Sim) -> _AnalysisJob:
            if sele is None:
                converted[sim] = tuple(
                    convert_sele(item, self._selection_info(sim))
                    for item in seles
                )
                for selected_sele in converted[sim]:
                    validate_sele(
                        sim.topology,
                        selected_sele,
                        executor=executor,
                    )
            else:
                converted[sim] = convert_sele(sele, self._selection_info(sim))
                _daughter_seles(
                    sim.topology,
                    converted[sim],
                    "chi" if kind == "pchi" else kind,
                    executor=executor,
                )
            identity = (
                "-".join(_filename_token(selected_sele) for selected_sele in seles)
                if sele is None else _filename_token(sele)
            )
            generated = "_".join((identity, "range360" if range360 else "signed", angle_type))
            return self._job(sim, kind=kind, generated=generated, name=name)

        jobs = self._preflight_jobs(selected, prepare)

        items: list[tuple[Sim, pd.DataFrame]] = []
        for job in jobs:
            job = self._stage(job)
            common = {
                "top": job.sim.topology,
                "traj": job.trajectories,
                "out_dir": job.out_dir,
                "name": job.out_name,
                "range360": range360,
                "executor": executor,
            }
            raw = metric(**common, sele_list=converted[job.sim]) if sele is None else metric(
                sele=converted[job.sim], **common
            )
            self._annotate_converted_sele(
                job.out_dir / f"{job.out_name}.in",
                seles if sele is None else sele,
                converted[job.sim],
            )
            result = _persist_table(
                raw,
                job.out_dir / f"{job.out_name}.dat",
                value_sources=("dihedral_calc",),
                value_heading=f"Dihedral ({angle_type})",
                ns_per_frame=job.sampling,
                radians=angle_type == "radians",
            )
            result.attrs["angle_type"] = angle_type
            if sele is None:
                result.attrs["sele_list"] = tuple(seles)
            else:
                result.attrs["sele"] = sele
            items.append((job.sim, result))
            self._record(job.sim, kind, job.out_name, result)
        self._write_graphs(kind, jobs, items, formats, overwrite)
        return self._shape_results(subjects, items)

    @staticmethod
    def _stage(job):
        from dataclasses import replace

        ensure_dir(job.out_dir.parent)
        stage = current.get().pending.enter_context(
            TemporaryDirectory(prefix=".pending-", dir=job.out_dir.parent)
        )
        return replace(job, out_dir=Path(stage))

    def _write_graphs(self, kind, jobs, items, formats, overwrite) -> None:
        if not formats:
            return
        from ..plot.catalogue import axis_label
        from ..plot.export import write_analysis_graphs

        first_job = jobs[0]
        name = first_job.out_name.removeprefix(f"{first_job.sim.name}_")
        column = items[0][1].columns[-1]
        if len({"Time (ns)" in table for _, table in items}) != 1:
            log.warning(
                "Separate time and frame series before exporting a shared graph"
            )
            return
        name = current.get().entry["arguments"].get("name") or name
        written = write_analysis_graphs(
            [(sim.key, table) for sim, table in items],
            directory=self.experiment.layout.root / "graphs" / kind,
            name=name,
            formats=formats,
            overwrite=overwrite,
            x_column="Time (ns)" if "Time (ns)" in items[0][1] else "Frame",
            y_column=column,
            y_label=axis_label(kind, column),
        )

        if written:
            self.experiment.log.record(
                "analysis_plot",
                f"Exported {name}",
                formats=formats,
                name=name,
                kind=kind,
                outputs=[
                    p.relative_to(self.experiment.layout.root).as_posix()
                    for p in written
                ],
            )

    def _record(self, sim: Sim, kind: str, out_name: str, table: pd.DataFrame) -> None:
        ctx = current.get()
        rows = len(table)
        root = self.experiment.layout.root
        source = ctx.sources[sim.key]
        dat = table.attrs["dat_path"]
        if source["dt"] is None:
            table.drop(columns=["Time (ns)"], inplace=True)
            table.to_csv(dat, sep="\t", index=False)
        elif source.get("offset"):
            table["Time (ns)"] += source["offset"]
            table.to_csv(dat, sep="\t", index=False)
            table["Time (ns)"] = pd.read_csv(dat, sep="\t")["Time (ns)"]
        directory = ensure_dir(dat.parent.parent / kind)
        script = dat.with_suffix(".in")
        rendered = script.read_text(encoding="utf8").replace(
            dat.parent.as_posix() + "/", directory.as_posix() + "/"
        )
        script.write_text(rendered, encoding="utf8")
        final = directory / dat.name
        if final.exists() or final.with_suffix(".in").exists():
            raise FileExistsError(final)
        script.rename(final.with_suffix(".in"))
        dat.rename(final)
        dat = final
        table.attrs.update(dat_path=dat, script_path=dat.with_suffix(".in"))
        table.attrs.update(
            analysis_id=ctx.id,
            subject=sim.key,
            experiment_root=root,
            measurement=measurement(table),
            frame_only=source["dt"] is None,
        )
        self.experiment.log.record(
            "analysis",
            f"{sim.key}: {kind} -> {out_name}.dat ({rows} rows)",
            system=sim.system,
            simulation=sim.name,
            phase="analysis",
            analysis=kind,
            subject=sim.key,
            source=source,
            columns=list(table.columns),
            dat=dat.relative_to(root).as_posix(),
            measurement=table.attrs["measurement"],
            selection=table.attrs.get("sele_list", table.attrs.get("sele")),
            rows=rows,
        )
