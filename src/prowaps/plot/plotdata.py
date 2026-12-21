"""The ``.plotdata`` archive: everything needed to rebuild a figure exactly.

A ``.plotdata`` is a zip holding

* ``manifest.json`` -- schema and library versions, and a SHA-256 per part.
* ``figure.json``  -- the whole specification (below).
* ``arrays/*.npy`` -- every plotted array, float64, exact.

Why a container rather than one JSON file: ``.npy`` round-trips float64
bit-for-bit, where JSON text does not unless every number is written at full
precision, and it is roughly thirty times smaller. Neither needs a new
dependency -- numpy is already required and ``zipfile`` is stdlib. For reading
the numbers by hand there is a separate ``<name>.data.tsv`` written alongside
(:func:`write_data_tsv`); this file is for the machine.

``figure.json`` stores **both the intent and the resolved result**, on purpose:

* the layout tree, entries, series and palette -- so :func:`open_for_edit` can
  rehydrate the editable model;
* the derived grid and the fully-resolved trace list, with literal hex
  colours, fills, legend flags and order -- so :func:`load_plotdata` replays
  what was drawn instead of recomputing it.

That redundancy is what lets the promise be kept: a later change to the
shading maths, the palette's contents or the grouping rules cannot alter a
figure saved today. ``load_plotdata(..., verify=True)` re-derives and asserts
equality, turning "the model and the renderer drifted apart" into a test
failure rather than a silently different picture.

The one bound worth stating plainly: "exactly" covers the data and every
styling value prowaps decides. It does not cover plotly's own rendering
changing between versions, so the writer's plotly version is recorded and a
mismatch warns on load.

Arrays are stored **post-stride**, and every series is stored -- including
group members that a ``min/max/mean`` representation never draws directly. So
a ``.plotdata`` still regenerates after every ``.nc`` and ``.dat`` it came
from has been deleted; the source paths in it are provenance, not a
dependency.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from dataclasses import asdict, fields
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..core import PathLike, PlotError
from . import grid as G
from .figure import ResolvedTrace, build_figure, resolve
from .pairing import Pairing, SeriesPair
from .model import (
    Variable,
    GROUP_REPRS,
    ColourSlot,
    Entry,
    GroupEntry,
    Legend,
    LineStyle,
    NcRef,
    PlotSpec,
    Series,
    SeriesEntry,
    SourceRef,
    StrideSpec,
    Subplot,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2
SUFFIX = ".plotdata"

_MANIFEST = "manifest.json"
_FIGURE = "figure.json"


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------
def save_plotdata(
    spec: PlotSpec,
    path: PathLike,
    traces: Sequence[ResolvedTrace] | None = None,
) -> Path:
    """Write ``spec`` (and the traces it resolves to) to a ``.plotdata``."""
    traces = list(traces) if traces is not None else resolve(spec)
    path = Path(path)
    if path.suffix != SUFFIX:
        path = path.with_suffix(SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)

    arrays = _collect_arrays(spec, traces)
    figure_doc = _figure_json(spec, traces)
    figure_bytes = json.dumps(figure_doc, indent=2).encode("utf-8")

    parts: dict[str, bytes] = {_FIGURE: figure_bytes}
    for key, array in arrays.items():
        buf = io.BytesIO()
        np.save(buf, np.asarray(array, dtype=float), allow_pickle=False)
        parts[f"arrays/{key}.npy"] = buf.getvalue()

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "writer": _writer_versions(),
        "reproducible_without_sources": True,
        "parts": {name: hashlib.sha256(blob).hexdigest() for name, blob in parts.items()},
    }

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(_MANIFEST, json.dumps(manifest, indent=2))
        for name, blob in parts.items():
            z.writestr(name, blob)
    return path


def _writer_versions() -> dict[str, str]:
    out = {"numpy": np.__version__}
    try:
        import plotly

        out["plotly"] = plotly.__version__
    except ImportError:  # pragma: no cover
        pass
    try:
        from .. import __version__ as prowaps_version

        out["prowaps"] = prowaps_version
    except ImportError:  # pragma: no cover
        out["prowaps"] = "unknown"
    return out


def _collect_arrays(spec: PlotSpec, traces: Sequence[ResolvedTrace]) -> dict[str, np.ndarray]:
    """Every array worth keeping: all series, plus every derived trace.

    All of ``spec.series``, not just what is drawn -- a ``min/max/mean`` group
    plots three derived lines and none of its members, and dropping the
    members would make the archive unable to re-open in any other
    representation.
    """
    arrays: dict[str, np.ndarray] = {}
    for series in spec.series.values():
        arrays[f"{series.id}/x"] = series.x
        arrays[f"{series.id}/y"] = series.y
    for trace in traces:
        arrays.setdefault(f"{trace.data_key}/x", trace.x)
        arrays.setdefault(f"{trace.data_key}/y", trace.y)
        if trace.third is not None:
            arrays[f"{trace.data_key}/third"] = trace.third
    return arrays


def _figure_json(spec: PlotSpec, traces: Sequence[ResolvedTrace]) -> dict[str, Any]:
    from .palette import get_palette

    gridspec = G.to_grid(spec.layout)
    pal = get_palette(spec.palette)
    return {
        "schema_version": SCHEMA_VERSION,
        "figure": {
            "title": spec.title,
            "width": spec.width,
            "height": spec.height,
            "palette": {"name": pal.name, "colours": list(pal.colours), "on_exhaust": pal.on_exhaust},
            "counters": dict(spec.counters),
            "legacy_axes": spec.legacy_axes,
        },
        "layout": {
            "tree": G.to_json(spec.layout),
            "grid": {
                "rows": gridspec.rows,
                "cols": gridspec.cols,
                "row_heights": list(gridspec.row_heights),
                "column_widths": list(gridspec.column_widths),
                "cells": {
                    k: {"row": c.row, "col": c.col, "rowspan": c.rowspan, "colspan": c.colspan}
                    for k, c in gridspec.cells.items()
                },
            },
        },
        "subplots": [_subplot_json(s) for s in spec.subplots.values()],
        "entries": [_entry_json(e) for e in spec.entries.values()],
        "series": [_series_json(s) for s in spec.series.values()],
        "traces": [t.to_json() for t in traces],
    }


def _subplot_json(sub: Subplot) -> dict[str, Any]:
    return {
        "id": sub.id, "title": sub.title,
        "x": {"title": sub.x_title, "range": list(sub.x_range) if sub.x_range else None},
        "y": {"title": sub.y_title, "range": list(sub.y_range) if sub.y_range else None},
        "pinned": sub.pinned,
        "right_entries": sorted(sub.right_entries), "right_title": sub.right_title,
        "geometry": sub.geometry, "colour_scale": sub.colour_scale,
        "legend": {
            "show": sub.legend.show,
            "position": sub.legend.position,
            "entries": list(sub.legend.entries),
            "colours": [
                {"palette_index": c.palette_index, "override": c.override,
                 "continuous_palette": c.continuous_palette, "continuous_anchor": c.continuous_anchor}
                for c in sub.legend.colours
            ],
        },
    }


def _style_json(style: LineStyle) -> dict[str, Any]:
    return {"width": style.width, "dash": style.dash, "opacity": style.opacity, "mode": style.mode}


def _entry_json(entry: Entry) -> dict[str, Any]:
    common = {"id": entry.id, "label": entry.label, "style": _style_json(entry.style)}
    if isinstance(entry, GroupEntry):
        rep = entry.representation
        return {
            **common, "kind": "group", "members": list(entry.members),
            "representation": {k: v for k, v in vars(rep).items()},
            "member_colours": dict(entry.member_colours),
            "pairing": asdict(entry.pairing) if entry.pairing else None,
        }
    return {**common, "kind": "series", "series": entry.series}


def _series_json(series: Series) -> dict[str, Any]:
    src = series.source
    return {
        "id": series.id, "label": series.label,
        "x_key": f"{series.id}/x", "y_key": f"{series.id}/y", "n_points": int(len(series.x)),
        "x_label": series.x_label, "y_label": series.y_label,
        "x_variable": asdict(series.x_variable) if series.x_variable else None,
        "y_variable": asdict(series.y_variable) if series.y_variable else None,
        "stride": {"frames": series.stride.frames, "ns": series.stride.ns},
        "source": {
            "dat": str(src.dat), "kind": src.kind, "params": dict(src.params),
            "value_column": src.value_column,
            "inputs_nc": [{"path": n.path, "role": n.role, "present": n.present} for n in src.inputs_nc],
            "ns_per_frame": src.ns_per_frame, "ns_per_frame_source": src.ns_per_frame_source,
            "t0_ns": src.t0_ns, "n_frames_full": src.n_frames_full,
            "experiment_name": src.experiment_name,
            "experiment_root": str(src.experiment_root) if src.experiment_root else None,
            "system": src.system, "simulation": src.simulation,
        },
    }


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def _read_archive(path: PathLike) -> tuple[dict, dict, dict[str, np.ndarray]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"plotdata file does not exist: {path}")
    try:
        with zipfile.ZipFile(path) as z:
            manifest = json.loads(z.read(_MANIFEST))
            blobs = {n: z.read(n) for n in z.namelist() if n != _MANIFEST}
    except (zipfile.BadZipFile, KeyError) as exc:
        raise PlotError(f"{path} is not a readable .plotdata archive ({exc})") from exc

    for name, digest in manifest.get("parts", {}).items():
        blob = blobs.get(name)
        if blob is None:
            raise PlotError(f"{path}: manifest lists {name!r} but the archive does not contain it")
        if hashlib.sha256(blob).hexdigest() != digest:
            raise PlotError(f"{path}: {name!r} does not match its recorded checksum (truncated or edited)")

    version = manifest.get("schema_version")
    if version not in (1, SCHEMA_VERSION):
        raise PlotError(f"{path}: schema version {version}, this prowaps reads {SCHEMA_VERSION}")

    doc = json.loads(blobs[_FIGURE])
    arrays = {
        n[len("arrays/"):-len(".npy")]: np.load(io.BytesIO(b), allow_pickle=False)
        for n, b in blobs.items()
        if n.startswith("arrays/")
    }
    return manifest, doc, arrays


def open_for_edit(path: PathLike) -> PlotSpec:
    """Rehydrate the editable :class:`PlotSpec` from a ``.plotdata``."""
    _, doc, arrays = _read_archive(path)
    return _spec_from(doc, arrays)


def load_plotdata(path: PathLike, *, verify: bool = False):
    """Rebuild the figure from a ``.plotdata``. Returns a plotly ``Figure``.

    Nothing is recomputed: the stored grid and the stored trace list are
    replayed exactly as written. ``verify=True`` additionally re-derives them
    from the spec and raises if they differ -- the check that keeps the
    editable model and the renderer honest, and what the test suite runs.
    """
    manifest, doc, arrays = _read_archive(path)

    written_with = manifest.get("writer", {}).get("plotly")
    try:
        import plotly

        if written_with and written_with != plotly.__version__:
            log.warning(
                "%s was written with plotly %s, this session has %s. The data and every stored "
                "style value are exact; plotly's own rendering may differ.",
                Path(path).name, written_with, plotly.__version__,
            )
    except ImportError:  # pragma: no cover
        pass

    spec = _spec_from(doc, arrays)
    traces = _traces_from(doc, arrays)

    if verify:
        _verify(spec, doc, traces)

    grid_doc = doc["layout"]["grid"]
    gridspec = G.GridSpec(
        rows=grid_doc["rows"], cols=grid_doc["cols"],
        row_heights=tuple(grid_doc["row_heights"]),
        column_widths=tuple(grid_doc["column_widths"]),
        cells={k: G.Cell(**v) for k, v in grid_doc["cells"].items()},
    )
    return build_figure(spec, traces, gridspec=gridspec)


def _verify(spec: PlotSpec, doc: dict, stored: Sequence[ResolvedTrace]) -> None:
    fresh = resolve(spec)
    if len(fresh) != len(stored):
        raise PlotError(f"verify: spec resolves to {len(fresh)} traces, archive stored {len(stored)}")
    for a, b in zip(fresh, stored):
        if doc.get("schema_version") == 2:
            for name in ("x", "y", "third"):
                left, right = getattr(a, name), getattr(b, name)
                if left is not None and right is not None and not np.array_equal(left, right, equal_nan=True):
                    raise PlotError(f"verify: trace {a.index} has different {name} array values")
        if a.to_json() != b.to_json():
            raise PlotError(f"verify: trace {a.index} differs\n  fresh:  {a.to_json()}\n  stored: {b.to_json()}")
    grid_doc = doc["layout"]["grid"]
    fresh_grid = G.to_grid(spec.layout)
    if (fresh_grid.rows, fresh_grid.cols) != (grid_doc["rows"], grid_doc["cols"]):
        raise PlotError("verify: layout tree no longer derives the stored grid")


def _spec_from(doc: dict, arrays: dict[str, np.ndarray]) -> PlotSpec:
    fig = doc["figure"]
    spec = PlotSpec(
        layout=G.from_json(doc["layout"]["tree"]),
        subplots={},
        entries={},
        series={},
        palette=fig["palette"]["name"],
        title=fig.get("title", ""),
        width=fig.get("width", 1000),
        height=fig.get("height", 650),
        counters=dict(fig.get("counters", {})),
        legacy_axes=fig.get("legacy_axes", doc.get("schema_version", 1) == 1),
    )
    for s in doc["subplots"]:
        spec.subplots[s["id"]] = Subplot(
            id=s["id"], title=s.get("title", ""),
            x_title=s["x"]["title"], y_title=s["y"]["title"],
            x_range=tuple(s["x"]["range"]) if s["x"]["range"] else None,
            y_range=tuple(s["y"]["range"]) if s["y"]["range"] else None,
            pinned=s.get("pinned", False),
            right_entries=set(s.get("right_entries", ())), right_title=s.get("right_title", ""),
            geometry=s.get("geometry", "xy"), colour_scale=s.get("colour_scale", "heat"),
            legend=Legend(
                entries=list(s["legend"]["entries"]),
                colours=[ColourSlot(**c) for c in s["legend"]["colours"]],
                show=s["legend"].get("show", True),
                position=s["legend"].get("position", "inside-tr"),
            ),
        )
    for e in doc["entries"]:
        style = LineStyle(**e["style"])
        if e["kind"] == "group":
            rep_doc = dict(e["representation"])
            rep_cls = GROUP_REPRS[rep_doc.pop("kind")]
            pairing_doc = e.get("pairing")
            pairing = Pairing(
                pairing_doc["mode"], tuple(pairing_doc["mapping"]),
                tuple(SeriesPair(**pair) for pair in pairing_doc["pairs"]),
            ) if pairing_doc else None
            spec.entries[e["id"]] = GroupEntry(
                id=e["id"], label=e["label"], members=list(e["members"]),
                representation=rep_cls(**{
                    key: value for key, value in rep_doc.items()
                    if key in {field.name for field in fields(rep_cls)}
                }), style=style,
                member_colours=dict(e.get("member_colours") or {}), pairing=pairing,
            )
        else:
            spec.entries[e["id"]] = SeriesEntry(
                id=e["id"], label=e["label"], series=e["series"], style=style
            )
    for s in doc["series"]:
        src = s["source"]
        spec.series[s["id"]] = Series(
            id=s["id"], label=s["label"],
            x=arrays[s["x_key"]], y=arrays[s["y_key"]],
            x_label=s.get("x_label", "Time (ns)"), y_label=s.get("y_label", ""),
            x_variable=Variable(**s["x_variable"]) if s.get("x_variable") else None,
            y_variable=Variable(**s["y_variable"]) if s.get("y_variable") else None,
            stride=StrideSpec(frames=s["stride"]["frames"], ns=s["stride"]["ns"]),
            source=SourceRef(
                dat=Path(src["dat"]), ns_per_frame=src["ns_per_frame"],
                value_column=src["value_column"], kind=src.get("kind", "unknown"),
                params=dict(src.get("params", {})),
                inputs_nc=tuple(NcRef(**n) for n in src.get("inputs_nc", [])),
                ns_per_frame_source=src.get("ns_per_frame_source", "index"),
                t0_ns=src.get("t0_ns", 0.0), n_frames_full=src.get("n_frames_full", 0),
                experiment_name=src.get("experiment_name", ""),
                experiment_root=(
                    Path(src["experiment_root"]) if src.get("experiment_root") else None
                ),
                system=src.get("system", ""), simulation=src.get("simulation", ""),
            ),
        )
    return spec


def _traces_from(doc: dict, arrays: dict[str, np.ndarray]) -> list[ResolvedTrace]:
    out = []
    for t in doc["traces"]:
        key = t["data"]
        out.append(ResolvedTrace(
            index=t["index"], subplot=t["subplot"], entry=t["entry"], role=t["role"],
            data_key=key, x=arrays[f"{key}/x"], y=arrays[f"{key}/y"],
            name=t["name"], colour=t["colour"], width=t["width"], dash=t["dash"],
            opacity=t["opacity"], mode=t["mode"], fill=t["fill"], fillcolor=t["fillcolor"],
            showlegend=t["showlegend"], legendgroup=t["legendgroup"], legendrank=t["legendrank"],
            paired_mode=t.get("paired_mode"), third=arrays.get(f"{key}/third"),
            axis_labels=tuple(t.get("axis_labels", ())), angle_unit=t.get("angle_unit", ""),
        ))
    return out


# ----------------------------------------------------------------------
# The human-readable companion
# ----------------------------------------------------------------------
def write_data_tsv(spec: PlotSpec, path: PathLike, traces: Sequence[ResolvedTrace] | None = None) -> Path:
    """Write ``<name>.data.tsv``: provenance header, then the numbers.

    Long format (one row per point) rather than wide, because series on one
    axis routinely have different lengths and different time grids -- a wide
    table would need padding that reads as data. ``pandas.read_csv(path,
    sep="\\t", comment="#")`` loads it in one line.

    This is for people. prowaps never reads it back; ``.plotdata`` is what
    reproduces a figure.
    """
    traces = list(traces) if traces is not None else resolve(spec)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        f"# prowaps plot: {spec.title or path.stem}",
        f"# written: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"# palette: {spec.palette}",
        "#",
        "# subplot  entry  label  colour  stride_ns  source",
    ]
    for sid in spec.subplot_ids():
        legend = spec.subplots[sid].legend
        for position, entry_id in enumerate(legend.entries):
            entry = spec.entries[entry_id]
            colour = spec.colour_of(sid, position)
            rep = getattr(entry, "representation", None)
            kind = f"  [{rep.kind}]" if rep is not None else ""
            lines.append(f"#   {sid}  {entry_id}  {entry.label!r}  {colour}{kind}")
            for member in spec.series_of(entry_id):
                src = member.source
                params = ", ".join(f"{k}={v}" for k, v in src.params.items())
                lines.append(
                    f"#     {member.id}  {member.label!r}  stride={member.stride.frames} frames "
                    f"= {member.stride.ns:g} ns  t0={src.t0_ns:g} ns  "
                    f"{src.kind}({params})  <- {src.display_path}"
                )
                for nc in src.inputs_nc:
                    lines.append(f"#         from {nc.path} [{nc.role}]" + ("" if nc.present else "  (missing)"))
    extended = any(t.paired_mode for t in traces) or any(s.right_entries for s in spec.subplots.values())
    columns = "subplot\tentry\tseries\tlabel\trole"
    if extended:
        columns += "\tx\ty\tthird\ty_side\tx_label\ty_label\tthird_label"
    else:
        columns += "\tx_ns\ty"
    lines += ["#", columns]

    for trace in traces:
        subplot = spec.subplots[trace.subplot]
        side = "right" if subplot.side(trace.entry) else "left"
        labels = trace.axis_labels or (subplot.x_title, subplot.right_title if side == "right" else subplot.y_title, "")
        third = trace.third.tolist() if trace.third is not None else [""] * len(trace.x)
        for xv, yv, zv in zip(trace.x.tolist(), trace.y.tolist(), third):
            row = (
                f"{trace.subplot}\t{trace.entry}\t{trace.data_key}\t{trace.name}\t"
                f"{trace.role}\t{xv!r}\t{yv!r}"
            )
            if extended:
                row += "\t" + "\t".join((str(zv), "" if trace.paired_mode else side, *labels))
            lines.append(row)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
