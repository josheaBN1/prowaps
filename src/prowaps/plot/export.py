"""Figure writers shared by interactive and analysis entry points."""

from __future__ import annotations

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Literal

log = logging.getLogger(__name__)
GraphFormat = Literal["html", "png", "svg"]


def write_graphs(
    figure: Any,
    directory: Path,
    name: str,
    formats: Iterable[GraphFormat],
    *,
    overwrite: bool,
    analysis: bool = False,
) -> list[Path]:
    """Render each format separately and publish only completed files."""
    written = []
    for suffix in formats:
        target = directory / f"{name}.{suffix}"
        try:
            if not overwrite and target.exists():
                raise FileExistsError("the file exists. Pass overwrite=True to replace it")
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".prowaps-", dir=directory) as staging:
                staged = Path(staging) / target.name
                if suffix == "html":
                    figure.write_html(staged)
                else:
                    figure.write_image(
                        staged, width=figure.layout.width, height=figure.layout.height, scale=2,
                    )
                if overwrite:
                    staged.replace(target)
                else:
                    try:
                        target.hardlink_to(staged)
                    except FileExistsError as exc:
                        raise FileExistsError(
                            "the file exists. Pass overwrite=True to replace it"
                        ) from exc
        except Exception as exc:
            if analysis:
                log.warning(
                    "Analysis succeeded and its result is being returned. "
                    "Graph %s did not write (%s).", target, exc,
                )
            elif suffix == "html":
                raise
            else:
                log.warning("could not write %s (%s). Install the plot extra for static images: "
                            "pip install 'prowaps[plot]'", target.name, type(exc).__name__)
        else:
            written.append(target)
    return written


def requested_formats(write_html: bool, write_png: bool, write_svg: bool) -> tuple[GraphFormat, ...]:
    options: tuple[tuple[GraphFormat, bool], ...] = (
        ("html", write_html), ("png", write_png), ("svg", write_svg),
    )
    for suffix, enabled in options:
        if not isinstance(enabled, bool):
            raise TypeError(f"write_{suffix} must be a bool")
    return tuple(suffix for suffix, enabled in options if enabled)


def raw_graph_formats(
    graph_dir, write_html: bool, write_png: bool, write_svg: bool, overwrite: bool,
) -> tuple[GraphFormat, ...]:
    formats = requested_formats(write_html, write_png, write_svg)
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a bool")
    if formats:
        if graph_dir is None:
            raise ValueError("graph_dir is required when requesting a cpptraj graph")
        Path(graph_dir)
    return formats


def write_analysis_graphs(
    tables, *, directory: Path, name: str, formats: tuple[GraphFormat, ...],
    overwrite: bool, x_column: str, y_column: str, y_label: str,
) -> list[Path] | None:
    """Project analysis tables onto a one-panel PlotSpec."""
    if not formats:
        return
    from .figure import build_figure
    from .model import PlotSpec, Series, SeriesEntry, SourceRef, StrideSpec

    try:
        spec = PlotSpec(title=name)
        sid = spec.first_subplot
        subplot = spec.subplots[sid]
        subplot.x_title = "Frame" if x_column == "#Frame" else x_column
        subplot.y_title = y_label
        for label, table in tables:
            series_id = spec.new_id("s")
            source = SourceRef(Path(table.attrs.get("dat_path", name)), 1.0, y_column)
            spec.series[series_id] = Series(
                series_id, label, source, StrideSpec(1, 1.0),
                table[x_column].to_numpy(dtype=float), table[y_column].to_numpy(dtype=float),
                y_label=y_label, x_label=subplot.x_title,
            )
            spec.add_entry(sid, SeriesEntry(spec.new_id("e"), label, series_id))
        figure = build_figure(spec)
    except Exception as exc:
        log.warning(
            "Analysis succeeded and its result is being returned. "
            "Graphs %s did not write in %s (%s).", ", ".join(formats), directory, exc,
        )
        return
    return write_graphs(figure, directory, name, formats, overwrite=overwrite, analysis=True)


def write_raw_graphs(result, graph_dir, name, formats, overwrite, value_column, y_label) -> None:
    if formats:
        write_analysis_graphs(
            [(name, result)], directory=Path(graph_dir).expanduser(), name=name, formats=formats,
            overwrite=overwrite, x_column="#Frame", y_column=value_column, y_label=y_label,
        )
