from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import populated_experiment
from prowaps import cpptraj
from prowaps.core import PlotError
from prowaps.experiment import catalogue_from_experiment
from prowaps.plot import (
    Pairing, PlotSpec, Series, SeriesEntry, SeriesPair, ShowAllPlusMean, SourceRef, StrideSpec, Variable,
    build_figure, load_plotdata, plotly_code, save_plotdata,
)
from prowaps.plot.pairing import default_mapping
from prowaps.plot.tui.machine import initial_state
from prowaps.plot.tui.run import Runner
from prowaps.plot.tui.state import Screen


def _choose(runner, key):
    runner.state.cursor = next(i for i, row in enumerate(runner.state.rows) if row.key == key)
    runner.feed("<enter>")


def _builder(tmp_path, *, repeats=1, include_rmsd=False):
    experiment, _, _ = populated_experiment(tmp_path, repeats=repeats)
    experiment.distance(sele_list=["@1", "@2"])
    experiment.dihedral(sele_list=["@1", "@2", "@3", "@4"], angle_type="radians")
    if include_rmsd:
        experiment.rmsd()
    catalogue = catalogue_from_experiment(experiment.layout.root)
    return Runner(initial_state([catalogue], out_dir=tmp_path / "plot"), catalogue_from_experiment)


def _first_and_second(runner):
    runner.feed("<enter><enter><enter><enter>")
    sim01 = next(row for row in runner.state.rows
                 if row.key.startswith("nc:") and "/sim01/" in row.label)
    _choose(runner, sim01.key)
    distance = next(row for row in runner.state.rows
                    if row.key.startswith("dat:") and "distance" in row.label.lower())
    _choose(runner, distance.key)
    runner.feed("<enter><enter><enter>")
    assert runner.state.screen is Screen.LEGEND_PLACE


def test_builder_dual_y_stacks_axis_legends(tmp_path):
    runner = _builder(tmp_path, include_rmsd=True)
    _first_and_second(runner)
    frame = runner.frame(width=70, height=30).plain()
    left = next(i for i, row in enumerate(frame) if "Y-Left (radians)" in row)
    right = next(i for i, row in enumerate(frame) if "Y-Right (Å)" in row)
    assert left < right
    runner.feed("<up>")
    preview = "\n".join(runner.frame(width=70, height=30).plain())
    assert "Y-Left (radians, Å)" in preview
    assert "Y-Right (empty)" in preview
    runner.feed("<down>")
    assert runner.frame(width=70, height=30).plain() == frame
    runner.feed("<enter>")
    sim01 = next(row.key for row in runner.state.rows if "/sim01/" in row.label)
    _choose(runner, sim01)
    _choose(runner, next(row.key for row in runner.state.rows if "RMSD" in row.label))
    runner.feed("<enter><enter><enter><up><up><enter>")
    runner.feed("dgdual<enter>")
    fig = runner.figure
    assert fig.layout.yaxis.title.text == "Dihedral (radians)"
    assert fig.layout.yaxis2.title.text == "RMSD / Distance (Å)"
    assert [trace.yaxis for trace in fig.data] == ["y", "y2", "y2"]
    assert fig.layout.legend.x == fig.layout.legend2.x
    assert fig.layout.legend.y > fig.layout.legend2.y
    archive = tmp_path / "plot" / "dual.plotdata"
    assert json.loads(load_plotdata(archive, verify=True).to_json()) == json.loads(fig.to_json())


def test_builder_creates_polar_group_and_checks_pending_pair(tmp_path):
    runner = _builder(tmp_path, repeats=2)
    _first_and_second(runner)
    runner.feed("p")
    assert runner.state.screen is Screen.MIXED_GROUP
    assert not any(row.key.startswith("slot:") for row in runner.state.rows)
    _choose(runner, "mode:polar_colour")
    assert runner.state.screen is Screen.MIXED_MAPPING
    assert not any(row.key.startswith("mode:") for row in runner.state.rows)
    _choose(runner, "slot:0")
    frame = runner.frame(width=110, height=30)
    assert any("r     " in "".join(span.text for span in line) and any(
        span.text == "Distance (Å)" and span.invert for span in line
    ) for line in frame.lines)
    runner.feed("<up>")
    assert any("Colour  Distance (Å)" in line for line in runner.frame(width=110, height=30).plain())
    runner.feed("<enter>")
    assert runner.state.rows[runner.state.cursor].key == "slot:2"
    runner.feed("<esc>")
    assert runner.state.screen is Screen.MIXED_GROUP
    _choose(runner, "mode:polar_colour")
    _choose(runner, "apply")
    entry = next(iter(runner.state.spec.entries.values()))
    assert entry.pairing.mode == "polar_colour"
    assert len(entry.pairing.complete_pair().members) == 2
    overview = "\n".join(runner.frame(width=110, height=30).plain())
    assert "Polar 2D + Colour" in overview
    assert "show all, graded" not in overview

    # Add the other simulation's angular trace as its own unfinished group.
    runner.feed("<enter><enter><enter><enter><enter>")
    assert runner.state.screen is Screen.LEGEND_PLACE
    runner.feed("<enter>")
    _choose(runner, "draft:first")
    runner.feed("dgpolar<enter>")
    assert runner.state.screen is Screen.REVIEW
    assert "needs its r partner" in runner.state.message
    assert "sim02" in runner.state.row.label
    assert not runner.written

    runner.feed("a")
    row = next(row for row in runner.state.rows
               if row.key.startswith("nc:") and "/sim02/" in row.label)
    _choose(runner, row.key)
    distance = next(row for row in runner.state.rows if row.key.startswith("dat:") and "DISTANCE" in row.label)
    _choose(runner, distance.key)
    runner.feed("<enter><enter><enter><up><enter>")
    assert runner.state.screen is Screen.MIXED_GROUP
    _choose(runner, "join:0")
    runner.feed("dgpolar<enter>")
    assert [t.type for t in runner.figure.data] == ["scatterpolar", "scatterpolar"]
    assert {trace.marker.coloraxis for trace in runner.figure.data} == {"coloraxis"}


@pytest.mark.parametrize("mode,trace_type", [
    ("cartesian_colour", "scatter"), ("cartesian_3d", "scatter3d"),
    ("polar_colour", "scatterpolar"), ("polar_3d", "scatter3d"),
])
def test_pair_resolution_replay_and_plotly_code(tmp_path, mode, trace_type):
    spec = PlotSpec()
    for sid, label, values in (
        ("a", "Alpha (degrees)", [350.0, 10.0]),
        ("b", "Beta (degrees)", [90.0, 90.0]),
    ):
        spec.series[sid] = Series(
            sid, label, SourceRef(Path(sid), 1.0, sid), StrideSpec(1, 1.0),
            np.array([1.0, 3.0]), np.array(values), label,
        )
    first, second = spec.series.values()
    config = Pairing(mode, default_mapping(mode, first, second), (SeriesPair("a", "b"),))
    spec.add_paired_group("sp1", "Pair", config, representation=ShowAllPlusMean())
    fig = build_figure(spec)
    assert [trace.type for trace in fig.data] == [trace_type, trace_type]
    if mode == "polar_3d":
        np.testing.assert_allclose(fig.data[-1].x, [2.0])
        np.testing.assert_allclose(fig.data[-1].z, [0], atol=1e-12)
    archive = save_plotdata(spec, tmp_path / "pair")
    assert json.loads(load_plotdata(archive, verify=True).to_json()) == json.loads(fig.to_json())
    namespace = {}
    exec(plotly_code(fig), namespace)
    assert json.loads(namespace["fig"].to_json()) == json.loads(fig.to_json())
    second.x = np.array([1.0, 2.0])
    with pytest.raises(PlotError, match="X grids"):
        build_figure(spec)


def test_graph_exports_fail_independently_and_preserve_native_data(tmp_path, caplog, monkeypatch):
    import plotly.graph_objects as go

    experiment, fake, _ = populated_experiment(tmp_path, repeats=2)
    sim = experiment.layout.system("protein").sims()[0]
    trajectory = sim.analysis_trajectories[0]
    raw_dir = tmp_path / "raw"
    kwargs = dict(
        sele_list=["@1", "@2"], name="raw", executor=fake,
        write_html=True, graph_dir=raw_dir,
    )
    raw = cpptraj.distance(sim.topology, trajectory, **kwargs)
    assert list(raw) == ["#Frame", "distance_calc"]
    assert "Frame" in (raw_dir / "raw.html").read_text(encoding="utf-8")
    assert {path.name for path in raw_dir.iterdir()} == {"raw.html"}
    with pytest.raises(ValueError, match="graph_dir"):
        cpptraj.distance(sim.topology, trajectory, **{**kwargs, "graph_dir": None})
    cpptraj.distance(sim.topology, trajectory, **kwargs)
    assert "overwrite=True" in caplog.text

    def fail_png(self, path, **kwargs):
        if path.suffix == ".png":
            raise OSError("PNG exporter unavailable")
        path.write_text("static test export")

    monkeypatch.setattr(go.Figure, "write_image", fail_png)
    result = experiment.rmsd(name="campaign", write_html=True, write_png=True, write_svg=True)
    output = experiment.layout.root / "graphs" / "rmsd"
    assert {path.name for path in output.iterdir()} == {"campaign.html", "campaign.svg"}
    html = (output / "campaign.html").read_text(encoding="utf-8").replace(r"\u002f", "/")
    assert "protein/sim01" in html and "protein/sim02" in html
    assert len(result["protein"]) == 2
    assert "Analysis succeeded" in caplog.text and "campaign.png" in caplog.text
    experiment.rmsd(name="campaign", subjects={"protein": [1]}, write_html=True, overwrite=True)
    assert "sim02" not in (output / "campaign.html").read_text(encoding="utf-8")


def test_same_unit_mixed_group_and_cross_simulation_confirmation(tmp_path):
    experiment, _, _ = populated_experiment(tmp_path, repeats=2)
    experiment.rmsd()
    experiment.distance(sele_list=["@1", "@2"])
    catalogue = catalogue_from_experiment(experiment.layout.root)
    runner = Runner(initial_state([catalogue]), catalogue_from_experiment)
    runner.feed("<enter><enter><enter><enter>")
    sim02 = next(row.key for row in runner.state.rows
                 if row.key.startswith("nc:") and "/sim02/" in row.label)
    _choose(runner, sim02)
    rmsd = next(row.key for row in runner.state.rows if row.key.startswith("dat:") and "RMSD" in row.label)
    _choose(runner, rmsd)
    runner.feed("<enter><enter><enter><up>p")
    _choose(runner, "mode:cartesian_3d")
    _choose(runner, "apply")
    assert "Confirm pairing" in runner.state.message
    _choose(runner, "confirm")
    _choose(runner, "apply")
    group = next(iter(runner.state.spec.entries.values()))
    assert group.pairing.pairs[0].confirmed
    scatter = build_figure(runner.state.spec).data[0]
    assert scatter.type == "scatter3d"
    assert scatter.customdata.shape[1] == 3


def test_raw_named_dihedral_exports_with_temporary_analysis_dir(tmp_path, monkeypatch):
    import importlib

    module = importlib.import_module("prowaps.cpptraj.dihedral")
    experiment, fake, _ = populated_experiment(tmp_path, repeats=1)
    sim = experiment.layout.system("protein").sims()[0]
    monkeypatch.setattr(module, "_daughter_seles", lambda *args, **kwargs: ("@1", "@2", "@3", "@4"))
    destination = tmp_path / "named"
    result = cpptraj.psi(
        sim.topology, sim.analysis_trajectories[0], "::A:1", name="psi",
        write_html=True, graph_dir=destination, executor=fake,
    )
    assert list(result) == ["#Frame", "dihedral_calc"]
    assert result.attrs["torsion"] == "psi"
    assert {p.name for p in destination.iterdir()} == {"psi.html"}


def test_custom_x_quantity_builds_and_refuses_incompatible_overlay():
    spec = PlotSpec()
    for index, x_variable in enumerate((
        Variable("length", "Å", "First component (Å)"),
        Variable("time", "ns", "Time (ns)"),
    )):
        sid = spec.new_id("s")
        spec.series[sid] = Series(
            sid, sid, SourceRef(Path(sid), 1.0, "value"), StrideSpec(1, 1.0),
            np.arange(3.0), np.arange(3.0), x_variable=x_variable,
            y_variable=Variable("amplitude", "Å", "Amplitude (Å)"),
        )
        if index == 0:
            spec.add_entry("sp1", SeriesEntry(spec.new_id("e"), sid, sid))
            assert build_figure(spec).layout.xaxis.title.text == "First component (Å)"
        else:
            with pytest.raises(PlotError, match="X units"):
                spec.axis_destination("sp1", [spec.series[sid]])
