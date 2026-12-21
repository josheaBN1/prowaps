from __future__ import annotations

import inspect
import os
from pathlib import Path

import pandas as pd
import pytest

import prowaps.bools as B
import prowaps.experiment.analysis as analysis_module
from conftest import PDB, populated_experiment
from prowaps import Experiment
from prowaps.core import LayoutError, read_dat
from prowaps.cpptraj import distance
from prowaps.testing import FakeExecutor


def _raw_files(tmp_path: Path):
    top, traj = tmp_path / "top", tmp_path / "traj.nc"
    fake = FakeExecutor()
    top.write_text(fake._fake_prmtop(None))
    traj.write_text("traj")
    fake._frames[traj.resolve()] = 4
    return top, traj, fake


def test_raw_distance_requires_name_and_preserves_output(tmp_path):
    parameters = inspect.signature(distance).parameters
    assert parameters["name"].default is inspect.Parameter.empty
    assert {"sele", "sele_list"} <= set(parameters)
    assert "atom_masks" not in parameters
    assert "ns_per_frame" not in parameters
    top, traj, fake = _raw_files(tmp_path)
    frame = distance(
        top,
        traj,
        sele_list=["@1", "@2"],
        name="raw",
        out_dir=tmp_path,
        executor=fake,
    )
    assert list(frame) == ["#Frame", "distance_calc"]
    assert (tmp_path / "raw.dat").read_text().splitlines()[0] == "#Frame      distance_calc"
    assert "Time (ns)" not in frame and not frame.attrs


def test_experiment_distance_filename_table_and_custom_name(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    frame = experiment.distance(sele_list=["@1", "@2"])
    dat = (
        experiment.layout.system("protein").analysis_dir
        / "distance"
        / "sim01_@1-@2_geom_noimage.dat"
    )
    assert dat.exists()
    assert list(frame) == ["Frame", "Time (ns)", "Distance (A)"]
    pd.testing.assert_frame_equal(frame, read_dat(dat))
    custom = experiment.distance(sele_list=["@1", "@2"], name="test")
    assert custom.attrs["dat_path"].name == "sim01_test.dat"


def test_distance_unsafe_encoding_and_long_name_rule(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    encoded = experiment.distance(
        sele_list=["::A:1@CA", "@1"]
    ).attrs["dat_path"].name
    expected = "%3A%3AA%3A1" if os.name == "nt" else "::A:1"
    assert expected in encoded
    with pytest.raises(ValueError, match="produces a filename"):
        experiment.distance(sele_list=["@1", "@2"], name="A" * 260)


def test_analysis_filename_limit_falls_back_when_pathconf_is_unavailable(monkeypatch, tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)

    def unavailable(*_args):
        raise AttributeError("pathconf is not available")

    monkeypatch.setattr(analysis_module.os, "pathconf", unavailable, raising=False)
    result = experiment.distance(sele_list=["@1", "@2"])
    assert result.attrs["dat_path"].exists()


def test_subject_shapes_and_clear_errors(tmp_path):
    experiment, _fake, _created = populated_experiment(
        tmp_path, subjects=("one", "two"), repeats=3
    )
    all_results = experiment.distance(sele_list=["@1", "@2"])
    assert list(all_results) == ["one", "two"]
    assert list(all_results["one"]) == ["sim01", "sim02", "sim03"]
    listed = experiment.distance(sele_list=["@1", "@2"], subjects=["one"])
    assert list(listed) == ["one"]
    assert list(experiment.distance(sele_list=["@1", "@2"], subjects="one")) == [
        "sim01",
        "sim02",
        "sim03",
    ]
    selected = experiment.distance(
        sele_list=["@1", "@2"], subjects={"one": [1, 3]}
    )
    assert list(selected) == ["sim01", "sim03"]
    mapped = experiment.distance(
        sele_list=["@1", "@2"], subjects={"one": [1], "two": [2]}
    )
    assert list(mapped) == ["one", "two"]
    assert list(mapped["two"]) == ["sim02"]
    with pytest.raises(LayoutError, match="unknown System"):
        experiment.distance(sele_list=["@1", "@2"], subjects="missing")
    with pytest.raises(LayoutError, match="does not exist"):
        experiment.distance(sele_list=["@1", "@2"], subjects={"one": [99]})
    with pytest.raises(ValueError, match="positive integers"):
        experiment.distance(sele_list=["@1", "@2"], subjects={"one": [0]})
    experiment.layout.system("one").sim("sim02").prod_traj.unlink()
    with pytest.raises(LayoutError, match="no completed production"):
        experiment.distance(sele_list=["@1", "@2"], subjects={"one": [2]})


def test_explicit_boolean_write_retains_time_column(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    trace = experiment.distance(sele_list=["@1", "@2"])
    B.is_inrange(trace, greater_than=6.0, fraction=0.5, write=True)
    persisted = read_dat(trace.attrs["dat_path"])
    assert list(persisted[:0]) == [
        "Frame",
        "Time (ns)",
        "Distance (A)",
        "6<x",
    ]


def test_single_subject_returns_leaf_result(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=3)
    result = experiment.distance(
        sele_list=["@1", "@2"], subjects={"protein": [2]}
    )
    assert isinstance(result, pd.DataFrame)


def test_point_distance_requires_mask_and_rejects_mask_list(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    result = experiment.distance(sele="@1", point=(0, 0, 0))
    assert isinstance(result, pd.DataFrame)
    with pytest.raises(ValueError, match="sele_list is invalid"):
        experiment.distance(sele="@1", sele_list=["@2"], point=(0, 0, 0))


def test_invalid_reference_index_is_rejected_before_output(tmp_path):
    top, trajectory, fake = _raw_files(tmp_path)
    reference = tmp_path / "reference.pdb"
    reference.write_text("reference")
    with pytest.raises(ValueError, match="outside loaded reference indices"):
        distance(
            top,
            trajectory,
            sele_list=["@1", "@2"],
            references={"one": reference},
            refindex=1,
            name="invalid",
            out_dir=tmp_path,
            executor=fake,
        )
    assert not (tmp_path / "invalid.in").exists()


def test_masks_are_preflighted_against_every_topology_before_outputs(tmp_path):
    sources = tmp_path / "pdbs"
    sources.mkdir()
    (sources / "chain_a.pdb").write_text(PDB)
    (sources / "chain_b.pdb").write_text(PDB.replace("ALA A", "ALA B"))
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(sources)
    experiment.runMD(repeats=1, duration_ns=0.1)

    with pytest.raises(ValueError, match="not mapped"):
        experiment.distance(sele_list=["::A:1@CA", "@1"])
    assert not experiment.layout.system("chain_a").analysis_dir.exists()
    assert not experiment.layout.system("chain_b").analysis_dir.exists()

    valid = experiment.distance(sele_list=["@CA", "@1"])
    assert set(valid) == {"chain_a", "chain_b"}
    with pytest.raises(ValueError, match="requires ::CHAIN:RESNUM"):
        experiment.distance(sele_list=[":1@CA", "@1"])
