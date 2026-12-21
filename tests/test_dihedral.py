from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import prowaps.bools as B
from conftest import populated_experiment
from prowaps.core import read_dat
from prowaps.cpptraj import chi, dihedral
from prowaps import Experiment
from prowaps.MD import read_prmtop_flag
from prowaps.testing import FakeExecutor


def _raw_files(tmp_path: Path):
    top, traj = tmp_path / "top", tmp_path / "traj.nc"
    fake = FakeExecutor()
    top.write_text(fake._fake_prmtop(None))
    traj.write_text("traj")
    fake._frames[traj.resolve()] = 3
    return top, traj, fake


def test_prmtop_reader_can_preserve_positional_blank_chain_ids(tmp_path):
    topology = tmp_path / "chains.prmtop"
    topology.write_text(
        "%FLAG RESIDUE_CHAINID\n"
        "%FORMAT(20a4)\n"
        "A       B   \n"
    )
    assert read_prmtop_flag(topology, "RESIDUE_CHAINID") == ["A", "B"]
    assert read_prmtop_flag(
        topology,
        "RESIDUE_CHAINID",
        preserve_empty=True,
    )[:3] == ["A", "", "B"]


def test_raw_dihedrals_require_name_and_preserve_degrees(tmp_path):
    for function in (dihedral, chi):
        signature = inspect.signature(function)
        assert signature.parameters["name"].default is inspect.Parameter.empty
        assert "ns_per_frame" not in signature.parameters
        assert "angle_type" not in signature.parameters
    assert "sele_list" in inspect.signature(dihedral).parameters
    assert "atom_masks" not in inspect.signature(dihedral).parameters
    assert "sele" in inspect.signature(chi).parameters
    assert "residue" not in inspect.signature(chi).parameters
    top, traj, fake = _raw_files(tmp_path)
    frame = dihedral(
        top,
        traj,
        sele_list=["@1", "@2", "@3", "@4"],
        name="raw",
        out_dir=tmp_path,
        executor=fake,
    )
    assert list(frame) == ["#Frame", "dihedral_calc"]
    assert (tmp_path / "raw.dat").read_text().startswith("#Frame")


@pytest.mark.parametrize("angle_type", ["degrees", "radians"])
def test_experiment_dihedral_persists_exact_standard_table(angle_type, tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    result = experiment.dihedral(
        sele_list=["@1", "@2", "@3", "@4"], angle_type=angle_type
    )
    expected = f"sim01_@1-@2-@3-@4_range360_{angle_type}.dat"
    assert result.attrs["dat_path"].name == expected
    assert list(result) == ["Frame", "Time (ns)", f"Dihedral ({angle_type})"]
    pd.testing.assert_frame_equal(result, read_dat(result.attrs["dat_path"]))


def test_radians_conversion_happens_only_at_experiment_layer(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    degrees = experiment.dihedral(
        sele_list=["@1", "@2", "@3", "@4"]
    )
    radians = experiment.dihedral(
        sele_list=["@1", "@2", "@3", "@4"], angle_type="radians"
    )
    assert np.allclose(
        radians["Dihedral (radians)"],
        np.deg2rad(degrees["Dihedral (degrees)"]),
    )


def test_each_daughter_uses_its_own_fixed_directory(tmp_path, monkeypatch):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    raw = pd.DataFrame({"#Frame": [1], "dihedral_calc": [90.0]})

    def fake_metric(**kwargs):
        dat = Path(kwargs["out_dir"]) / f"{kwargs['name']}.dat"
        script = dat.with_suffix(".in")
        dat.write_text("#Frame dihedral_calc\n1 90\n")
        script.write_text("dihedral dihedral_calc @1 @2 @3 @4 out " + str(dat) + "\n")
        return raw

    monkeypatch.setattr(
        "prowaps.experiment.analysis._daughter_seles",
        lambda *args, **kwargs: ("@1", "@2", "@3", "@4"),
    )

    for kind in (
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "nucleic_chi",
        "c2p",
        "h1p",
        "phi",
        "psi",
        "omega",
        "chi",
        "pchi",
    ):
        result = experiment._analysis.daughter_dihedral(
            metric=fake_metric,
            kind=kind,
            sele="::A:1",
            name=None,
            range360=True,
            angle_type="degrees",
            subjects=None,
        )
        assert result.attrs["dat_path"].parent.name == kind


def test_circular_boolean_range_uses_standard_heading(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    trace = experiment.dihedral(
        sele_list=["@1", "@2", "@3", "@4"]
    )
    result = B.is_inrange(
        trace,
        greater_than=300,
        less_than=60,
        period=360,
        fraction=0.0,
    )
    assert result is True


def test_dihedral_subject_selection_returns_leaf(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=2)
    result = experiment.dihedral(
        sele_list=["@1", "@2", "@3", "@4"], subjects={"protein": [2]}
    )
    assert isinstance(result, pd.DataFrame)


def test_daughter_uses_native_mask_and_requires_exactly_one_residue(tmp_path):
    lysines = (
        "ATOM      1  N   LYS A   1       0.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      2  CA  LYS A   1       1.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  C   LYS A   1       2.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      4  O   LYS A   1       3.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM      5  CB  LYS A   1       1.000   1.000   0.000  1.00  0.00           C\n"
        "ATOM      6  CG  LYS A   1       1.000   2.000   0.000  1.00  0.00           C\n"
        "ATOM      7  N   LYS A   2       4.000   0.000   0.000  1.00  0.00           N\n"
        "ATOM      8  CA  LYS A   2       5.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      9  C   LYS A   2       6.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM     10  O   LYS A   2       7.000   0.000   0.000  1.00  0.00           O\n"
        "ATOM     11  CB  LYS A   2       5.000   1.000   0.000  1.00  0.00           C\n"
        "ATOM     12  CG  LYS A   2       5.000   2.000   0.000  1.00  0.00           C\n"
    )
    source = tmp_path / "lys.pdb"
    source.write_text(lysines)
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(source)
    experiment.runMD(repeats=1, duration_ns=0.1)

    result = experiment.chi(sele="::A:1", subjects={"lys": [1]})
    assert isinstance(result, pd.DataFrame)
    with pytest.raises(ValueError, match="exactly one residue"):
        experiment.chi(sele="@CA")
