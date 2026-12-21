from __future__ import annotations

import inspect
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from conftest import populated_experiment
from prowaps.core import cpptraj_path, read_dat
from prowaps.cpptraj import dihedral, distance, rmsd
from prowaps.testing import FakeExecutor


def test_raw_rmsd_requires_generated_input_arguments_and_preserves_output(tmp_path):
    signature = inspect.signature(rmsd)
    for name in ("sele", "ref_structure", "ref_frame", "name"):
        assert signature.parameters[name].default is inspect.Parameter.empty
    assert "ns_per_frame" not in signature.parameters

    top = tmp_path / "system.prmtop"
    trajectory = tmp_path / "prod.nc"
    fake = FakeExecutor()
    top.write_text(fake._fake_prmtop(None))
    trajectory.write_text("trajectory")
    fake._frames[trajectory.resolve()] = 4

    frame = rmsd(
        top,
        trajectory,
        sele="@CA",
        ref_structure="self",
        ref_frame=1,
        name="raw",
        out_dir=tmp_path,
        executor=fake,
    )

    assert list(frame) == ["#Frame", "rmsd_calc"]
    assert (tmp_path / "raw.dat").read_text().splitlines()[0] == "#Frame      rmsd_calc"
    assert "Time (ns)" not in frame and not frame.attrs
    with pytest.raises(ValueError, match="outside available reference frames"):
        rmsd(
            top,
            trajectory,
            sele="@CA",
            ref_structure="self",
            ref_frame=5,
            name="invalid",
            out_dir=tmp_path,
            executor=fake,
        )
    assert not (tmp_path / "invalid.in").exists()


def test_cpptraj_paths_are_quoted_and_windows_safe(tmp_path):
    assert cpptraj_path(r"C:\Users\Jane Doe\system.prmtop") == '"C:/Users/Jane Doe/system.prmtop"'

    work = tmp_path / "directory with spaces"
    work.mkdir()
    top = work / "system.prmtop"
    trajectory = work / "production trajectory.nc"
    fake = FakeExecutor()
    top.write_text(fake._fake_prmtop(None))
    trajectory.write_text("trajectory")
    fake._frames[trajectory.resolve()] = 2

    rmsd(
        top,
        trajectory,
        sele="@CA",
        ref_structure="self",
        ref_frame=1,
        name="quoted",
        out_dir=work,
        executor=fake,
    )

    script = (work / "quoted.in").read_text()
    dat = work / "quoted.dat"
    assert f'parm "{top.name}"' in script
    assert f'trajin "{trajectory.as_posix()}"' in script
    assert f'out "{dat.name}"' in script


def test_experiment_rmsd_persists_and_returns_standard_table(tmp_path):
    experiment, _fake, _context = populated_experiment(tmp_path, repeats=1)
    frame = experiment.rmsd()
    dat = (
        experiment.layout.system("protein").analysis_dir
        / "rmsd"
        / "sim01_@CA_self1.dat"
    )

    assert dat.exists()
    assert list(frame) == ["Frame", "Time (ns)", "RMSD (A)"]
    pd.testing.assert_frame_equal(frame, read_dat(dat))


def test_rmsd_reference_filename_uses_full_reference_stem(tmp_path):
    experiment, _fake, _context = populated_experiment(tmp_path, repeats=1)
    reference = experiment.layout.system("protein").solvated_pdb

    result = experiment.rmsd(
        sele="::A:1@CA",
        ref_structure=reference,
        ref_frame=1,
    )

    token = "%3A%3AA%3A1@CA" if os.name == "nt" else "::A:1@CA"
    assert result.attrs["dat_path"].name == f"sim01_{token}_system1.dat"


def test_single_simulation_selector_returns_dataframe_directly(tmp_path):
    experiment, _fake, _context = populated_experiment(tmp_path, repeats=2)
    result = experiment.rmsd(subjects={"protein": [2]})
    assert isinstance(result, pd.DataFrame)


def test_one_simulation_experiment_returns_dataframe_without_subjects(tmp_path):
    experiment, _fake, _context = populated_experiment(tmp_path, repeats=1)
    assert isinstance(experiment.rmsd(), pd.DataFrame)


def test_all_raw_analysis_temporary_directories_are_cleaned(tmp_path):
    fake = FakeExecutor()
    top = tmp_path / "system.prmtop"
    trajectory = tmp_path / "prod.nc"
    top.write_text(fake._fake_prmtop(None))
    trajectory.write_text("trajectory")
    fake._frames[trajectory.resolve()] = 2
    temporary_root = Path(tempfile.gettempdir())
    before = {path.resolve() for path in temporary_root.glob("prowaps_*")}

    results = (
        rmsd(
            top,
            trajectory,
            sele="@CA",
            ref_structure="self",
            ref_frame=1,
            name="temporary_rmsd",
            executor=fake,
        ),
        distance(
            top,
            trajectory,
            sele_list=["@1", "@2"],
            name="temporary_distance",
            executor=fake,
        ),
        dihedral(
            top,
            trajectory,
            sele_list=["@1", "@2", "@3", "@4"],
            name="temporary_dihedral",
            executor=fake,
        ),
    )

    assert all(len(result) == 2 for result in results)
    after = {path.resolve() for path in temporary_root.glob("prowaps_*")}
    assert after == before
