"""Opt-in smoke test against a locally installed cpptraj and real simulation data."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from prowaps.cpptraj import rmsd


@pytest.mark.cpptraj
def test_cpptraj_rmsd_with_paths_containing_spaces(tmp_path):
    if shutil.which("cpptraj") is None:
        pytest.skip("cpptraj is not on PATH")
    try:
        top = Path(os.environ["PROWAPS_CPPTRAJ_TOP"]).expanduser()
        trajectory = Path(os.environ["PROWAPS_CPPTRAJ_TRAJ"]).expanduser()
    except KeyError:
        pytest.skip("set PROWAPS_CPPTRAJ_TOP and PROWAPS_CPPTRAJ_TRAJ to run this test")
    if not top.is_file() or not trajectory.is_file():
        pytest.skip("configured cpptraj topology or trajectory does not exist")

    work = tmp_path / "prowaps cpptraj smoke"
    work.mkdir()
    copied_top = work / top.name
    copied_trajectory = work / trajectory.name
    shutil.copy2(top, copied_top)
    shutil.copy2(trajectory, copied_trajectory)

    result = rmsd(
        copied_top,
        copied_trajectory,
        sele="@CA",
        ref_structure="self",
        ref_frame=1,
        name="rmsd",
        out_dir=work,
    )

    assert not result.empty
    assert {"#Frame", "rmsd_calc"} <= set(result.columns)


@pytest.mark.cpptraj
def test_real_concatenation_coordinates(tmp_path):
    if shutil.which("cpptraj") is None:
        pytest.skip("cpptraj is not on PATH")
    netcdf = pytest.importorskip("netCDF4")
    import numpy as np

    from prowaps.cpptraj import concatenate

    system = Path(__file__).resolve().parents[2] / "examples" / "eg_exp03" / "1qys"
    prod = system / "sim01" / "prod.nc"
    ext = system / "sim01" / "ext1.nc"
    if not prod.is_file() or not ext.is_file():
        pytest.skip("example trajectories unavailable")
    out = concatenate(
        system / "build" / "system.prmtop",
        {prod: [500, 1, 1], ext: [1, 2]},
        out_dir=tmp_path,
    )
    with (
        netcdf.Dataset(out) as result,
        netcdf.Dataset(prod) as a,
        netcdf.Dataset(ext) as b,
    ):
        expected = np.stack(
            [a["coordinates"][j] for j in (499, 0, 0)]
            + [b["coordinates"][j] for j in (0, 1)]
        )
        np.testing.assert_allclose(result["coordinates"][:], expected, atol=1e-5)
