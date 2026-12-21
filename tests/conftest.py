from pathlib import Path

import pytest

from prowaps import Experiment
from prowaps.testing import FakeExecutor


@pytest.fixture
def tmp(tmp_path: Path) -> Path:
    return tmp_path


PDB = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
    "ATOM      2  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
    "ATOM      3  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
    "ATOM      4  O   ALA A   1       0.000   0.000   0.000  1.00  0.00           O\n"
)


def populated_experiment(
    tmp_path: Path,
    *,
    subjects=("protein",),
    repeats=3,
    duration_ns=0.2,
):
    source = tmp_path / "pdbs"
    source.mkdir(parents=True)
    for system in subjects:
        (source / f"{system}.pdb").write_text(PDB)
    fake = FakeExecutor()
    experiment = Experiment(tmp_path / "experiment", executor=fake)
    experiment.tleap(source)
    created = experiment.runMD(repeats=repeats, duration_ns=duration_ns)
    return experiment, fake, created
