from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from conftest import PDB, populated_experiment
from prowaps import (
    BuildAggregateError,
    Experiment,
    register_conditions,
    register_preprod,
)
from prowaps.experiment import SimulationRecord
from prowaps.MD import MDStage
from prowaps.testing import FakeExecutor
import prowaps.bools as B


class FailingExecutor(FakeExecutor):
    def __init__(
        self,
        *,
        fail_tleap_for: set[str] | None = None,
        fail_amber_at: int | None = None,
    ) -> None:
        super().__init__()
        self.fail_tleap_for = fail_tleap_for or set()
        self.fail_amber_at = fail_amber_at
        self.amber_calls = 0

    def run(self, argv, *, cwd=None, check=True):
        tool = Path(str(argv[0])).name
        directory = Path(cwd) if cwd is not None else Path.cwd()
        if tool == "tleap" and directory.parent.name in self.fail_tleap_for:
            raise RuntimeError(f"deliberate tleap failure for {directory.parent.name}")
        if tool.startswith(("pmemd", "sander")):
            self.amber_calls += 1
            if self.amber_calls == self.fail_amber_at:
                raise RuntimeError("deliberate Amber failure")
        return super().run(argv, cwd=cwd, check=check)


class InterruptingExecutor(FakeExecutor):
    def run(self, argv, *, cwd=None, check=True):
        tool = Path(str(argv[0])).name
        if tool.startswith(("pmemd", "sander")):
            raise KeyboardInterrupt
        return super().run(argv, cwd=cwd, check=check)


def _source(directory: Path, name: str = "protein") -> Path:
    path = directory / f"{name}.pdb"
    path.write_text(PDB)
    return path


def test_complete_fake_executor_campaign(tmp_path):
    experiment, _fake, created = populated_experiment(tmp_path, repeats=2)
    assert created == {"protein": [1, 2]}

    rmsd = experiment.rmsd(subjects={"protein": [1]})
    distance = experiment.distance(
        sele_list=["@1", "@2"], subjects={"protein": [1]}
    )
    torsion = experiment.dihedral(
        sele_list=["@1", "@2", "@3", "@4"],
        subjects={"protein": [1]},
    )
    assert all(isinstance(value, pd.DataFrame) for value in (rmsd, distance, torsion))
    assert isinstance(B.is_inrange(rmsd, less_than=5), pd.Series)

    experiment.extend(subjects={"protein": [1]}, ns=0.1)
    assert experiment.info({"protein": [1]}).duration_ns == pytest.approx(0.3)


def test_build_attempts_every_pdb_and_raises_typed_aggregate(tmp_path):
    pdbs = tmp_path / "pdbs"
    pdbs.mkdir()
    _source(pdbs, "bad")
    _source(pdbs, "good")
    experiment = Experiment(
        tmp_path / "experiment",
        executor=FailingExecutor(fail_tleap_for={"bad"}),
    )

    with pytest.raises(BuildAggregateError) as caught:
        experiment.tleap(pdbs)

    assert caught.value.successful_systems == ("good",)
    assert [failure.system for failure in caught.value.failures] == ["bad"]
    assert caught.value.failures[0].quarantine.name == "build_failed"
    assert experiment.systems == ["good"]
    assert experiment.layout.system("good").is_built
    assert not experiment.layout.system("bad").is_built
    failed_input = caught.value.failures[0].quarantine / "system.tleap.in"
    assert "/build_failed/bad.pdb" in failed_input.read_text()
    assert ".build_pending_" not in failed_input.read_text()
    good_input = experiment.layout.system("good").tleap_input.read_text()
    assert "/build/good.pdb" in good_input
    assert ".build_pending_" not in good_input


def test_build_quarantine_suffix_and_force_build_atomicity(tmp_path):
    source = _source(tmp_path)
    fake = FailingExecutor()
    experiment = Experiment(tmp_path / "experiment", executor=fake)
    experiment.tleap(source)
    system = experiment.layout.system("protein")
    original = system.topology.read_bytes()

    experiment.tleap(source, force=True)
    assert "/build/protein.pdb" in system.tleap_input.read_text()
    assert ".build_pending_" not in system.tleap_input.read_text()

    fake.fail_tleap_for.add("protein")
    for expected in ("build_failed", "build_failed_02"):
        with pytest.raises(BuildAggregateError):
            experiment.tleap(source, force=True)
        assert (system.dir / expected).is_dir()
        assert system.topology.read_bytes() == original
        assert system.is_built


def test_build_system_filter_accepts_one_name_or_an_ordered_list(tmp_path):
    pdbs = tmp_path / "pdbs"
    pdbs.mkdir()
    _source(pdbs, "one")
    _source(pdbs, "two")
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())

    built = experiment.tleap(pdbs, subjects="two")
    assert list(built) == ["two"]
    built = experiment.tleap(pdbs, subjects=["one", "two"])
    assert list(built) == ["one", "two"]
    assert experiment.systems == ["one", "two"]


def test_numbering_system_selection_sync_and_extension_reopen(tmp_path):
    experiment, fake, _created = populated_experiment(
        tmp_path,
        subjects=("one", "two"),
        repeats=1,
        duration_ns=0.2,
    )
    created = experiment.runMD(
        subjects="two",
        repeats=2,
        duration_ns=0.3,
    )
    assert created == {"two": [2, 3]}
    assert experiment.layout.system("two").sim("sim03").prod_traj.exists()
    assert len(experiment.layout.system("one").sims()) == 1
    snapshot = experiment.info_legacy()
    assert list(snapshot.simulations) == ["one", "two"]
    assert list(snapshot.simulations["two"]) == ["sim01", "sim02", "sim03"]
    assert list(experiment.info_legacy("two").simulations) == ["sim01", "sim02", "sim03"]
    assert list(experiment.info_legacy({"two": [1, 3]}).simulations) == ["sim01", "sim03"]
    with pytest.raises(ValueError, match="exactly one"):
        _ = snapshot.duration_ns

    extended = experiment.extend(subjects={"two": [2]}, ns=0.4)
    assert extended == {"two": [2]}
    assert experiment.info({"two": [2]}).duration_ns == pytest.approx(0.7)
    single = experiment.info_legacy({"two": [2]})
    assert isinstance(single.simulations, SimulationRecord)
    assert single.as_dict()["simulations"]["duration_ns"] == pytest.approx(0.7)

    reopened = Experiment(experiment.layout.root, executor=fake)
    record = reopened.info({"two": [2]})
    assert record.status == "completed"
    assert record.preprod == "RBsimple"
    assert record.prod == "default"
    assert record.duration_ns == pytest.approx(0.7)


def test_registered_protocols_are_resolved_before_runMD(tmp_path):
    register_preprod(
        "test_preprod_v5",
        [MDStage("minimise", "preprod_RBsimple_01_min.in", "min")],
    )
    register_conditions("test_conditions_v5", temp0=315.0, ntwx=5000)
    source = _source(tmp_path)
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(source)

    created = experiment.runMD(
        preprod="test_preprod_v5",
        production="test_conditions_v5",
        duration_ns=0.1,
    )

    assert created == {"protein": [1]}
    sim = experiment.layout.system("protein").sim("sim01")
    assert (sim.dir / "preprod_test_preprod_v5_01_min.in").is_file()
    assert "temp0=315.0" in (sim.dir / "prod.in").read_text()
    record = experiment.info({"protein": [1]}).single()
    assert record.preprod == "test_preprod_v5"
    assert record.prod == "test_conditions_v5"


@pytest.mark.parametrize(
    ("fail_at", "expected"),
    [(1, "failed_preprod"), (3, "failed_prod")],
)
def test_simulation_failures_are_logged_and_fail_fast(tmp_path, fail_at, expected):
    source = _source(tmp_path)
    fake = FailingExecutor(fail_amber_at=fail_at)
    experiment = Experiment(tmp_path / "experiment", executor=fake)
    experiment.tleap(source)

    with pytest.raises(RuntimeError, match="deliberate Amber failure"):
        experiment.runMD(duration_ns=0.1)

    assert experiment.info({"protein": [1]}).status == expected
    failure = [record for record in experiment.log.records() if record["event"] == "simulation_failed"]
    assert len(failure) == 1
    assert failure[0]["status"] == expected
    reopened = Experiment(experiment.layout.root, executor=fake)
    assert reopened.info({"protein": [1]}).status == expected


def test_keyboard_interrupt_records_the_active_phase_and_is_reraised(tmp_path):
    source = _source(tmp_path)
    experiment = Experiment(
        tmp_path / "experiment",
        executor=InterruptingExecutor(),
    )
    experiment.tleap(source)

    with pytest.raises(KeyboardInterrupt):
        experiment.runMD(duration_ns=0.1)

    assert experiment.info({"protein": [1]}).status == "failed_preprod"


def test_all_simulation_status_values_are_replayable(tmp_path):
    completed, _fake, _created = populated_experiment(tmp_path / "completed", repeats=1)
    assert completed.info({"protein": [1]}).status == "completed"

    source = _source(tmp_path, "manual")
    experiment = Experiment(tmp_path / "manual-experiment", executor=FakeExecutor())
    experiment.tleap(source)
    sim = experiment.layout.system("manual").make_sim(1)
    experiment.log.record(
        "production_started",
        "manual/sim01: started",
        system="manual",
        simulation=sim.name,
        phase="prod",
        presets={"preprod": "RBsimple", "production": "default"},
        status="in-progress",
        duration_ns=0.0,
    )
    assert experiment.info({"manual": [1]}).status == "in-progress"

    for index, status in ((2, "failed_preprod"), (3, "failed_prod")):
        failed = experiment.layout.system("manual").make_sim(index)
        experiment.log.record(
            "simulation_failed",
            f"{failed.key}: deliberate failure",
            system="manual",
            simulation=failed.name,
            phase="preprod" if status == "failed_preprod" else "prod",
            presets={"preprod": "RBsimple", "production": "default"},
            status=status,
            duration_ns=0.0,
        )

    selected = experiment.info({"manual": [1, 2, 3]}).simulations
    assert {record.status for record in selected.values()} == {
        "in-progress",
        "failed_preprod",
        "failed_prod",
    }
