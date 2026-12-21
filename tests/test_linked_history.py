import pytest
from conftest import populated_experiment

from prowaps import Experiment
from prowaps import bools as B
from prowaps.testing import FakeExecutor


def test_history(tmp_path):
    e, _, _ = populated_experiment(tmp_path, repeats=2, duration_ns=1)
    e.log.add("trial")
    target = {"protein": [1]}
    df = e.rmsd(subjects=target)
    old = df.copy()
    assert isinstance(
        B.is_stable(
            df,
            ns_window=[0.2, 0.6],
            slope_tolerance=100,
            drift_tolerance=100,
            noise_tolerance=100,
        ),
        bool,
    )
    stable = e.bools[df.attrs["bool_id"]]
    assert stable.values == {"protein/sim01": True}
    B.is_inrange(df, less_than=100, write=True)
    B.is_inrange(old, greater_than=-1, write=True)
    low = e.bools[old.attrs["bool_id"]]
    assert len(low.analysis.results["protein/sim01"].load().columns) == 5
    with pytest.raises(ValueError, match="transformed"):
        B.is_inrange(df.iloc[1:], less_than=1)
    joined = stable & low
    assert e.concatenate(bools=joined, dry_run=True)["count"] == 21
    assert e.concatenate(bools=~stable, value=False, dry_run=True)["count"] == 21
    e.rmsd(subjects=target)
    assert any(r.get("repeat_of") for r in e.log.records())
    new = Experiment(e.layout.root, executor=FakeExecutor())
    info = new.info()
    sim = info.systems["protein"].simulations["sim01"]
    assert info.simulations[sim.id] is info.analyses["rmsd01"].simulations[sim.id]
    assert len(sim.analyses) == 2
    assert info.bools[stable.id].analysis is info.analyses["rmsd01"]
    concat = new.concatenate(bools=info.bools[stable.id])
    assert concat.components[sim.id] == list(range(10, 31))
    assert concat.frame(1)["frame"] == 10
    child = new.concatenate(concatenations=[concat], frames=[4, 1, 1])
    assert child.components[sim.id] == [13, 10, 10]
    assert child.id in new.info().simulations[sim.id].concatenations
    assert child.id in new.concatenations[concat.id].children
    table = child.rmsd()
    assert len(table) == 3 and "Time (ns)" not in table
    assert B.is_inrange(table, less_than=9).all()
    with pytest.raises(ValueError, match="continuous"):
        B.is_stable(table)
    with pytest.raises(ValueError):
        new.concatenate(subjects=target, frames=[0])
    with pytest.raises(ValueError):
        new.concatenate(subjects=target, frames=[51])


def test_stripping_extension_and_multiple_systems(tmp_path):
    e, _, _ = populated_experiment(
        tmp_path, subjects=("one", "two"), repeats=1, duration_ns=0.4
    )
    strip = e.strip()
    assert strip.id == "strip01"
    target = {"one": [1]}
    e.rmsd(subjects=target)
    assert e.analyses["rmsd01"].results["one/sim01"].trajectory.kind == "strip"
    e.rmsd(subjects=target, source="original")
    assert e.analyses["rmsd02"].results["one/sim01"].trajectory.kind == "original"
    assert len(e.concatenate(frames=[3, 1, 3]).frames) == 6
    e.extend(subjects=target, ns=0.2)
    assert e.info(target).single().source.kind == "original"
    c = e.concatenate(frames={"one/sim01": [20, 21]})
    assert c.frame(2)["local"] == 1
    assert c.frame(2)["file"].endswith("ext1.nc")


def test_nonmatching_frames_and_topologies(tmp_path):
    from prowaps import catalogue_from_experiment

    e, _, _ = populated_experiment(
        tmp_path, subjects=("one", "two"), repeats=1, duration_ns=1
    )
    first = e.strip(subjects="one")
    pair = first.results["one/sim01"]
    assert (
        pair.output.topology.atom_count
        == len(pair.retained_atoms)
        < pair.input.topology.atom_count
    )
    with pytest.raises(ValueError, match="incompatible topology"):
        e.concatenate(frames=[1])
    assert not (e.layout.root / "concatenations").exists()
    with pytest.raises(ValueError):
        e.concatenate(frames=[True], source="original")
    subset = e.concatenate(frames=[3, 4, 5], source="original", subjects="one")
    assert subset.rmsd()["Time (ns)"].tolist() == pytest.approx([0.06, 0.08, 0.1])
    catalogue = catalogue_from_experiment(e.layout.root)
    assert any(d.simulation == subset.id for d in catalogue.all_dats())
    d = e.rmsd(subjects={"one": [1]})
    B.is_inrange(d, less_than=100, ns_window=[0.1, 0.4])
    b = e.bools[d.attrs["bool_id"]]
    B.is_inrange(d, less_than=100, ns_window=[0.6, 1])
    with pytest.raises(ValueError, match="common"):
        b | e.bools[d.attrs["bool_id"]]
    with pytest.raises(ValueError, match="no matching"):
        e.concatenate(bools=b, value=False)
    assert e.concatenate(bools=b, stride=3, dry_run=True)["count"] == 6
    with pytest.raises(TypeError):
        e.info().simulations["bad"] = None


def test_raw_trajectory_and_repeat_after_extension(tmp_path):
    from prowaps import cpptraj

    e, fake, _ = populated_experiment(tmp_path, repeats=1, duration_ns=1)
    sim = e.layout.sims()[0]
    output = cpptraj.concatenate(
        sim.topology,
        {sim.prod_traj: [5, 1, 2, 2]},
        out_dir=tmp_path / "raw example",
        executor=fake,
    )
    assert output.is_file()
    lines = [
        line.split()[-2:]
        for line in output.with_suffix(".in").read_text().splitlines()
        if line.startswith("trajin")
    ]
    assert lines == [["5", "5"], ["1", "2"], ["2", "2"]]
    e.rmsd()
    e.extend(subjects="protein", ns=0.4)
    e.rmsd()
    assert e.analyses["rmsd02"].command["repeat_of"] is None
    assert e.analyses["rmsd01"].load()["protein/sim01"].shape[0] == 50
    assert e.analyses["rmsd02"].load()["protein/sim01"].shape[0] == 70


def test_allocations_and_failure_history(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from conftest import PDB

    from prowaps import BuildAggregateError

    class Failing(FakeExecutor):
        def run(self, argv, **kwargs):
            if argv[0] == "tleap":
                raise RuntimeError("deliberate failure")
            return super().run(argv, **kwargs)

    source = tmp_path / "bad.pdb"
    source.write_text(PDB)
    e = Experiment(tmp_path / "experiment", executor=Failing())
    with pytest.raises(BuildAggregateError):
        e.pdb2prmtop(source)
    assert e.info().builds["build01"].quarantine.is_dir()
    e.executor = FakeExecutor()
    e.tleap(source)
    e.runMD(duration_ns=0.4)
    with ThreadPoolExecutor(2) as pool:
        frames = list(pool.map(lambda _: e.rmsd(), range(2)))
    assert len({t.attrs["analysis_id"] for t in frames}) == 2
    cmd = e.analyses["rmsd02"].command
    assert e.log[cmd["repeat_of"]]["command_id"] == "rmsd01"


def test_explicit_prepared_retry(tmp_path, monkeypatch):
    from conftest import PDB

    class Retry(FakeExecutor):
        tleap_calls = 0

        def run(self, argv, **kwargs):
            if argv[0] == "tleap":
                self.tleap_calls += 1
                if self.tleap_calls == 1:
                    raise RuntimeError("bad record")
            return super().run(argv, **kwargs)

    source = tmp_path / "sample.pdb"
    source.write_text("REMARK remove this record\n" + PDB)
    e = Experiment(tmp_path / "retry", executor=Retry())
    from prowaps.pdbtools.prep import DELETE

    monkeypatch.setattr(
        e, "pdb_check", lambda *args, **kw: {"sample": [(1, DELETE, "")]}
    )
    e.tleap(source, overwrite=True)
    assert e.executor.tleap_calls == 2
    i = e.info()
    assert i.builds["build01"].status == "failed"
    assert i.builds["build02"].preparation
    assert i.systems["sample"].original_pdb == source
    assert i.systems["sample"].active_build.ff == "ff14SB"


def test_frame_windows_and_replay_after_extension(tmp_path):
    e, _, _ = populated_experiment(tmp_path, repeats=1, duration_ns=1)
    table = e.rmsd()
    assert B.is_inrange(table, less_than=100, ns_window=[0.21, 0.41], fraction=0.9)
    result = e.bools[table.attrs["bool_id"]]
    e.extend(subjects="protein", ns=0.2)
    assert e.concatenate(bools=result, dry_run=True)["count"] == 10
    assert result.analysis.results["protein/sim01"].rows == 50
    assert e.info().single().duration_ns == pytest.approx(1.2)
    with pytest.raises(ValueError, match="no matching"):
        e.concatenate(bools=result, value=False, dry_run=True)
