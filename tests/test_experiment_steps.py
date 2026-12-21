from __future__ import annotations

import inspect
import json

import pytest

from conftest import PDB, populated_experiment
from prowaps import Experiment, tleap
from prowaps.core import LayoutError
from prowaps.experiment.experiment import LAYOUT_VERSION
from prowaps.MD import PREPROD_PRESETS, read_prmtop_flag
from prowaps.testing import FakeExecutor


def test_clean_break_layout_and_exact_artifact_roles(tmp_path):
    experiment, _fake, created = populated_experiment(tmp_path, repeats=2)
    system = experiment.layout.system("protein")
    assert LAYOUT_VERSION == 5
    assert created == {"protein": [1, 2]}
    assert system.prepared_source.read_text() == PDB
    assert system.prepared_source == system.build_dir / "protein.pdb"
    assert system.solvated_pdb == system.build_dir / "system.pdb"
    assert system.is_built
    assert read_prmtop_flag(system.topology, "RESIDUE_NUMBER")
    assert read_prmtop_flag(system.topology, "RESIDUE_CHAINID")
    assert not list(system.build_dir.glob("*.resmap.json"))
    assert {path.name for path in system.build_dir.iterdir()} == {
        "protein.pdb",
        "system.prmtop",
        "system.inpcrd",
        "system.pdb",
        "system.tleap.in",
        "system.leap.log",
    }


def test_exact_presets_and_per_simulation_preprod_then_production(tmp_path):
    assert set(PREPROD_PRESETS) == {"RBsimple", "RBrigour"}
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=2)
    sim = experiment.layout.system("protein").sim("sim01")
    assert (sim.dir / "preprod_RBsimple_01_min.in").exists()
    assert (sim.dir / "preprod_RBsimple_02_md.in").exists()
    assert (sim.dir / "prod.nc").exists()

    events = [
        (record["simulation"], record["event"])
        for record in experiment.log.records()
        if record.get("simulation") is not None
    ]
    assert events.index(("sim01", "production_completed")) < events.index(
        ("sim02", "preprod_started")
    )


def test_experiment_json_is_only_recovery_json(tmp_path):
    experiment, _fake, _created = populated_experiment(tmp_path, repeats=1)
    relative = {
        path.relative_to(experiment.layout.root).as_posix()
        for path in experiment.layout.root.rglob("*.json")
    }
    assert relative == {"experiment.json"}
    records = list(experiment.log.records())
    assert records and all("timestamp" in record for record in records)


@pytest.mark.parametrize("legacy", ["sim_01", "sim_10ns_1"])
def test_legacy_sim_names_are_rejected_before_writing(legacy, tmp_path):
    root = tmp_path / "legacy"
    (root / "protein" / legacy).mkdir(parents=True)
    with pytest.raises(LayoutError, match="sim01"):
        Experiment(root)
    assert not (root / "experiment.log").exists()


def test_old_layout_version_and_index_are_rejected_before_writing(tmp_path):
    root = tmp_path / "legacy-version"
    root.mkdir()
    (root / "experiment.json").write_text(json.dumps({"layout_version": 4}))
    with pytest.raises(LayoutError, match="version"):
        Experiment(root)
    root2 = tmp_path / "legacy-index"
    root2.mkdir()
    (root2 / "experiment.index.jsonl").write_text("{}\n")
    with pytest.raises(LayoutError, match="not migrated"):
        Experiment(root2)
    assert not (root2 / "experiment.log").exists()


def test_public_analysis_selection_is_subjects_only():
    daughters = (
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
    )
    methods = [Experiment.rmsd, Experiment.distance, Experiment.dihedral]
    methods.extend(getattr(Experiment, name) for name in daughters)
    for method in methods:
        params = inspect.signature(method).parameters
        assert "subjects" in params
        assert not ({"systems", "sims", "targets"} & set(params))
    assert "sele_list" in inspect.signature(Experiment.distance).parameters
    assert "sele" in inspect.signature(Experiment.distance).parameters
    assert "atom_masks" not in inspect.signature(Experiment.distance).parameters
    assert "sele_list" in inspect.signature(Experiment.dihedral).parameters
    assert "sele" in inspect.signature(Experiment.chi).parameters
    assert "residue" not in inspect.signature(Experiment.chi).parameters


def test_original_preferred_and_explicit_prepared_filename_preserved(tmp_path):
    source = tmp_path / "protein.pdb"
    source.write_text(PDB)
    prepared = tmp_path / "protein_trdy.pdb"
    prepared.write_text(PDB.replace("ALA", "GLY"))
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(tmp_path)
    built_source = experiment.layout.system("protein").prepared_source
    assert built_source.name == "protein.pdb"
    assert built_source.read_text() == source.read_text()
    experiment.tleap(prepared,force=True)
    built_source=experiment.layout.system("protein").prepared_source
    assert built_source.name == "protein_trdy.pdb"
    assert built_source.read_text() == prepared.read_text()


def test_input_name_collision_gets_input_prefix(tmp_path):
    source = tmp_path / "system.pdb"
    source.write_text(PDB)
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(source)
    system = experiment.layout.system("system")
    assert system.prepared_source.name == "input_system.pdb"
    assert system.solvated_pdb.name == "system.pdb"


def test_build_entry_points_expose_the_same_scientific_tleap_options():
    scientific = {
        "ff",
        "solvent_ff",
        "solvent_coords",
        "solvent_geometry",
        "ion_frcmod",
        "ion1",
        "ion2",
        "library",
        "extra_lib_dirs",
    }
    assert scientific <= set(inspect.signature(tleap).parameters)
    assert scientific <= set(inspect.signature(Experiment.tleap).parameters)
    combined = inspect.signature(Experiment.pdb2prmtop).parameters
    assert scientific <= set(combined)
    assert {
        "remove_atoms",
        "remove_records",
        "keep_model",
        "convert_res",
        "resolve_nonunique_resids",
        "keep_altloc",
    } <= set(combined)
    assert not any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in combined.values()
    )


@pytest.mark.parametrize(
    ("model", "coordinates"),
    [
        ("tip3p", "TIP3PBOX"),
        ("opc", "OPCBOX"),
        ("opc3", "OPC3BOX"),
        ("tip4pew", "TIP4PEWBOX"),
        ("spce", "SPCBOX"),
        ("fb3", "FB3BOX"),
        ("fb4", "FB4BOX"),
    ],
)
def test_tleap_model_paired_solvent_coordinates(tmp_path, model, coordinates):
    source = tmp_path / f"{model}.pdb"
    source.write_text(PDB)
    out = tmp_path / f"out-{model}"

    tleap(source, out, solvent_ff=model, executor=FakeExecutor())

    script = (out / f"{model}.tleap.in").read_text()
    assert f"source leaprc.water.{model}" in script
    assert f"solvateOct sys {coordinates} 10.0\n" in script


def test_tleap_geometry_ion_override_order_and_warnings(tmp_path):
    source = tmp_path / "protein.pdb"
    source.write_text(PDB)
    out = tmp_path / "out"

    with pytest.warns(UserWarning) as caught:
        tleap(
            source,
            out,
            solvent_ff="spce",
            solvent_coords="TIP3PBOX",
            solvent_geometry=("Box", 8, 0.8),
            ion_frcmod="frcmod.ions1lm_1264_tip3p",
            executor=FakeExecutor(),
        )
    assert any("does not match" in str(warning.message) for warning in caught)
    assert any("appears parameterised" in str(warning.message) for warning in caught)

    script = (out / "protein.tleap.in").read_text()
    water = script.index("source leaprc.water.spce")
    override = script.index("loadAmberParams frcmod.ions1lm_1264_tip3p")
    loadpdb = script.index("sys = loadpdb")
    assert water < override < loadpdb
    assert "solvateBox sys TIP3PBOX 8.0 0.8" in script


@pytest.mark.parametrize(
    "geometry",
    [("Oct", 0), ("Shell", 10), ("Oct", 10, 0), ("Oct",)],
)
def test_tleap_rejects_invalid_solvent_geometry(tmp_path, geometry):
    source = tmp_path / "protein.pdb"
    source.write_text(PDB)
    with pytest.raises(ValueError, match="solvent_geometry"):
        tleap(
            source,
            tmp_path / "out",
            solvent_geometry=geometry,
            executor=FakeExecutor(),
        )


def test_tleap_loads_only_used_residue_library_files_before_loadpdb(tmp_path):
    library_dir = tmp_path / "library with spaces"
    library_dir.mkdir()
    (library_dir / "LIG.lib").write_text(
        "!entry.LIG.unit.atoms table  str name  str type\n"
        ' "C1" "CT"\n'
    )
    (library_dir / "LIG.frcmod").write_text("remark ligand\n")
    (library_dir / "UNU.lib").write_text("!entry.UNU.unit.atoms table\n")
    ligand = PDB.replace("ATOM  ", "HETATM").replace("ALA", "LIG")
    source = tmp_path / "ligand.pdb"
    source.write_text(ligand)
    out = tmp_path / "out"

    tleap(source, out, extra_lib_dirs=(library_dir,), executor=FakeExecutor())

    script = (out / "ligand.tleap.in").read_text()
    assert f'loadoff "{(library_dir / "LIG.lib").resolve().as_posix()}"' in script
    assert f'loadAmberParams "{(library_dir / "LIG.frcmod").resolve().as_posix()}"' in script
    assert "UNU.lib" not in script
    assert script.index("loadoff") < script.index("sys = loadpdb")
