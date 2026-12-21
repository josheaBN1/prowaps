from __future__ import annotations

import os
from pathlib import Path

import pytest

from conftest import PDB
from prowaps import Experiment
from prowaps.pdbtools import pdb_edit_line, pdb_extract_info
from prowaps.experiment.build import ExperimentBuild
from prowaps.experiment.info import SystemInfo
from prowaps.experiment import SystemInfo as LinkedSystemInfo
from prowaps.experiment.selection import convert_sele
from prowaps.MD._numbering import _validate_restored_artifacts
from prowaps.MD.prmtop import read_prmtop_flag
from prowaps.testing import FakeExecutor


def _two_chain_info() -> SystemInfo:
    return SystemInfo(
        "two-chain",
        ["::A:-2", "::A:5B", "::A:10", "::B:-2", "::B:5B", "::B:10"],
        list(range(1, 9)),
    )


def _identified_source() -> str:
    """Two residues with gaps, chains, an insertion code, and high PDB IDs."""
    first = PDB.splitlines()
    second = PDB.splitlines()
    result: list[str] = []
    for lines, fields in (
        (first, ((13, "B", 5, "B", "ALA"), (29, "B", 5, "B", "ALA"), (41, "B", 5, "B", "ALA"), (53, "B", 5, "B", "ALA"))),
        (second, ((99996, "C", 9999, "", "GLY"), (99997, "C", 9999, "", "GLY"), (99998, "C", 9999, "", "GLY"), (99999, "C", 9999, "", "GLY"))),
    ):
        for line, (serial, chain, number, icode, residue) in zip(lines, fields, strict=True):
            for feature, value in (
                ("atom_number", serial),
                ("chain_id", chain),
                ("residue_number", number),
                ("insertion_code", icode),
                ("residue_name", residue),
            ):
                line = pdb_edit_line(line, feature, value)
                assert line is not None
            result.append(line)
    return "\n".join(result) + "\n"


def _residue_id(pdb: str, *, name: str, chain: str, number: int, icode: str = "") -> str:
    lines: list[str] = []
    for line in pdb.splitlines():
        for feature, value in (
            ("residue_name", name),
            ("chain_id", chain),
            ("residue_number", number),
            ("insertion_code", icode),
        ):
            line = pdb_edit_line(line, feature, value)
            assert line is not None
        lines.append(line)
    return "\n".join(lines) + "\n"


def test_original_pdb_selection_conversion_handles_ranges_boolean_distance_and_wildcards():
    info = _two_chain_info()

    assert convert_sele("::B:5B-10@CA", info) == ":5-6@CA"
    assert convert_sele("::A,B:-2-10", info) == ":1-6"
    assert convert_sele("(::A:5B@CA|::B:10@CB)<:5.0", info) == "(:2@CA|:6@CB)<:5.0"
    assert convert_sele("::A:?0@CA", info) == ":3@CA"
    assert convert_sele("@12|:*|::A", info) == "@12|:*|::A"


def test_original_pdb_selection_conversion_rejects_ambiguous_forms():
    info = _two_chain_info()
    with pytest.raises(ValueError, match="requires ::CHAIN"):
        convert_sele(":10", info)
    with pytest.raises(ValueError, match="mixes numeric"):
        convert_sele("::A:5B,ALA", info)
    with pytest.raises(ValueError, match="deprecated"):
        convert_sele("::A:;5", info)
    with pytest.raises(ValueError, match="duplicate"):
        convert_sele("::A:1", SystemInfo("duplicate", ["::A:1", "::A:1"], [1, 2]))
    with pytest.raises(ValueError, match="not mapped"):
        convert_sele("::A:999", info)
    with pytest.raises(ValueError, match="ambiguous"):
        convert_sele(":1", SystemInfo("mixed", [":1", "::A:1"], [1, 2]))


def test_chainless_original_pdb_selection_conversion_is_allowed():
    info = SystemInfo("chainless", [":-2", ":4", ":10"], [1, 2, 3, 4])
    assert convert_sele(":-2-4@CA", info) == ":1-2@CA"
    assert convert_sele(":?0", info) == ":3"


def test_info_exposes_scalar_and_multi_system_residue_maps(tmp_path: Path):
    sources = tmp_path / "pdbs"
    sources.mkdir()
    (sources / "one.pdb").write_text(PDB)
    (sources / "two.pdb").write_text(PDB.replace("ALA A", "ALA B"))
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(sources)

    scalar = experiment.info("one").system
    assert isinstance(scalar, LinkedSystemInfo)
    assert scalar.opdb_reslist == ["::A:1"]
    assert scalar.ind1_reslist == list(range(1, 16))
    multiple = experiment.info().system
    assert list(multiple) == ["one", "two"]
    assert multiple["two"].opdb_reslist == ["::B:1"]


def test_numbering_validation_allows_a_prmtop_without_chain_ids(tmp_path: Path):
    source = tmp_path / "chainless.pdb"
    source.write_text(
        "\n".join(
            pdb_edit_line(line, "chain_id", "") or line
            for line in PDB.splitlines()
        )
        + "\n"
    )
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    system = experiment.tleap(source)["chainless"]
    topology = system.topology
    text = topology.read_text()
    start = text.index("%FLAG RESIDUE_CHAINID")
    end = text.find("%FLAG ", start + 1)
    topology.write_text(text[:start] + (text[end:] if end != -1 else ""))

    _validate_restored_artifacts(topology, system.solvated_pdb)
    ExperimentBuild._validate_embedded_numbering(topology)


def test_analysis_converts_the_same_original_selection_for_each_system(tmp_path: Path):
    sources = tmp_path / "pdbs"
    sources.mkdir()
    (sources / "one.pdb").write_text(_residue_id(PDB, name="ALA", chain="A", number=5))
    (sources / "two.pdb").write_text(
        _residue_id(PDB, name="ALA", chain="A", number=1)
        + _residue_id(PDB, name="GLY", chain="A", number=5)
    )
    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    experiment.tleap(sources)
    experiment.runMD(repeats=1, duration_ns=0.1)

    experiment.rmsd(sele="::A:5@CA")

    one_script = next((experiment.layout.system("one").analysis_dir / "rmsd").glob("*.in"))
    two_script = next((experiment.layout.system("two").analysis_dir / "rmsd").glob("*.in"))
    token = "%3A%3AA%3A5@CA" if os.name == "nt" else "::A:5@CA"
    assert token in one_script.name
    assert token in two_script.name
    assert ":1@CA" in one_script.read_text()
    assert ":2@CA" in two_script.read_text()
    comment = "# selection converted from original-PDB numbering '::A:5@CA' to cpptraj 1-indexed numbering"
    assert comment in one_script.read_text()
    assert comment in two_script.read_text()

    experiment.distance(sele_list=["::A:5@CA", "@1"])
    distance_script = next((experiment.layout.system("one").analysis_dir / "distance").glob("*.in"))
    assert (
        "# selection converted from original-PDB numbering ['::A:5@CA', '@1'] "
        "to cpptraj 1-indexed numbering"
    ) in distance_script.read_text()


def test_experiment_pdb2prmtop_filters_and_restores_build_outputs(tmp_path: Path):
    sources = tmp_path / "pdbs"
    sources.mkdir()
    (sources / "one.pdb").write_text(PDB)
    (sources / "two.pdb").write_text(PDB.replace("ALA A", "ALA B"))
    fake = FakeExecutor()
    experiment = Experiment(tmp_path / "experiment", executor=fake)

    selected = experiment.pdb2prmtop(sources, subjects="two", report=False)
    assert list(selected) == ["two"]
    system = selected["two"]
    assert system.topology.parent == experiment.layout.system("two").build_dir
    assert system.solvated_pdb.name == "system.pdb"
    assert not (system.solvated_pdb.parent / "system_solbox.pdb").exists()
    assert read_prmtop_flag(system.topology, "RESIDUE_NUMBER")
    assert read_prmtop_flag(system.topology, "RESIDUE_CHAINID")


def test_experiment_pdb2prmtop_restores_pdb_identifiers_and_uses_hybrid36_for_additions(tmp_path: Path):
    source = tmp_path / "identified.pdb"
    source.write_text(_identified_source())

    experiment = Experiment(tmp_path / "experiment", executor=FakeExecutor())
    system = experiment.pdb2prmtop(source, report=False)["identified"]
    lines = system.solvated_pdb.read_text().splitlines()
    atom_lines = [line for line in lines if line.startswith(("ATOM", "HETATM"))]
    serials = [pdb_extract_info(line, "atom_number") for line in atom_lines]

    assert serials[:5] == [13, 29, 41, 53, 100000]
    assert serials[5:10] == [99996, 99997, 99998, 99999, 100001]
    assert serials[10:] == list(range(100002, 100002 + len(serials[10:])))
    assert atom_lines[4][6:11] == "A0000"
    assert atom_lines[10][22:26] == "A000"
    assert all(len(line) == 80 for line in atom_lines)

    assert [pdb_extract_info(line, "chain_id") for line in atom_lines[:5]] == ["B"] * 5
    assert [pdb_extract_info(line, "residue_number") for line in atom_lines[:5]] == [5] * 5
    assert [pdb_extract_info(line, "insertion_code") for line in atom_lines[:5]] == ["B"] * 5
    assert [pdb_extract_info(line, "chain_id") for line in atom_lines[5:10]] == ["C"] * 5
    assert [pdb_extract_info(line, "residue_number") for line in atom_lines[5:10]] == [9999] * 5
    assert all(pdb_extract_info(line, "chain_id") is None for line in atom_lines[10:])
    assert [pdb_extract_info(line, "residue_number") for line in atom_lines[10:]] == list(
        range(10000, 10000 + len(atom_lines[10:]))
    )

    assert read_prmtop_flag(system.topology, "RESIDUE_NUMBER") == list(
        range(5, 6)
    ) + [9999] + list(range(10000, 10014))
    assert read_prmtop_flag(
        system.topology,
        "RESIDUE_CHAINID",
        preserve_empty=True,
    ) == ["B", "C"] + [""] * 14
