"""Tests for the PDB reading/editing/checking layer.

No AmberTools needed: everything here is text in, text or a report out.

The atom lines are built by :func:`atom_line` below, which packs the columns
with an f-string rather than going through ``PDB_FIELDS``. That is deliberate
-- a fixture built from the table under test would agree with it no matter how
wrong the table was.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from prowaps.core import PdbFormatError
from prowaps.pdbtools import (
    DELETE,
    is_atom_line,
    is_canonical,
    load_libraries,
    pdb_check,
    pdb_convert_residues,
    pdb_edit_line,
    pdb_extract_info,
    pdb_remove_anisou,
    pdb_remove_hydrogens,
    pdb_select_altloc,
    pdb_select_model,
    pdb_strip_solvent,
    prep_pdb4tleap,
    read_residues,
    residue_template,
)
from prowaps.pdbtools.check import _check_one


def atom_line(
    *,
    record="ATOM",
    serial=1,
    name="CA",
    altloc=" ",
    resname="ALA",
    chain="A",
    resseq=1,
    icode=" ",
    x=0.0,
    y=0.0,
    z=0.0,
    occ=1.0,
    bfac=0.0,
    element="C",
) -> str:
    """One PDB ATOM/HETATM record, columns packed independently of the library."""
    # Atom names of one-character elements start in column 14, not 13.
    packed = f"{name:<4}" if len(name) >= 4 else (f" {name:<3}")
    return (
        f"{record:<6}{serial:>5} {packed}{altloc}{resname:>3} {chain}{resseq:>4}{icode}   "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{occ:>6.2f}{bfac:>6.2f}          {element:>2}"
    )


def write(path: Path, lines) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def residue_lines(resname, resseq, atoms, *, record="ATOM", chain="A", altloc=" ", start=1):
    return [
        atom_line(
            record=record,
            serial=start + i,
            name=atom,
            resname=resname,
            chain=chain,
            resseq=resseq,
            altloc=altloc,
            element=("H" if atom.startswith("H") and resname != "HEM" else atom[0]),
        )
        for i, atom in enumerate(atoms)
    ]


# ---------------------------------------------------------------------------
# lines.py -- the two primitives
# ---------------------------------------------------------------------------
def test_edit_and_extract_round_trip_every_field():
    line = atom_line()
    cases = {
        "record_type": "HETATM",
        "atom_number": 4321,
        "atom_name": "CB",
        "residue_name": "TRP",
        "chain_id": "B",
        "residue_number": 987,
        "insertion_code": "A",
        "x": -12.345,
        "y": 6.789,
        "z": 0.5,
        "occupancy": 0.75,
        "temp_factor": 34.5,
        "element": "N",
    }
    for feature, value in cases.items():
        edited = pdb_edit_line(line, feature, value)
        assert pdb_extract_info(edited, feature) == value, feature


def test_editing_one_field_disturbs_no_other():
    line = atom_line(name="CB", resname="TRP", chain="B", resseq=42, x=1.5, y=-2.5, z=3.5)
    before = {f: pdb_extract_info(line, f) for f in ("atom_name", "chain_id", "x", "y", "z")}

    edited = pdb_edit_line(line, "residue_number", 99)

    assert pdb_extract_info(edited, "residue_number") == 99
    for feature, value in before.items():
        assert pdb_extract_info(edited, feature) == value, feature


def test_atom_name_keeps_the_column_13_convention():
    """A one-character element's name starts in column 14, not 13.

    Right-justifying into the 4-column field (as the original script did)
    shifts ' CA ' to '  CA', which tleap reads as a different atom.
    """
    line = pdb_edit_line(atom_line(name="N"), "atom_name", "CA")
    assert line[12:16] == " CA "
    assert pdb_extract_info(line, "atom_name") == "CA"

    # Two-character elements genuinely do start in column 13.
    mercury = pdb_edit_line(atom_line(name="X", element="HG", record="HETATM"), "atom_name", "HG")
    assert mercury[12:16] == "HG  "


def test_non_atom_line_warns_with_line_number_and_prefix(caplog):
    line = "REMARK   2 RESOLUTION.    1.80 ANGSTROMS."
    with caplog.at_level(logging.WARNING):
        out = pdb_edit_line(line, "residue_name", "MET", line_number=17)

    assert out == line, "a non-atom line must come back untouched"
    message = caplog.text
    assert "line 17" in message
    assert repr(line[:10]) in message


def test_non_atom_line_raises_when_strict():
    with pytest.raises(PdbFormatError):
        pdb_edit_line("REMARK  x", "residue_name", "MET", strict=True)
    with pytest.raises(PdbFormatError):
        pdb_extract_info("REMARK  x", "residue_name", strict=True)


def test_unknown_feature_always_raises():
    """A typo is a bug in the caller, not a property of the file."""
    for strict in (False, True):
        with pytest.raises(ValueError, match="unknown PDB feature"):
            pdb_edit_line(atom_line(), "residue_nmae", "MET", strict=strict)


def test_delete_returns_none_and_bypasses_the_atom_line_check():
    """Deletion needs no knowledge of a line's columns, so it works on any line."""
    assert pdb_edit_line(atom_line(), delete=True) is None
    assert pdb_edit_line(atom_line(), DELETE) is None
    assert pdb_edit_line("ANISOU    1  N   ALA A   1", delete=True) is None
    assert pdb_edit_line("REMARK   2 RESOLUTION.", delete=True) is None


def test_no_feature_and_no_delete_raises():
    with pytest.raises(ValueError, match="feature is required"):
        pdb_edit_line(atom_line())


def test_blank_optional_field_is_none_but_blank_required_field_raises():
    bare = atom_line()[:66]  # truncated before the element column
    assert pdb_extract_info(bare, "element") is None
    assert pdb_extract_info(bare, "x") == 0.0

    no_coords = atom_line()[:30] + " " * 8 + atom_line()[38:]
    with pytest.raises(ValueError, match="required field 'x' is blank"):
        pdb_extract_info(no_coords, "x")


# ---------------------------------------------------------------------------
# edit.py -- the file-level editors
# ---------------------------------------------------------------------------
def test_remove_anisou_checks_the_record_column_not_a_substring(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        [
            "REMARK   3 ANISOU REFINEMENT WAS USED",
            atom_line(name="N"),
            "ANISOU    1  N   ALA A   1     1000   1000   1000",
            atom_line(serial=2, name="CA"),
        ],
    )
    out = pdb_remove_anisou(src)
    text = out.read_text()

    assert "REMARK   3 ANISOU" in text, "a REMARK mentioning ANISOU is not an ANISOU record"
    assert not any(line.startswith("ANISOU") for line in text.splitlines())


def test_strip_solvent_categories_and_metal_default(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA", "C", "O"])
        + residue_lines("HOH", 101, ["O"], record="HETATM")
        + residue_lines("NA", 102, ["NA"], record="HETATM")
        + residue_lines("GOL", 103, ["C1", "O1"], record="HETATM")
        + residue_lines("ZN", 104, ["ZN"], record="HETATM"),
    )
    out = pdb_strip_solvent(src)
    kept = {
        pdb_extract_info(line, "residue_name")
        for line in out.read_text().splitlines()
    }

    assert kept == {"ALA", "ZN"}, "metals are structural and must survive by default"


def test_strip_solvent_metals_opt_in_and_keep_escape_hatch(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA"])
        + residue_lines("ZN", 104, ["ZN"], record="HETATM")
        + residue_lines("HOH", 105, ["O"], record="HETATM"),
    )
    stripped = pdb_strip_solvent(src, tmp_path / "a.pdb", metals=True)
    assert {
        pdb_extract_info(line, "residue_name")
        for line in stripped.read_text().splitlines()
    } == {"ALA"}

    kept = pdb_strip_solvent(src, tmp_path / "b.pdb", metals=True, keep=["ZN"])
    assert {
        pdb_extract_info(line, "residue_name")
        for line in kept.read_text().splitlines()
    } == {"ALA", "ZN"}


def test_remove_hydrogens_spares_a_ligand_mercury_named_hg(tmp_path):
    """CYS HG is a hydrogen; a HETATM HG is mercury. Only the first goes."""
    src = write(
        tmp_path / "in.pdb",
        residue_lines("CYS", 1, ["N", "CA", "CB", "SG", "HG", "HA"])
        + [atom_line(record="HETATM", serial=99, name="HG", resname="HG", resseq=200, element="HG")],
    )
    out = pdb_remove_hydrogens(src)
    lines = out.read_text().splitlines()

    names = [
        (pdb_extract_info(line, "residue_name"), pdb_extract_info(line, "atom_name"))
        for line in lines
    ]
    assert ("CYS", "HG") not in names
    assert ("CYS", "HA") not in names
    assert ("HG", "HG") in names, "mercury is not a hydrogen"
    assert ("CYS", "SG") in names


def test_convert_residues_rewrites_mse_and_promotes_it_to_atom(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        [
            atom_line(record="HETATM", serial=1, name="N", resname="MSE", resseq=7, element="N"),
            atom_line(record="HETATM", serial=2, name="SE", resname="MSE", resseq=7, element="SE"),
        ],
    )
    out = pdb_convert_residues(src)
    lines = out.read_text().splitlines()

    assert all(pdb_extract_info(line, "record_type") == "ATOM" for line in lines)
    assert all(pdb_extract_info(line, "residue_name") == "MET" for line in lines)
    assert pdb_extract_info(lines[1], "atom_name") == "SD"
    assert pdb_extract_info(lines[1], "element") == "S"
    # The renamed atom must land where a sulfur belongs, not where selenium did.
    assert lines[1][12:16] == " SD "


def test_convert_residues_only_filter(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("MSE", 7, ["N", "SE"], record="HETATM"))
    with pytest.raises(ValueError, match="not in the conversion table"):
        pdb_convert_residues(src, tmp_path / "o.pdb", only=["XYZ"])

    out = pdb_convert_residues(src, tmp_path / "o2.pdb", only=["MSE"])
    assert pdb_extract_info(out.read_text().splitlines()[0], "residue_name") == "MET"


def test_inplace_rewrites_the_same_path_and_rejects_a_second_destination(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("ALA", 1, ["N"]) + residue_lines("HOH", 9, ["O"]))
    before = src.read_text()

    out = pdb_strip_solvent(src, inplace=True)
    assert out == src
    assert src.read_text() != before
    assert "HOH" not in src.read_text()

    with pytest.raises(ValueError, match="not both"):
        pdb_strip_solvent(src, tmp_path / "other.pdb", inplace=True)


def test_default_output_never_overwrites_the_input(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("ALA", 1, ["N"]) + residue_lines("HOH", 9, ["O"]))
    before = src.read_text()

    out = pdb_strip_solvent(src)

    assert out != src
    assert src.read_text() == before, "the default must leave the input alone"


def test_select_altloc_keeps_b_only_atoms_and_blanks_the_column(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        [
            atom_line(serial=1, name="CA", altloc="A", resseq=1, occ=0.6),
            atom_line(serial=2, name="CA", altloc="B", resseq=1, occ=0.4),
            # OD1 was modelled only as B -- keeping literally "A" would delete it.
            atom_line(serial=3, name="OD1", altloc="B", resseq=1, element="O"),
            atom_line(serial=4, name="N", resseq=1, element="N"),
        ],
    )
    out = pdb_select_altloc(src)
    lines = out.read_text().splitlines()

    kept = [
        (pdb_extract_info(line, "atom_name"), pdb_extract_info(line, "occupancy"))
        for line in lines
    ]
    assert ("CA", 0.6) in kept
    assert ("CA", 0.4) not in kept
    assert ("OD1", 1.0) in kept, "an atom with no A conformer must not vanish"
    assert all(pdb_extract_info(line, "alt_loc") is None for line in lines)


def test_select_model_keeps_one_and_passes_single_model_files_through(tmp_path):
    src = write(
        tmp_path / "nmr.pdb",
        ["MODEL        1", atom_line(serial=1, x=1.0), "ENDMDL",
         "MODEL        2", atom_line(serial=1, x=2.0), "ENDMDL"],
    )
    out = pdb_select_model(src)
    lines = [line for line in out.read_text().splitlines() if line.strip()]

    assert len(lines) == 1
    assert pdb_extract_info(lines[0], "x") == 1.0

    with pytest.raises(ValueError, match="model 5 not in"):
        pdb_select_model(src, tmp_path / "x.pdb", model=5)

    plain = write(tmp_path / "plain.pdb", [atom_line()])
    assert len(pdb_select_model(plain, tmp_path / "p.pdb").read_text().splitlines()) == 1


# ---------------------------------------------------------------------------
# residues.py -- the generated tables
# ---------------------------------------------------------------------------
def test_terminal_templates_carry_the_extra_atoms():
    assert "OXT" in residue_template("ALA", "C").heavy
    assert "OXT" not in residue_template("ALA", "").heavy
    assert {"H1", "H2", "H3"} <= residue_template("ALA", "N").hydrogens

    # N-terminal proline is the case worth pinning: its ring nitrogen is
    # secondary, so it has H2/H3 and no H1.
    proline = residue_template("PRO", "N")
    assert "H1" not in proline.hydrogens
    assert {"H2", "H3"} <= proline.hydrogens


def test_his_is_an_alias_not_a_unit():
    """ff14SB has no HIS unit; leaprc maps it to the neutral epsilon tautomer."""
    assert is_canonical("HIS")
    assert residue_template("HIS").name == "HIE"




# ---------------------------------------------------------------------------
# check.py -- the analysis (whitebox, via _check_one -- the internal report
# object pdb_check builds but does not return; see below for the
# public function's own contract).
# ---------------------------------------------------------------------------
def _messy_pdb(tmp_path: Path) -> Path:
    """One file carrying most of the problems tleap trips over."""
    lines = []
    lines += residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB", "H", "HA"], start=1)
    lines += residue_lines("MSE", 2, ["N", "CA", "C", "O", "CB", "SE"], record="HETATM", start=20)
    lines += residue_lines("GLY", 3, ["N", "CA", "C", "O", "OXT"], start=40)
    lines += ["TER"]
    lines += residue_lines("HOH", 101, ["O"], record="HETATM", start=60)
    lines += residue_lines("LIG", 201, ["C1", "C2", "N1"], record="HETATM", start=70)
    lines += ["ANISOU   1  N   ALA A   1     1000   1000   1000"]
    return write(tmp_path / "messy.pdb", lines)


def _report(pdb: Path, **kw):
    from prowaps.pdbtools.libraries import load_libraries as _load

    return _check_one(pdb, report=False, library=kw.pop("library", None) or _load())


def test_check_finds_each_class_of_problem(tmp_path):
    report = _report(_messy_pdb(tmp_path))
    kinds = {f.kind for f in report.findings}

    assert "unparameterised_residue" in kinds, "LIG has no parameters anywhere"
    assert "convertible_residue" in kinds, "MSE converts to MET"
    assert "solvent_atoms" in kinds
    assert "anisou" in kinds
    assert report.hydrogen_state == "partial", "ALA has hydrogens, GLY does not"
    assert not report.tleap_ready

    assert [str(r) for r in report.convertible] == ["A:MSE2"]
    assert [str(r) for r in report.ligands] == ["A:LIG201"]
    assert [str(r) for r in report.solvent] == ["A:HOH101"]


def test_check_reports_location_with_chain_and_number(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("LIG", 305, ["C1"], record="HETATM", chain="B"))
    report = _report(src)
    ligand = [f for f in report.findings if f.kind == "unparameterised_residue"][0]

    assert str(ligand.residue) == "B:LIG305"
    assert ligand.residue.chain == "B"
    assert ligand.residue.number == 305


def test_terminal_residue_is_not_flagged_for_its_terminal_atoms(tmp_path):
    """OXT is legal on the last residue of a chain and illegal in the middle."""
    ok = write(
        tmp_path / "ok.pdb",
        residue_lines("ALA", 1, ["N", "CA", "C", "O"], start=1)
        + residue_lines("GLY", 2, ["N", "CA", "C", "O", "OXT"], start=10),
    )
    assert not [f for f in _report(ok).findings if f.kind == "unexpected_atoms"]

    bad = write(
        tmp_path / "bad.pdb",
        residue_lines("ALA", 1, ["N", "CA", "C", "O", "OXT"], start=1)
        + residue_lines("GLY", 2, ["N", "CA", "C", "O"], start=10),
    )
    unexpected = [f for f in _report(bad).findings if f.kind == "unexpected_atoms"]
    assert len(unexpected) == 1
    assert str(unexpected[0].residue) == "A:ALA1"


def test_unexpected_atom_name_is_fatal(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB", "XX"]))
    finding = [f for f in _report(src).findings if f.kind == "unexpected_atoms"][0]

    assert finding.severity == "fatal"
    assert "XX" in finding.detail


def test_alt_locs_and_models_are_fatal(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        ["MODEL        1"]
        + [atom_line(serial=1, name="CA", altloc="A"), atom_line(serial=2, name="CA", altloc="B")]
        + ["ENDMDL", "MODEL        2", atom_line(serial=1, name="CA"), "ENDMDL"],
    )
    kinds = {f.kind: f.severity for f in _report(src).findings}

    assert kinds.get("models") == "fatal"
    assert kinds.get("alternate_locations") == "fatal"


def test_library_residue_is_not_reported_as_unparameterised(tmp_path):
    """A residue you have already parameterised must not be cried wolf about."""
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "LIG.lib").write_text(
        '!!index array str\n "LIG"\n'
        '!entry.LIG.unit.atoms table  str name  str type  int typex  int resx '
        ' int flags  int seq  int elmnt  dbl chg\n'
        ' "C1" "CT" 0 1 131072 1 6 0.0\n'
        ' "C2" "CT" 0 1 131072 2 6 0.0\n'
        ' "N1" "N" 0 1 131072 3 7 0.0\n'
    )
    (lib / "LIG.frcmod").write_text("remark goes here\n")

    src = write(tmp_path / "in.pdb", residue_lines("LIG", 1, ["C1", "C2", "N1"], record="HETATM"))
    library = load_libraries(search_path=[lib])
    assert "LIG" in library

    report = _report(src, library=library)
    kinds = {f.kind for f in report.findings}
    assert "unparameterised_residue" not in kinds
    assert "library_residue" in kinds
    assert report.tleap_ready


def test_library_residue_with_an_unknown_atom_is_still_fatal(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    (lib / "LIG.lib").write_text(
        '!entry.LIG.unit.atoms table  str name  str type  int typex  int resx '
        ' int flags  int seq  int elmnt  dbl chg\n'
        ' "C1" "CT" 0 1 131072 1 6 0.0\n'
    )
    src = write(tmp_path / "in.pdb", residue_lines("LIG", 1, ["C1", "ZZ"], record="HETATM"))

    report = _report(src, library=load_libraries(search_path=[lib]))
    finding = [f for f in report.findings if f.kind == "unexpected_atoms"][0]
    assert "ZZ" in finding.detail
    assert not report.tleap_ready


def test_an_unconverted_ncaa_is_fatal_even_though_it_is_fixable(tmp_path):
    """Knowing the cure does not make the file healthy.

    An MSE left as-is stops tleap with "Unknown residue", so the report must
    not call the structure ready. It is still *fixable*, which is the separate
    question a pre-processing step asks.
    """
    src = write(tmp_path / "in.pdb", residue_lines("MSE", 7, ["N", "CA", "C", "O", "CB", "SE"],
                                                   record="HETATM"))
    report = _report(src)

    assert not report.tleap_ready, "tleap would stop on the MSE"
    assert report.fixable, "but a conversion instruction resolves it"
    assert report.blocking == ()
    assert "planned edits should resolve" in report.summary()


def test_an_unparameterised_ligand_is_fatal_and_not_fixable(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("LIG", 1, ["C1"], record="HETATM"))
    report = _report(src)

    assert not report.tleap_ready
    assert not report.fixable, "no instruction invents parameters"
    assert [f.kind for f in report.blocking] == ["unparameterised_residue"]


def test_read_residues_groups_by_chain_and_insertion_code(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA"], chain="A", start=1)
        + residue_lines("GLY", 1, ["N", "CA"], chain="B", start=10)
        + [atom_line(serial=20, name="N", resname="SER", chain="B", resseq=1, icode="A", element="N")],
    )
    residues, facts = read_residues(src)

    assert [str(r.id) for r in residues] == ["A:ALA1", "B:GLY1", "B:SER1A"]
    assert facts["models"] == 1


def test_chainless_residues_with_unique_numbers_need_no_identifier_repair(tmp_path):
    src = write(
        tmp_path / "chainless.pdb",
        residue_lines("ALA", 3, ["N", "CA"], chain=" ")
        + residue_lines("GLY", 4, ["N", "CA"], chain=" ", start=10),
    )

    report = _report(src)
    instructions = pdb_check(src, report=False)
    prepared = prep_pdb4tleap(src, instructions)

    assert "nonunique_residue_identifiers" not in {finding.kind for finding in report.findings}
    assert instructions == {"chainless": []}
    assert [residue.id.chain for residue in read_residues(prepared)[0]] == ["", ""]


def test_duplicate_chainless_residue_numbers_get_one_chain_repair_plan(tmp_path, capsys):
    src = write(
        tmp_path / "ambiguous.pdb",
        residue_lines("ALA", 3, ["N", "CA"], chain=" ")
        + ["TER"]
        + residue_lines("GLY", 3, ["N", "CA"], chain=" ", start=10)
        + ["TER"]
        + residue_lines("SER", 3, ["N", "CA"], chain=" ", start=20)
        + residue_lines("HOH", 10, ["O"], record="HETATM", chain=" ", start=30),
    )

    instructions = pdb_check(src)
    text = capsys.readouterr().out

    assert "repeated chain/residue-number/insertion-code identities" in text
    assert "repair residue identifiers using chain" in text
    assert "output index" not in text
    assert text.count("remove 1 solvent atom line(s)") == 1

    add_chains = prep_pdb4tleap(src, instructions, out_dir=tmp_path / "chains")

    assert [residue.id.chain for residue in read_residues(add_chains)[0]] == ["", "A", "B"]


def test_chain_repair_also_disambiguates_repeated_named_chain_segments(tmp_path):
    src = write(
        tmp_path / "repeated-named-chain.pdb",
        residue_lines("ALA", 1, ["N", "CA"], chain="A")
        + ["TER"]
        + residue_lines("GLY", 1, ["N", "CA"], chain="A", start=10),
    )

    prepared = prep_pdb4tleap(src, pdb_check(src, report=False))

    assert [residue.id.chain for residue in read_residues(prepared)[0]] == ["A", "B"]


def test_chain_repair_uses_the_letter_after_the_highest_existing_chain(tmp_path):
    src = write(
        tmp_path / "highest-chain.pdb",
        residue_lines("ALA", 1, ["N", "CA"], chain="A")
        + ["TER"]
        + residue_lines("GLY", 1, ["N", "CA"], chain="C", start=10)
        + ["TER"]
        + residue_lines("SER", 1, ["N", "CA"], chain="A", start=20),
    )

    prepared = prep_pdb4tleap(src, pdb_check(src, report=False))

    assert [residue.id.chain for residue in read_residues(prepared)[0]] == ["A", "C", "B"]


def test_report_summary_mentions_the_verdict(tmp_path):
    report = _report(_messy_pdb(tmp_path))
    text = report.summary()

    assert "NOT ready" in text
    assert "has no residue-library entry" in text, "the LIG cannot be edited away"
    assert "LIG" in text


def test_checker_notes_are_imperative_and_name_both_conversion_residues(tmp_path):
    report = _report(_messy_pdb(tmp_path))

    assert "remove 1 solvent atom line(s)" in report.notes
    assert report.conversions == (("MSE", "MET"),)
    assert "remove 2 hydrogen atom line(s)" in report.notes


# ---------------------------------------------------------------------------
# check.py -- instruction generation. The point: every instruction is a real
# [line_number, feature, value] triple, directly usable by prep_pdb4tleap.
# ---------------------------------------------------------------------------
def test_solvent_instructions_delete_every_atom_line_of_the_residue(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA"])
        + residue_lines("HOH", 9, ["O"], record="HETATM", start=20),
    )
    report = _report(src)
    water_line_number = next(
        residue.first_line
        for residue in report.residues
        if residue.id.name == "HOH"
    )

    matches = [i for i in report.instructions if i[0] == water_line_number]
    assert matches == [[water_line_number, DELETE, ""]]


def test_convert_instructions_are_ordered_element_before_atom_name(tmp_path):
    """pdb_edit_line reads the element column to place a renamed atom name."""
    src = write(tmp_path / "in.pdb", residue_lines("MSE", 7, ["N", "SE"], record="HETATM"))
    report = _report(src)
    se_line = next(
        line
        for residue in report.residues
        for atom, line in residue.atom_lines()
        if atom == "SE"
    )

    se_line_number = src.read_text().splitlines().index(se_line) + 1
    se_edits = [i for i in report.instructions if i[0] == se_line_number]
    features = [i[1] for i in se_edits]
    assert features.index("element") < features.index("atom_name")

    # Apply them in order, exactly as prep_pdb4tleap would.
    line = se_line
    for _, feature, value in se_edits:
        line = pdb_edit_line(line, feature, value)
    assert pdb_extract_info(line, "atom_name") == "SD"
    assert pdb_extract_info(line, "residue_name") == "MET"
    assert pdb_extract_info(line, "record_type") == "ATOM"


def test_hydrogen_instructions_target_only_hydrogen_lines(tmp_path):
    """One residue with hydrogens and one without -> file-level 'partial'."""
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA", "H", "HA"], start=1)
        + residue_lines("GLY", 2, ["N", "CA"], start=10),
    )
    report = _report(src)
    assert report.hydrogen_state == "partial"

    h_lines = {3, 4}
    heavy_lines = {1, 2, 5, 6}

    deleted = {i[0] for i in report.instructions if i[1] == DELETE}
    assert h_lines <= deleted
    assert not (heavy_lines & deleted)


def test_anisou_instructions_delete_the_anisou_line_only(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        [atom_line(serial=1, name="N"), "ANISOU    1  N   ALA A   1     1000   1000   1000"],
    )
    report = _report(src)

    assert [2, DELETE, ""] in report.instructions
    assert not any(i[0] == 1 and i[1] == DELETE for i in report.instructions)


def test_model_instructions_keep_only_model_one(tmp_path):
    kept = atom_line(serial=1, name="CA", x=1.0)
    dropped = atom_line(serial=1, name="CA", x=2.0)
    src = write(
        tmp_path / "in.pdb",
        ["MODEL        1", kept, "ENDMDL", "MODEL        2", dropped, "ENDMDL"],
    )
    report = _report(src)

    deletes = {i[0] for i in report.instructions if i[1] == DELETE}
    assert {1, 3, 4, 5, 6} <= deletes
    assert 2 not in deletes


def test_altloc_instructions_blank_the_kept_conformer_and_delete_the_rest(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        [
            atom_line(serial=1, name="CA", altloc="A", occ=0.6),
            atom_line(serial=2, name="CA", altloc="B", occ=0.4),
            atom_line(serial=3, name="OD1", altloc="B", element="O"),  # B-only, must survive
        ],
    )
    report = _report(src)

    by_line = {i[0]: (i[1], i[2]) for i in report.instructions}
    assert by_line[1] == ("alt_loc", " ")
    assert by_line[2][0] == DELETE
    assert by_line[3] == ("alt_loc", " "), "an atom with no A conformer must not be deleted"


# ---------------------------------------------------------------------------
# pdb_check -- the public contract: prints and returns a PreparationPlan.
# ---------------------------------------------------------------------------
def test_returns_a_keyed_list_of_triples_for_one_file(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("HOH", 1, ["O"], record="HETATM"))

    instructions = pdb_check(src, report=False)

    assert set(instructions) == {"in"}
    batch = instructions["in"]
    assert all(isinstance(i, list) and len(i) == 3 for i in batch)
    assert all(isinstance(i[0], int) and i[0] > 0 for i in batch)
    assert all(isinstance(x, str) for i in batch for x in i[1:])


def test_returns_a_keyed_plan_for_a_directory(tmp_path):
    pdbs = tmp_path / "pdbs"
    write(pdbs / "a.pdb", residue_lines("HOH", 1, ["O"], record="HETATM"))
    write(pdbs / "b.pdb", residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB"]))

    result = pdb_check(pdbs, report=False)

    assert list(result) == ["a", "b"]
    assert result["a"] and isinstance(result["a"][0], list)
    assert result["b"] == [], "b.pdb needs no edits"


def test_directory_order_matches_sorted_glob_skipping_prepared_files(tmp_path):
    pdbs = tmp_path / "pdbs"
    write(pdbs / "b.pdb", residue_lines("ALA", 1, ["N"]))
    write(pdbs / "a.pdb", residue_lines("ALA", 1, ["N"]))
    write(pdbs / "a_trdy.pdb", residue_lines("ALA", 1, ["N"]))

    result = pdb_check(pdbs, report=False)

    assert len(result) == 2, "a_trdy.pdb must not be treated as a fresh input"


def test_report_true_prints_and_false_is_silent(tmp_path, capsys):
    src = write(tmp_path / "in.pdb", residue_lines("HOH", 1, ["O"], record="HETATM"))

    pdb_check(src, report=False)
    assert capsys.readouterr().out == ""

    pdb_check(src)  # report=True is the default
    out = capsys.readouterr().out
    assert "pdb_check" in out
    assert "verdict" in out


def test_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        pdb_check(tmp_path / "nope.pdb", report=False)


# ---------------------------------------------------------------------------
# prep_pdb4tleap -- just a loop that applies instructions.
# ---------------------------------------------------------------------------
def test_prep_pdb4tleap_writes_trdy_and_leaves_the_input_alone(tmp_path):
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB"])
        + residue_lines("HOH", 9, ["O"], record="HETATM", start=20),
    )
    before = src.read_text()

    instructions = pdb_check(src, report=False)
    out = prep_pdb4tleap(src, instructions)

    assert out == tmp_path / "in_trdy.pdb"
    assert src.read_text() == before, "the input must not be modified"
    assert "HOH" not in out.read_text()


def test_prep_pdb4tleap_chains_multiple_edits_on_one_line(tmp_path):
    """MSE needs both record_type and residue_name changed on the same atom line."""
    src = write(tmp_path / "in.pdb", residue_lines("MSE", 7, ["N", "SE"], record="HETATM"))

    instructions = pdb_check(src, report=False)
    out = prep_pdb4tleap(src, instructions)
    lines = out.read_text().splitlines()

    assert all(pdb_extract_info(line, "record_type") == "ATOM" for line in lines)
    assert all(pdb_extract_info(line, "residue_name") == "MET" for line in lines)
    assert any(pdb_extract_info(line, "atom_name") == "SD" for line in lines)


def test_prep_pdb4tleap_over_a_directory_returns_a_dict_matching_check(tmp_path):
    pdbs = tmp_path / "pdbs"
    write(pdbs / "a.pdb", residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB"])
          + residue_lines("HOH", 9, ["O"], record="HETATM", start=20))
    write(pdbs / "b.pdb", residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB"]))

    instructions = pdb_check(pdbs, report=False)
    result = prep_pdb4tleap(pdbs, instructions)

    assert set(result) == {"a", "b"}
    assert "HOH" not in result["a"].read_text()
    assert result["b"].read_text().count("ALA") == 5


def test_prep_pdb4tleap_rejects_a_mismatched_instruction_count(tmp_path):
    pdbs = tmp_path / "pdbs"
    write(pdbs / "a.pdb", residue_lines("ALA", 1, ["N"]))
    write(pdbs / "b.pdb", residue_lines("ALA", 1, ["N"]))

    with pytest.raises(ValueError, match="PreparationPlan keys"):
        prep_pdb4tleap(pdbs, {"a": []})


def test_prep_pdb4tleap_lets_the_caller_filter_instructions(tmp_path):
    """The whole point: decide what to keep by editing the plain list."""
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB"])
        + residue_lines("HOH", 9, ["O"], record="HETATM", start=20),
    )
    instructions = pdb_check(src, report=False)
    kept = {"in": [i for i in instructions["in"] if i[1] != DELETE]}

    out = prep_pdb4tleap(src, kept, out_dir=tmp_path)
    assert "HOH" in out.read_text()


def test_prep_pdb4tleap_has_no_inplace_option(tmp_path):
    src = write(tmp_path / "in.pdb", residue_lines("ALA", 1, ["N"]))
    with pytest.raises(TypeError, match="inplace"):
        prep_pdb4tleap(src, {"in": []}, out_dir=tmp_path, inplace=True)


def test_prep_pdb4tleap_is_idempotent_by_construction(tmp_path):
    """Instructions are computed from the original file, so re-running is a no-op."""
    src = write(
        tmp_path / "in.pdb",
        residue_lines("ALA", 1, ["N", "CA", "C", "O", "CB"])
        + residue_lines("HOH", 9, ["O"], record="HETATM", start=20),
    )
    instructions = pdb_check(src, report=False)
    first = prep_pdb4tleap(src, instructions).read_text()
    second = prep_pdb4tleap(src, pdb_check(src, report=False)).read_text()

    assert first == second


def test_prep_pdb4tleap_end_to_end_leaves_nothing_fatal(tmp_path):
    """report -> instructions -> prep_pdb4tleap -> a file with nothing fatal left."""
    src = _messy_pdb(tmp_path)
    write(
        tmp_path / "messy.pdb",
        [
            line
            for line in src.read_text().splitlines()
            if pdb_extract_info(line, "residue_name") != "LIG"
            or not line.startswith(("ATOM", "HETATM"))
        ],
    )

    instructions = pdb_check(src, report=False)
    out = prep_pdb4tleap(src, instructions)

    after = _report(out)
    assert after.tleap_ready, after.summary()
    assert after.hydrogen_state == "none"
    assert not after.solvent
    assert not after.convertible
    assert {r.id.name for r in after.residues} == {"ALA", "MET", "GLY"}


def test_checker_plan_matches_the_public_editor_sequence_byte_for_byte(tmp_path):
    src = _messy_pdb(tmp_path)
    planned = prep_pdb4tleap(src, pdb_check(src, report=False))
    direct = pdb_remove_anisou(src, tmp_path / "direct_1.pdb")
    direct = pdb_strip_solvent(direct, tmp_path / "direct_2.pdb")
    direct = pdb_convert_residues(direct, tmp_path / "direct_3.pdb")
    direct = pdb_remove_hydrogens(direct, tmp_path / "direct_4.pdb")
    assert planned.read_bytes() == direct.read_bytes()


def test_selected_nonfirst_model_uses_serial_and_preserves_outer_records(tmp_path):
    source = write(
        tmp_path / "models.pdb",
        [
            "HEADER    PREAMBLE",
            "MODEL        5",
            atom_line(name="N", resname="ALA"),
            "ENDMDL",
            "REMARK    BETWEEN MODELS",
            "MODEL        9",
            atom_line(name="N", resname="GLY"),
            "ENDMDL",
            "END",
        ],
    )

    prepared = prep_pdb4tleap(
        source,
        pdb_check(source, keep_model=9, report=False),
    )
    text = prepared.read_text()

    assert "HEADER    PREAMBLE" in text
    assert "REMARK    BETWEEN MODELS" in text
    assert text.endswith("END\n")
    assert "GLY" in text and "ALA" not in text
    assert not any(
        line.startswith(("MODEL", "ENDMDL")) for line in text.splitlines()
    )


def test_checker_record_removals_are_independent_and_conect_warns(tmp_path, capsys):
    source = write(
        tmp_path / "records.pdb",
        [
            atom_line(name="N", altloc="A"),
            atom_line(serial=2, name="H", element="H"),
            "ANISOU    1  N   ALA A   1     1000   1000   1000",
            "SIGATM    1  N   ALA A   1",
            "SIGUIJ    1  N   ALA A   1",
            "CONECT    1    2",
        ],
    )

    plan = pdb_check(
        source,
        remove_atoms=("hydrogens",),
        remove_records=("ANISOU",),
        report=True,
    )
    prepared = prep_pdb4tleap(source, plan)
    report = capsys.readouterr().out
    text = prepared.read_text()

    assert "ANISOU: 1" in report
    assert "SIGATM: 1" in report
    assert "SIGUIJ: 1" in report
    assert "CONECT: 1" in report
    assert "stale serial references" in report
    assert "ANISOU" not in text
    assert "SIGATM" in text and "SIGUIJ" in text and "CONECT" in text
    assert pdb_extract_info(text.splitlines()[0], "alt_loc") == "A"


def test_hydrogens_are_removed_even_when_every_residue_is_hydrogenated(tmp_path):
    source = write(
        tmp_path / "hydrogenated.pdb",
        residue_lines("ALA", 1, ["N", "CA", "H", "HA"]),
    )
    assert _report(source).hydrogen_state == "all"

    prepared = prep_pdb4tleap(source, pdb_check(source, report=False))

    assert {
        pdb_extract_info(line, "atom_name")
        for line in prepared.read_text().splitlines()
    } == {"N", "CA"}


def test_generic_conversion_keeps_only_backbone_and_can_target_library(tmp_path):
    library_dir = tmp_path / "lib"
    library_dir.mkdir()
    (library_dir / "LIG.lib").write_text(
        "!entry.LIG.unit.atoms table  str name  str type\n"
        ' "N" "N"\n "CA" "CT"\n "C" "C"\n "O" "O"\n'
    )
    library = load_libraries(search_path=(library_dir,))
    source = write(
        tmp_path / "generic.pdb",
        residue_lines("SEP", 2, ["N", "CA", "CB", "C", "O", "P"], record="HETATM"),
    )

    prepared = prep_pdb4tleap(
        source,
        pdb_check(source, convert_res={"SEP": "LIG"}, library=library, report=False),
    )
    atoms = [
        pdb_extract_info(line, "atom_name")
        for line in prepared.read_text().splitlines()
    ]

    assert atoms == ["N", "CA", "C", "O"]
    assert all(
        pdb_extract_info(line, "residue_name") == "LIG"
        for line in prepared.read_text().splitlines()
    )


def test_conversion_validation_and_category_conflict(tmp_path):
    source = write(tmp_path / "in.pdb", residue_lines("MSE", 1, ["N"], record="HETATM"))
    with pytest.raises(ValueError, match="neither canonical nor present"):
        pdb_check(source, convert_res={"MSE": "ZZZ"}, report=False)
    with pytest.raises(ValueError, match="contradictory"):
        pdb_check(source, convert_res={"HOH": "ALA"}, report=False)


def test_forced_resnum_repair_uses_complete_identity_and_hybrid36(tmp_path):
    first = atom_line(name="N", resname="ALA", resseq=9999, icode="A")
    second = atom_line(serial=2, name="N", resname="GLY", resseq=9999, icode="A")
    source = write(tmp_path / "overflow.pdb", [first, "TER", second])

    prepared = prep_pdb4tleap(
        source,
        pdb_check(
            source,
            resolve_nonunique_resids="resnum",
            remove_atoms=(),
            report=False,
        ),
    )
    atom_lines = [line for line in prepared.read_text().splitlines() if is_atom_line(line)]

    assert [pdb_extract_info(line, "residue_number") for line in atom_lines] == [9999, 10000]
    assert atom_lines[1][22:26] == "A000"
    assert [pdb_extract_info(line, "insertion_code") for line in atom_lines] == ["A", "A"]


def test_file_plan_rejects_unknown_and_out_of_range_targets(tmp_path):
    source = write(tmp_path / "one.pdb", residue_lines("ALA", 1, ["N"]))
    with pytest.raises(ValueError, match="PreparationPlan keys"):
        prep_pdb4tleap(source, {"other": []})
    with pytest.raises(ValueError, match="targets no source line"):
        prep_pdb4tleap(source, {"one": [[2, DELETE, ""]]})


def test_checker_merges_monatomic_and_polyatomic_salts_but_keeps_metals(tmp_path):
    source = write(
        tmp_path / "categories.pdb",
        residue_lines("ALA", 1, ["N"])
        + residue_lines("HOH", 2, ["O"], record="HETATM", start=10)
        + residue_lines("NA", 3, ["NA"], record="HETATM", start=20)
        + residue_lines("SO4", 4, ["S"], record="HETATM", start=30)
        + residue_lines("GOL", 5, ["C1"], record="HETATM", start=40)
        + residue_lines("ZN", 6, ["ZN"], record="HETATM", start=50),
    )
    report = _report(source)

    assert [record.name for record in report.atom_flags["salts"]] == ["NA", "SO4"]
    assert [record.name for record in report.atom_flags["solvent"]] == ["HOH"]
    assert [record.name for record in report.atom_flags["additives"]] == ["GOL"]
    assert [record.name for record in report.atom_flags["metals"]] == ["ZN"]

    prepared = prep_pdb4tleap(source, pdb_check(source, report=False))
    names = {
        pdb_extract_info(line, "residue_name")
        for line in prepared.read_text().splitlines()
        if is_atom_line(line)
    }
    assert names == {"ALA", "ZN"}


@pytest.mark.parametrize(
    ("category", "deleted_lines"),
    [
        ("hydrogens", {2}),
        ("solvent", {3}),
        ("additives", {4}),
        ("salts", {5, 6}),
        ("metals", {7}),
    ],
)
def test_each_checker_atom_removal_toggle_is_independent(
    tmp_path, category, deleted_lines
):
    source = write(
        tmp_path / f"{category}.pdb",
        [
            atom_line(name="N"),
            atom_line(serial=2, name="H", element="H"),
            atom_line(serial=3, name="O", resname="HOH", record="HETATM", element="O"),
            atom_line(serial=4, name="C1", resname="GOL", record="HETATM"),
            atom_line(serial=5, name="NA", resname="NA", record="HETATM", element="NA"),
            atom_line(serial=6, name="S", resname="SO4", record="HETATM", element="S"),
            atom_line(serial=7, name="ZN", resname="ZN", record="HETATM", element="ZN"),
        ],
    )

    plan = pdb_check(
        source,
        remove_atoms=(category,),
        remove_records=(),
        report=False,
    )
    actual = {
        instruction[0]
        for instruction in plan[category]
        if instruction[1] == DELETE
    }

    assert actual == deleted_lines


def test_blank_residue_number_is_assigned_after_global_maximum(tmp_path):
    numbered = atom_line(name="N", resseq=7)
    blank = atom_line(serial=2, name="N", resname="GLY", resseq=1)
    blank = blank[:22] + "    " + blank[26:]
    source = write(tmp_path / "blank.pdb", [numbered, blank])

    prepared = prep_pdb4tleap(source, pdb_check(source, report=False))
    numbers = [
        pdb_extract_info(line, "residue_number")
        for line in prepared.read_text().splitlines()
        if is_atom_line(line)
    ]

    assert numbers == [7, 8]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
