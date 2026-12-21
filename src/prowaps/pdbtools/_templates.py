"""Canonical residue atom names, generated -- do not edit by hand.

Regenerate with ``python tools/gen_residue_templates.py`` after sourcing
AmberTools; see that script for why this is generated rather than typed.

Source libraries: amino12.lib, aminont12.lib, aminoct12.lib
"""

from __future__ import annotations

#: ``{(residue name, terminus): (heavy atoms, hydrogens)}`` where terminus
#: is ``""`` (internal), ``"N"`` or ``"C"``. Names are exactly the force
#: field's own, so a PDB atom absent from the relevant tuple is precisely
#: what makes tleap say "atom does not have a type".
RESIDUE_ATOMS: dict[tuple[str, str], tuple[frozenset[str], frozenset[str]]] = {
    ('ACE', 'N'): (
        frozenset(['C', 'CH3', 'O']),
        frozenset(['H1', 'H2', 'H3']),
    ),
    ('ALA', ''): (
        frozenset(['C', 'CA', 'CB', 'N', 'O']),
        frozenset(['H', 'HA', 'HB1', 'HB2', 'HB3']),
    ),
    ('ALA', 'C'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB1', 'HB2', 'HB3']),
    ),
    ('ALA', 'N'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB1', 'HB2', 'HB3']),
    ),
    ('ARG', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'CZ', 'N', 'NE', 'NH1', 'NH2', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE', 'HG2', 'HG3', 'HH11', 'HH12', 'HH21', 'HH22']),
    ),
    ('ARG', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'CZ', 'N', 'NE', 'NH1', 'NH2', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE', 'HG2', 'HG3', 'HH11', 'HH12', 'HH21', 'HH22']),
    ),
    ('ARG', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'CZ', 'N', 'NE', 'NH1', 'NH2', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE', 'HG2', 'HG3', 'HH11', 'HH12', 'HH21', 'HH22']),
    ),
    ('ASH', ''): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'O', 'OD1', 'OD2']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2']),
    ),
    ('ASN', ''): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'ND2', 'O', 'OD1']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD21', 'HD22']),
    ),
    ('ASN', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'ND2', 'O', 'OD1', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD21', 'HD22']),
    ),
    ('ASN', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'ND2', 'O', 'OD1']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD21', 'HD22']),
    ),
    ('ASP', ''): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'O', 'OD1', 'OD2']),
        frozenset(['H', 'HA', 'HB2', 'HB3']),
    ),
    ('ASP', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'O', 'OD1', 'OD2', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3']),
    ),
    ('ASP', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CG', 'N', 'O', 'OD1', 'OD2']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3']),
    ),
    ('CYM', ''): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'SG']),
        frozenset(['H', 'HA', 'HB2', 'HB3']),
    ),
    ('CYS', ''): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'SG']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HG']),
    ),
    ('CYS', 'C'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'OXT', 'SG']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HG']),
    ),
    ('CYS', 'N'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'SG']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HG']),
    ),
    ('CYX', ''): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'SG']),
        frozenset(['H', 'HA', 'HB2', 'HB3']),
    ),
    ('CYX', 'C'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'OXT', 'SG']),
        frozenset(['H', 'HA', 'HB2', 'HB3']),
    ),
    ('CYX', 'N'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'SG']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3']),
    ),
    ('GLH', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OE1', 'OE2']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HE2', 'HG2', 'HG3']),
    ),
    ('GLN', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'NE2', 'O', 'OE1']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HE21', 'HE22', 'HG2', 'HG3']),
    ),
    ('GLN', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'NE2', 'O', 'OE1', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HE21', 'HE22', 'HG2', 'HG3']),
    ),
    ('GLN', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'NE2', 'O', 'OE1']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HE21', 'HE22', 'HG2', 'HG3']),
    ),
    ('GLU', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OE1', 'OE2']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HG2', 'HG3']),
    ),
    ('GLU', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OE1', 'OE2', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HG2', 'HG3']),
    ),
    ('GLU', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OE1', 'OE2']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HG2', 'HG3']),
    ),
    ('GLY', ''): (
        frozenset(['C', 'CA', 'N', 'O']),
        frozenset(['H', 'HA2', 'HA3']),
    ),
    ('GLY', 'C'): (
        frozenset(['C', 'CA', 'N', 'O', 'OXT']),
        frozenset(['H', 'HA2', 'HA3']),
    ),
    ('GLY', 'N'): (
        frozenset(['C', 'CA', 'N', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA2', 'HA3']),
    ),
    ('HID', ''): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1']),
    ),
    ('HID', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1']),
    ),
    ('HID', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1']),
    ),
    ('HIE', ''): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HE1', 'HE2']),
    ),
    ('HIE', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HE1', 'HE2']),
    ),
    ('HIE', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD2', 'HE1', 'HE2']),
    ),
    ('HIP', ''): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2']),
    ),
    ('HIP', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2']),
    ),
    ('HIP', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD2', 'CE1', 'CG', 'N', 'ND1', 'NE2', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2']),
    ),
    ('HYP', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OD1']),
        frozenset(['HA', 'HB2', 'HB3', 'HD1', 'HD22', 'HD23', 'HG']),
    ),
    ('HYP', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OD1', 'OXT']),
        frozenset(['HA', 'HB2', 'HB3', 'HD1', 'HD22', 'HD23', 'HG']),
    ),
    ('ILE', ''): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CG1', 'CG2', 'N', 'O']),
        frozenset(['H', 'HA', 'HB', 'HD11', 'HD12', 'HD13', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23']),
    ),
    ('ILE', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CG1', 'CG2', 'N', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB', 'HD11', 'HD12', 'HD13', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23']),
    ),
    ('ILE', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CG1', 'CG2', 'N', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB', 'HD11', 'HD12', 'HD13', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23']),
    ),
    ('LEU', ''): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CG', 'N', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD11', 'HD12', 'HD13', 'HD21', 'HD22', 'HD23', 'HG']),
    ),
    ('LEU', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CG', 'N', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD11', 'HD12', 'HD13', 'HD21', 'HD22', 'HD23', 'HG']),
    ),
    ('LEU', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CG', 'N', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD11', 'HD12', 'HD13', 'HD21', 'HD22', 'HD23', 'HG']),
    ),
    ('LYN', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CE', 'CG', 'N', 'NZ', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE2', 'HE3', 'HG2', 'HG3', 'HZ2', 'HZ3']),
    ),
    ('LYS', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CE', 'CG', 'N', 'NZ', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE2', 'HE3', 'HG2', 'HG3', 'HZ1', 'HZ2', 'HZ3']),
    ),
    ('LYS', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CE', 'CG', 'N', 'NZ', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE2', 'HE3', 'HG2', 'HG3', 'HZ1', 'HZ2', 'HZ3']),
    ),
    ('LYS', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CE', 'CG', 'N', 'NZ', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HE2', 'HE3', 'HG2', 'HG3', 'HZ1', 'HZ2', 'HZ3']),
    ),
    ('MET', ''): (
        frozenset(['C', 'CA', 'CB', 'CE', 'CG', 'N', 'O', 'SD']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HE1', 'HE2', 'HE3', 'HG2', 'HG3']),
    ),
    ('MET', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CE', 'CG', 'N', 'O', 'OXT', 'SD']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HE1', 'HE2', 'HE3', 'HG2', 'HG3']),
    ),
    ('MET', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CE', 'CG', 'N', 'O', 'SD']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HE1', 'HE2', 'HE3', 'HG2', 'HG3']),
    ),
    ('NHE', 'C'): (
        frozenset(['N']),
        frozenset(['HN1', 'HN2']),
    ),
    ('NME', 'C'): (
        frozenset(['C', 'N']),
        frozenset(['H', 'H1', 'H2', 'H3']),
    ),
    ('PHE', ''): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE1', 'CE2', 'CG', 'CZ', 'N', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2', 'HZ']),
    ),
    ('PHE', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE1', 'CE2', 'CG', 'CZ', 'N', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2', 'HZ']),
    ),
    ('PHE', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE1', 'CE2', 'CG', 'CZ', 'N', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2', 'HZ']),
    ),
    ('PRO', ''): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O']),
        frozenset(['HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HG2', 'HG3']),
    ),
    ('PRO', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O', 'OXT']),
        frozenset(['HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HG2', 'HG3']),
    ),
    ('PRO', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD', 'CG', 'N', 'O']),
        frozenset(['H2', 'H3', 'HA', 'HB2', 'HB3', 'HD2', 'HD3', 'HG2', 'HG3']),
    ),
    ('SER', ''): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'OG']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HG']),
    ),
    ('SER', 'C'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'OG', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HG']),
    ),
    ('SER', 'N'): (
        frozenset(['C', 'CA', 'CB', 'N', 'O', 'OG']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HG']),
    ),
    ('THR', ''): (
        frozenset(['C', 'CA', 'CB', 'CG2', 'N', 'O', 'OG1']),
        frozenset(['H', 'HA', 'HB', 'HG1', 'HG21', 'HG22', 'HG23']),
    ),
    ('THR', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CG2', 'N', 'O', 'OG1', 'OXT']),
        frozenset(['H', 'HA', 'HB', 'HG1', 'HG21', 'HG22', 'HG23']),
    ),
    ('THR', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CG2', 'N', 'O', 'OG1']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB', 'HG1', 'HG21', 'HG22', 'HG23']),
    ),
    ('TRP', ''): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE2', 'CE3', 'CG', 'CH2', 'CZ2', 'CZ3', 'N', 'NE1', 'O']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HE1', 'HE3', 'HH2', 'HZ2', 'HZ3']),
    ),
    ('TRP', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE2', 'CE3', 'CG', 'CH2', 'CZ2', 'CZ3', 'N', 'NE1', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HE1', 'HE3', 'HH2', 'HZ2', 'HZ3']),
    ),
    ('TRP', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE2', 'CE3', 'CG', 'CH2', 'CZ2', 'CZ3', 'N', 'NE1', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD1', 'HE1', 'HE3', 'HH2', 'HZ2', 'HZ3']),
    ),
    ('TYR', ''): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE1', 'CE2', 'CG', 'CZ', 'N', 'O', 'OH']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2', 'HH']),
    ),
    ('TYR', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE1', 'CE2', 'CG', 'CZ', 'N', 'O', 'OH', 'OXT']),
        frozenset(['H', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2', 'HH']),
    ),
    ('TYR', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CD1', 'CD2', 'CE1', 'CE2', 'CG', 'CZ', 'N', 'O', 'OH']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB2', 'HB3', 'HD1', 'HD2', 'HE1', 'HE2', 'HH']),
    ),
    ('VAL', ''): (
        frozenset(['C', 'CA', 'CB', 'CG1', 'CG2', 'N', 'O']),
        frozenset(['H', 'HA', 'HB', 'HG11', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23']),
    ),
    ('VAL', 'C'): (
        frozenset(['C', 'CA', 'CB', 'CG1', 'CG2', 'N', 'O', 'OXT']),
        frozenset(['H', 'HA', 'HB', 'HG11', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23']),
    ),
    ('VAL', 'N'): (
        frozenset(['C', 'CA', 'CB', 'CG1', 'CG2', 'N', 'O']),
        frozenset(['H1', 'H2', 'H3', 'HA', 'HB', 'HG11', 'HG12', 'HG13', 'HG21', 'HG22', 'HG23']),
    ),
}
