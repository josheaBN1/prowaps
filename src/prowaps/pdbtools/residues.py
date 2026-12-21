"""Layer 2: what the residues in a PDB actually are.

Three kinds of knowledge, kept apart because they have different sources and
different risks if wrong:

* **Canonical residue composition** -- generated from AmberTools' own
  ``amino12.lib``/``aminont12.lib``/``aminoct12.lib`` into
  :mod:`prowaps.pdbtools._templates`, never typed by hand. An atom name absent
  from the relevant template is *precisely* the thing tleap reports as "atom
  does not have a type", so this table has to be the force field's, not
  someone's recollection of it. (It also gets the awkward cases right for
  free: N-terminal proline has ``H2``/``H3`` and no ``H1``, because its ring
  nitrogen is secondary.)

* **Solvent, ions and crystallisation additives** -- residue names that are
  present because of how the structure was *determined*, not because they are
  part of the molecule you want to simulate. Curated, and deliberately split
  into categories with different defaults, because "remove the solvent" and
  "remove the zinc" are very different requests (see :data:`METALS`).

* **Non-canonical residues with a natural counterpart** --
  :data:`NCAA_TABLE`, kept deliberately tiny; see its own comment.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from ._templates import RESIDUE_ATOMS

log = logging.getLogger(__name__)

Terminus = Literal["", "N", "C"]


# ---------------------------------------------------------------------------
# Canonical residues
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResidueTemplate:
    """The atoms one residue is allowed to have, per the force field."""

    name: str
    terminus: Terminus
    heavy: frozenset[str]
    hydrogens: frozenset[str]

    @property
    def all_atoms(self) -> frozenset[str]:
        return self.heavy | self.hydrogens


#: Every residue name the loaded force field libraries define, in any
#: terminal form. Membership here is what "canonical" means throughout this
#: package -- a residue outside it is an ncAA or a ligand.
CANONICAL_RESIDUES: frozenset[str] = frozenset(name for name, _ in RESIDUE_ATOMS)

#: Residue names a PDB uses that tleap maps onto a different library name.
#: ``HIS`` is the one that matters in practice: ff14SB has no ``HIS`` unit at
#: all, and ``leaprc.protein.ff14SB`` maps it to the neutral epsilon tautomer.
#: Recording the mapping (rather than adding ``HIS`` to the canonical set)
#: keeps ``pdb_check`` able to say *which* tautomer you will get,
#: which is a real modelling decision people should see rather than discover.
PDB_RESIDUE_ALIASES: dict[str, str] = {
    "HIS": "HIE",
    "CYT": "CYS",
    "HSD": "HID",
    "HSE": "HIE",
    "HSP": "HIP",
}


def canonical_name(residue_name: str) -> str:
    """The force-field unit name a PDB residue name resolves to."""
    name = residue_name.strip().upper()
    return PDB_RESIDUE_ALIASES.get(name, name)


def residue_template(residue_name: str, terminus: Terminus = "") -> ResidueTemplate | None:
    """The template for one residue, or ``None`` if it is not canonical.

    ``None`` here is data, not a swallowed failure: "this residue is not in
    the force field" is exactly the question callers are asking, and it is
    what distinguishes an ncAA or ligand from a standard residue.
    """
    name = canonical_name(residue_name)
    entry = RESIDUE_ATOMS.get((name, terminus))
    if entry is None:
        return None
    heavy, hydrogens = entry
    return ResidueTemplate(name=name, terminus=terminus, heavy=heavy, hydrogens=hydrogens)


def is_canonical(residue_name: str) -> bool:
    return canonical_name(residue_name) in CANONICAL_RESIDUES


# ---------------------------------------------------------------------------
# Solvent, ions, additives
# ---------------------------------------------------------------------------
#: Water, under every name the common tools write it as.
WATERS: frozenset[str] = frozenset(
    {"HOH", "WAT", "H2O", "DOD", "TIP", "TIP3", "TIP4", "T3P", "SOL", "OH2"}
)

#: Monatomic counterions -- the ones present to neutralise a box or a
#: crystallisation drop. Removing these is safe because the parameterisation
#: step adds its own, in the quantity the actual system needs.
IONS: frozenset[str] = frozenset(
    {"NA", "NA+", "CL", "CL-", "K", "K+", "BR", "BR-", "IOD", "I", "F", "CS", "RB", "LI"}
)

#: Polyatomic buffer and salt components. Genuinely part of the crystallisation
#: condition rather than the molecule, but bulkier than a counterion and
#: occasionally a real ligand -- ``SO4`` sitting in a sulfate-binding site is
#: not solvent. Reported individually by :func:`pdb_check` for that
#: reason rather than silently swept up.
SALTS: frozenset[str] = frozenset({"SO4", "PO4", "NO3", "ACT", "ACY", "FMT", "CIT", "TAR", "SCN", "AZI"})

#: Cryoprotectants and buffer molecules: glycerol, ethylene glycol, the PEG
#: fragments, MPD, DMSO, Tris, MES, HEPES, and friends.
ADDITIVES: frozenset[str] = frozenset(
    {
        "GOL", "EDO", "PEG", "PG4", "PGE", "1PE", "2PE", "P6G", "MPD", "DMS",
        "TRS", "MES", "EPE", "IMD", "BME", "IPA", "SIN", "ETA", "MOH", "BU3",
        "DTT", "TCE", "SIA", "NHE", "POL", "12P", "15P",
    }
)

#: Metals that are frequently *structural* -- a zinc finger's Zn, a calcium
#: site, a catalytic Mg. Deliberately **not** stripped by default: losing one
#: silently changes the protein you are simulating, and unlike a counterion it
#: will not be replaced. Opt in explicitly with ``metals=True`` once you have
#: checked the structure.
METALS: frozenset[str] = frozenset(
    {"ZN", "MG", "CA", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO", "CD", "HG", "PT", "AU", "AG"}
)

#: The categories :func:`prowaps.pdbtools.pdb_strip_solvent` understands,
#: in the order it reports them.
SOLVENT_CATEGORIES: dict[str, frozenset[str]] = {
    "waters": WATERS,
    "ions": IONS,
    "salts": SALTS,
    "additives": ADDITIVES,
    "metals": METALS,
}


def solvent_category(residue_name: str) -> str | None:
    """Which solvent category a residue falls in, or ``None`` if it is not one."""
    name = residue_name.strip().upper()
    for category, members in SOLVENT_CATEGORIES.items():
        if name in members:
            return category
    return None


# ---------------------------------------------------------------------------
# Non-canonical residues with a natural counterpart
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NcaaSpec:
    """How to turn one non-canonical residue into its natural counterpart."""

    natural: str
    """Three-letter code to rewrite the residue as, e.g. ``"MET"``."""

    atom_renames: dict[str, str] = field(default_factory=dict)
    """``{old atom name: new atom name}``, e.g. ``{"SE": "SD"}``."""

    drop_atoms: frozenset[str] = frozenset()
    """Atom names with no natural counterpart; those lines are removed."""

    note: str = ""
    """Why this substitution is safe, shown in ``pdb_check`` reports."""


#: Verified, and minimal by design.
#:
#: Only add an entry once you have checked, against the target residue's real
#: Amber library template, exactly which atoms rename and which must be
#: dropped. A wrong mapping here silently corrupts the structure rather than
#: raising, which is strictly worse than tleap's own "no type" error.
#:
#: Some residues that look convertible on sight are deliberately excluded:
#:
#: * Histidine tautomer aliases (HID/HIE/HIP, CHARMM's HSD/HSE/HSP) are in
#:   :data:`PDB_RESIDUE_ALIASES` instead -- collapsing them to bare ``HIS``
#:   would erase protonation state that was set on purpose.
#: * Selenocysteine (SEC) is a genuine proteinogenic amino acid, not a
#:   phasing artefact like MSE, so it is sometimes the intended residue and
#:   is never auto-converted.
NCAA_TABLE: dict[str, NcaaSpec] = {
    "MSE": NcaaSpec(
        natural="MET",
        atom_renames={"SE": "SD"},
        note="selenomethionine from Se-SAD/MAD phasing; chemically methionine "
        "apart from one Se-for-S swap",
    ),
}


# ---------------------------------------------------------------------------
# Elements
# ---------------------------------------------------------------------------
#: Two-character element symbols that occur in structures, upper-cased. Used
#: to tell a two-letter element apart from a one-letter element carrying a
#: branch identifier -- ``HG`` is mercury in a heteroatom and a gamma
#: hydrogen in a cysteine, and only context separates them.
TWO_CHAR_ELEMENTS: frozenset[str] = frozenset(
    {
        "AG", "AL", "AS", "AU", "BA", "BE", "BR", "CA", "CD", "CL", "CO", "CR",
        "CS", "CU", "FE", "GA", "GD", "HG", "HO", "IR", "LI", "MG", "MN", "MO",
        "NA", "NI", "OS", "PB", "PD", "PT", "RB", "RE", "RH", "RU", "SB", "SE",
        "SI", "SN", "SR", "TL", "YB", "ZN", "ZR",
    }
)


def element_from_atom_name(atom_name: str, residue_name: str = "") -> str:
    """Best-effort element symbol for an atom whose element column is blank.

    Older PDBs, and files written by hand, often stop at column 66. The name
    is then the only evidence available, and it is genuinely ambiguous: ``HG``
    is mercury in a ``HETATM`` and cysteine's gamma hydrogen in an ``ATOM``.

    So the residue is consulted first when it is one we have a template for --
    that answer is definitive rather than heuristic. Only an unknown residue
    falls back to reading the name, where a leading digit (the PDB's marker
    for a hydrogen with a branch number) or a two-character element symbol
    settles most real cases.
    """
    name = atom_name.strip().upper()
    if not name:
        return ""

    template = residue_template(residue_name) if residue_name else None
    if template is not None:
        if name in template.hydrogens:
            return "H"
        if name in template.heavy:
            return name[0]

    if name[0].isdigit():
        return "H"  # e.g. "1HB" -- the digit is a branch index, never an element
    if name[:2] in TWO_CHAR_ELEMENTS and residue_name.strip().upper() not in CANONICAL_RESIDUES:
        return name[:2]
    return name[0]


def is_hydrogen(atom_name: str, residue_name: str = "", element: str | None = None) -> bool:
    """Whether one atom is a hydrogen (or deuterium).

    ``element`` is used when the file records one, since that is the file's
    own unambiguous statement. Otherwise this falls back to
    :func:`element_from_atom_name`.
    """
    if element:
        return element.strip().upper() in ("H", "D")
    return element_from_atom_name(atom_name, residue_name) in ("H", "D")
