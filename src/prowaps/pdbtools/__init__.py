"""Layer 2: reading, checking and editing PDB files.

Agnostic, like every other L2 package: explicit paths in, an explicit path or
a typed report out. No :class:`~prowaps.core.Executor`, no knowledge of experiment
layout, nothing that needs AmberTools installed to run.

The package has one shape worth knowing before adding to it. Two naive
primitives (:mod:`~prowaps.pdbtools.lines`) hold the *only* copy of the PDB
column offsets. Standalone editors use raw-line :data:`EditInstruction`
triples; checker plans use unambiguous line-number-indexed
``PreparationInstruction`` triples. Every editor
(:mod:`~prowaps.pdbtools.edit`) is a line filter built on the primitives; the
residue knowledge they consult (:mod:`~prowaps.pdbtools.residues`) is generated
from the force field's own libraries rather than typed out; the checker
(:mod:`~prowaps.pdbtools.check`) turns what it finds directly into instructions
rather than naming editor functions to call; and
:func:`~prowaps.pdbtools.prep_pdb4tleap` applies them.

Everything here is usable on its own::

    >>> pdb_extract_info(line, "residue_name")
    'MSE'
    >>> pdb_strip_solvent("in.pdb", "out.pdb")
    >>> instructions = pdb_check("in.pdb")   # prints, and returns the fix
    >>> prep_pdb4tleap("in.pdb", instructions)
"""

from .check import (
    Finding,
    PdbReport,
    PreparationInstruction,
    PreparationPlan,
    ResidueId,
    ResidueRecord,
    TRDY_SUFFIX,
    pdb_check,
    read_residues,
)
from .edit import (
    EditResult,
    pdb_convert_residues,
    pdb_remove_anisou,
    pdb_remove_hydrogens,
    pdb_select_altloc,
    pdb_select_model,
    pdb_strip_solvent,
    rewrite_pdb,
)
from .libraries import LibraryEntry, ResidueLibrary, default_search_path, load_libraries
from .lines import DELETE, PDB_FIELDS, EditInstruction, PdbField, is_atom_line, pdb_edit_line, pdb_extract_info
from .prep import prep_pdb4tleap
from .residues import (
    ADDITIVES,
    CANONICAL_RESIDUES,
    IONS,
    METALS,
    NCAA_TABLE,
    SALTS,
    WATERS,
    NcaaSpec,
    ResidueTemplate,
    canonical_name,
    is_canonical,
    is_hydrogen,
    residue_template,
    solvent_category,
)

__all__ = [
    "ADDITIVES",
    "canonical_name",
    "CANONICAL_RESIDUES",
    "default_search_path",
    "DELETE",
    "EditInstruction",
    "EditResult",
    "Finding",
    "IONS",
    "is_atom_line",
    "is_canonical",
    "is_hydrogen",
    "LibraryEntry",
    "load_libraries",
    "METALS",
    "NCAA_TABLE",
    "NcaaSpec",
    "pdb_check",
    "pdb_convert_residues",
    "pdb_edit_line",
    "pdb_extract_info",
    "PDB_FIELDS",
    "pdb_remove_anisou",
    "pdb_remove_hydrogens",
    "pdb_select_altloc",
    "pdb_select_model",
    "pdb_strip_solvent",
    "PdbField",
    "PdbReport",
    "PreparationInstruction",
    "PreparationPlan",
    "prep_pdb4tleap",
    "read_residues",
    "residue_template",
    "ResidueId",
    "ResidueLibrary",
    "ResidueRecord",
    "ResidueTemplate",
    "rewrite_pdb",
    "SALTS",
    "solvent_category",
    "TRDY_SUFFIX",
    "WATERS",
]
