"""Generate ``pdbtools/_templates.py`` from AmberTools' own residue libraries.

The atom names a residue is *allowed* to have are not a matter of opinion --
they are exactly what the force field's library says, and getting one wrong
means ``pdb_check_residues`` either passes a PDB that tleap will reject
("atom does not have a type") or flags a perfectly good one. So the table is
generated from the real ``.lib`` files rather than typed from memory.

Run this whenever the target force field changes::

    source $AMBERHOME/amber.sh
    python tools/gen_residue_templates.py > src/prowaps/pdbtools/_templates.py

The libraries loaded here are the ones ``leaprc.protein.ff14SB`` itself loads
(see ``$AMBERHOME/dat/leap/cmd/leaprc.protein.ff14SB``): the internal residue
set plus the N- and C-terminal variants, which carry the extra atoms
(``H1/H2/H3``, ``OXT``) that make terminal residues legitimately differ from
their internal form.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

#: (library file, terminus tag). Terminal libraries name their units NALA/CALA;
#: the tag is what we re-key them under after stripping that prefix.
LIBRARIES = [
    ("amino12.lib", ""),
    ("aminont12.lib", "N"),
    ("aminoct12.lib", "C"),
]

_ENTRY_RE = re.compile(r'^!entry\.(?P<unit>\S+)\.unit\.atoms table')
_OTHER_ENTRY_RE = re.compile(r"^!entry\.")
_ATOM_RE = re.compile(
    r'^\s*"(?P<name>[^"]+)"\s+"(?P<type>[^"]+)"'
    r'(?:\s+\S+){4}\s+(?P<elmnt>-?\d+)\s'
)


def parse_library(path: Path) -> dict[str, list[tuple[str, int]]]:
    """``{unit name: [(atom name, atomic number), ...]}`` for one ``.lib``."""
    units: dict[str, list[tuple[str, int]]] = {}
    current: str | None = None
    for line in path.read_text().splitlines():
        entry = _ENTRY_RE.match(line)
        if entry:
            current = entry.group("unit")
            units[current] = []
            continue
        if _OTHER_ENTRY_RE.match(line):
            current = None  # a different table (bonds, positions, ...)
            continue
        if current is None:
            continue
        atom = _ATOM_RE.match(line)
        if atom:
            units[current].append((atom.group("name"), int(atom.group("elmnt"))))
    return units


def unit_to_residue(unit: str, terminus: str) -> str:
    """``NALA`` + ``"N"`` -> ``ALA``; an internal unit is already the name."""
    if terminus and unit.startswith(terminus) and len(unit) > 3:
        return unit[1:]
    return unit


def main() -> int:
    amberhome = os.environ.get("AMBERHOME")
    if not amberhome:
        print("AMBERHOME is not set; source amber.sh first", file=sys.stderr)
        return 1
    libdir = Path(amberhome) / "dat" / "leap" / "lib"

    # {(residue, terminus): (heavy names, hydrogen names)}
    table: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    for filename, terminus in LIBRARIES:
        path = libdir / filename
        if not path.exists():
            print(f"missing library: {path}", file=sys.stderr)
            return 1
        for unit, atoms in parse_library(path).items():
            residue = unit_to_residue(unit, terminus)
            heavy = [n for n, z in atoms if z != 1]
            hydrogens = [n for n, z in atoms if z == 1]
            table[(residue, terminus)] = (heavy, hydrogens)

    out = sys.stdout
    out.write('"""Canonical residue atom names, generated -- do not edit by hand.\n\n')
    out.write("Regenerate with ``python tools/gen_residue_templates.py`` after sourcing\n")
    out.write("AmberTools; see that script for why this is generated rather than typed.\n\n")
    out.write("Source libraries: " + ", ".join(f for f, _ in LIBRARIES) + "\n")
    out.write('"""\n\nfrom __future__ import annotations\n\n')
    out.write("#: ``{(residue name, terminus): (heavy atoms, hydrogens)}`` where terminus\n")
    out.write('#: is ``""`` (internal), ``"N"`` or ``"C"``. Names are exactly the force\n')
    out.write("#: field's own, so a PDB atom absent from the relevant tuple is precisely\n")
    out.write('#: what makes tleap say "atom does not have a type".\n')
    out.write("RESIDUE_ATOMS: dict[tuple[str, str], tuple[frozenset[str], frozenset[str]]] = {\n")
    for (residue, terminus) in sorted(table):
        heavy, hydrogens = table[(residue, terminus)]
        out.write(f"    ({residue!r}, {terminus!r}): (\n")
        out.write(f"        frozenset({sorted(heavy)!r}),\n")
        out.write(f"        frozenset({sorted(hydrogens)!r}),\n")
        out.write("    ),\n")
    out.write("}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
