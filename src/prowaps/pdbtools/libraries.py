"""Layer 2: where a non-canonical residue's parameters might already live.

A residue outside the force field's stock libraries is only a *problem* if
nobody has parameterised it. Plenty of people have a personal collection --
a phosphoserine they built once, a cofactor they use in every experiment -- and
a checker that reports those as fatal is crying wolf, which trains you to
ignore it.

So residue checking consults a search path before it calls anything
unparameterised. The path is ordered most-specific-first, so a experiment can
override a personal library and a personal library can override the packaged
one:

1. directories passed explicitly to :func:`load_libraries`
2. ``$PROWAPS_LIB_PATH`` (``:``-separated, like ``$PATH``)
3. ``<experiment>/libs/`` for the experiment being worked on, when one is given
4. ``~/.prowaps/lib/`` -- the personal library
5. the packaged built-ins

A library entry is a residue name plus the files tleap would need to load it:
a unit definition (``.lib``/``.off``, or a ``.prepin``/``.prepi``) and usually
one or more ``.frcmod`` files. Both layouts are recognised::

    ~/.prowaps/lib/SEP.lib          # flat, named after the residue
    ~/.prowaps/lib/SEP.frcmod
    ~/.prowaps/lib/SEP/             # or a directory per residue
        SEP.lib
        SEP.frcmod

This module only *finds and describes* what is available -- it does not write
tleap input. Wiring these into the parameterisation step is a separate
concern (see the ``extra_libs`` task in AGENT_BRIEF.md), deliberately kept
apart so that checking a PDB never depends on being able to run tleap.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from ..core import PathLike

log = logging.getLogger(__name__)

#: Environment variable holding extra library directories, ``:``-separated.
LIB_PATH_ENV = "PROWAPS_LIB_PATH"

#: Where a user's own library lives by default.
USER_LIB_DIR = Path("~/.prowaps/lib")

#: Directory name a experiment uses for libraries local to it.
EXPERIMENT_LIB_DIRNAME = "libs"

#: Suffixes that define a residue's structure and charges (its "unit").
UNIT_SUFFIXES = (".lib", ".off", ".prepin", ".prepi", ".prep")

#: Suffixes carrying missing force-field parameters for that unit.
FRCMOD_SUFFIXES = (".frcmod",)

#: Suffixes that describe geometry only -- useful, but not sufficient alone.
EXTRA_SUFFIXES = (".mol2", ".pdb")

_LIB_ENTRY_RE = re.compile(r"^!entry\.(?P<unit>\S+)\.unit\.atoms table")
_LIB_OTHER_ENTRY_RE = re.compile(r"^!entry\.")
_LIB_ATOM_RE = re.compile(r'^\s*"(?P<name>[^"]+)"\s+"(?P<type>[^"]+)"')


@dataclass(frozen=True)
class LibraryEntry:
    """One non-canonical residue that has parameters somewhere on the path."""

    name: str
    source: Path
    unit_files: tuple[Path, ...] = ()
    frcmod_files: tuple[Path, ...] = ()
    extra_files: tuple[Path, ...] = ()
    atoms: frozenset[str] = frozenset()
    """Atom names read out of the unit file, when its format was parseable.

    Empty means "not determined", never "no atoms" -- ``.prepin`` is a
    positional format this module does not parse. Callers must treat an empty
    set as "cannot verify atom names", not as a failed check.
    """

    @property
    def has_unit(self) -> bool:
        return bool(self.unit_files)

    @property
    def has_parameters(self) -> bool:
        return bool(self.frcmod_files)

    @property
    def is_complete(self) -> bool:
        """Whether tleap has everything it needs for this residue.

        A unit alone is often enough -- a residue built entirely from atom
        types the loaded force field already knows needs no ``frcmod``. So
        this is deliberately not ``has_unit and has_parameters``; an entry
        with a unit is usable, and a missing ``frcmod`` is reported as a
        warning by the caller rather than treated as absence.
        """
        return self.has_unit

    def describe(self) -> str:
        bits = [f"{len(self.unit_files)} unit"]
        if self.frcmod_files:
            bits.append(f"{len(self.frcmod_files)} frcmod")
        return f"{self.name} ({', '.join(bits)}) from {self.source}"


def _parse_lib_atoms(path: Path) -> dict[str, frozenset[str]]:
    """``{unit name: atom names}`` from an Amber OFF/``.lib`` file."""
    units: dict[str, set[str]] = {}
    current: str | None = None
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError) as exc:
        log.warning("could not read library %s: %s", path, exc)
        return {}
    for line in text.splitlines():
        entry = _LIB_ENTRY_RE.match(line)
        if entry:
            current = entry.group("unit")
            units[current] = set()
            continue
        if _LIB_OTHER_ENTRY_RE.match(line):
            current = None
            continue
        if current is None:
            continue
        atom = _LIB_ATOM_RE.match(line)
        if atom:
            units[current].add(atom.group("name"))
    return {name: frozenset(atoms) for name, atoms in units.items()}


def default_search_path(
    extra: Iterable[PathLike] = (),
    *,
    experiment_dir: PathLike | None = None,
) -> list[Path]:
    """The ordered library search path. Most specific first.

    Non-existent directories are kept out rather than raising: a user with no
    ``~/.prowaps/lib`` is the normal case, not an error.
    """
    candidates: list[Path] = [Path(p).expanduser() for p in extra]

    env = os.environ.get(LIB_PATH_ENV, "")
    candidates += [Path(p).expanduser() for p in env.split(os.pathsep) if p.strip()]

    if experiment_dir is not None:
        candidates.append(Path(experiment_dir).expanduser() / EXPERIMENT_LIB_DIRNAME)

    candidates.append(USER_LIB_DIR.expanduser())
    candidates.append(Path(__file__).parent / "data" / "lib")

    seen: set[Path] = set()
    out: list[Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:  # pragma: no cover -- unreadable mount point
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


class ResidueLibrary:
    """Every non-canonical residue found on one search path.

    Earlier directories win, so a experiment-local definition shadows a personal
    one and a personal one shadows the packaged default -- the same precedence
    ``$PATH`` has, for the same reason.
    """

    def __init__(self, entries: dict[str, LibraryEntry], search_path: Sequence[Path]):
        self._entries = entries
        self.search_path = list(search_path)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.strip().upper() in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(sorted(self._entries))

    def get(self, name: str) -> LibraryEntry | None:
        """The entry for ``name``, or ``None`` if the path has nothing for it."""
        return self._entries.get(name.strip().upper())

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._entries)

    def __repr__(self) -> str:
        return f"ResidueLibrary({len(self._entries)} residue(s), {len(self.search_path)} dir(s))"


def _collect(directory: Path) -> dict[str, list[Path]]:
    """``{residue name: files}`` for one library directory.

    Handles both layouts: files named after the residue directly in the
    directory, and one subdirectory per residue.
    """
    by_name: dict[str, list[Path]] = {}
    known = UNIT_SUFFIXES + FRCMOD_SUFFIXES + EXTRA_SUFFIXES

    for path in sorted(directory.iterdir()):
        if path.is_dir():
            for child in sorted(path.iterdir()):
                if child.is_file() and child.suffix.lower() in known:
                    by_name.setdefault(path.name.upper(), []).append(child)
        elif path.is_file() and path.suffix.lower() in known:
            by_name.setdefault(path.stem.upper(), []).append(path)
    return by_name


def load_libraries(
    extra: Iterable[PathLike] = (),
    *,
    experiment_dir: PathLike | None = None,
    search_path: Sequence[PathLike] | None = None,
) -> ResidueLibrary:
    """Scan the search path and index every residue it defines.

    :param extra: Additional directories, checked before everything else.
    :param experiment_dir: An experiment root, whose ``libs/`` is added to the path.
    :param search_path: Replace the default path entirely rather than
        extending it. Mainly for tests.
    """
    if search_path is not None:
        path = [Path(p).expanduser().resolve() for p in search_path]
        path = [p for p in path if p.is_dir()]
    else:
        path = default_search_path(extra, experiment_dir=experiment_dir)

    entries: dict[str, LibraryEntry] = {}
    for directory in path:
        for name, files in _collect(directory).items():
            if name in entries:
                continue  # earlier directory wins

            units = tuple(f for f in files if f.suffix.lower() in UNIT_SUFFIXES)
            if not units:
                continue

            atoms: set[str] = set()
            for unit in units:
                if unit.suffix.lower() in (".lib", ".off"):
                    for unit_name, unit_atoms in _parse_lib_atoms(unit).items():
                        if unit_name.upper() == name:
                            atoms |= unit_atoms

            entries[name] = LibraryEntry(
                name=name,
                source=directory,
                unit_files=units,
                frcmod_files=tuple(f for f in files if f.suffix.lower() in FRCMOD_SUFFIXES),
                extra_files=tuple(f for f in files if f.suffix.lower() in EXTRA_SUFFIXES),
                atoms=frozenset(atoms),
            )

    log.debug("residue libraries: %d entry/entries across %s", len(entries), path)
    return ResidueLibrary(entries, path)
