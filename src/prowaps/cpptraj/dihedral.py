"""cpptraj-backed dihedral calculations and residue-aware conveniences.

The generic :func:`dihedral` accepts native cpptraj atom selections. The named
torsions resolve one native residue selection through
a renumbered Amber topology, validate every atom and polymer link, then
delegate to the generic calculation. Keeping the geometry in cpptraj and the
residue interpretation in Python makes both APIs useful.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
import pandas as pd

from ..core import (
    Executor,
    PathLike,
    cpptraj_path,
    ensure_dir,
    render_to_file,
    resolve_path,
    run_cpptraj,
)
from ..MD.prmtop import read_prmtop_flag
from ..plot.export import raw_graph_formats, write_raw_graphs
from .selections import resolve_one_sele, validate_sele

_CHI_ATOMS = {
    **{name: "CG" for name in (
        "ARG", "ASH", "ASN", "ASP", "GLH", "GLN", "GLU", "HID", "HIE", "HIP",
        "HIS", "HYP", "LEU", "LYN", "LYS", "MET", "PHE", "PRO", "TRP", "TYR",
    )},
    **{name: "SG" for name in ("CYM", "CYS", "CYX")},
    **{name: "CG1" for name in ("ILE", "VAL")},
    "SER": "OG",
    "THR": "OG1",
}
_NO_CHI = frozenset({"ALA", "GLY"})
_PURINES = frozenset({"A", "G", "DA", "DG"})
_PYRIMIDINES = frozenset({"C", "U", "T", "DC", "DU", "DT"})

# (relative residue, atom name).  Relative neighbours are resolved through
# the covalent backbone bond rather than author number arithmetic.
_TORSIONS: dict[str, tuple[tuple[int, str], ...]] = {
    "phi": ((-1, "C"), (0, "N"), (0, "CA"), (0, "C")),
    "psi": ((0, "N"), (0, "CA"), (0, "C"), (1, "N")),
    "omega": ((-1, "CA"), (-1, "C"), (0, "N"), (0, "CA")),
    "alpha": ((-1, "O3'"), (0, "P"), (0, "O5'"), (0, "C5'")),
    "beta": ((0, "P"), (0, "O5'"), (0, "C5'"), (0, "C4'")),
    "gamma": ((0, "O5'"), (0, "C5'"), (0, "C4'"), (0, "C3'")),
    "delta": ((0, "C5'"), (0, "C4'"), (0, "C3'"), (0, "O3'")),
    "epsilon": ((0, "C4'"), (0, "C3'"), (0, "O3'"), (1, "P")),
    "zeta": ((0, "C3'"), (0, "O3'"), (1, "P"), (1, "O5'")),
}


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise ValueError("name must be a non-empty output basename")
    if any(ch in name for ch in ("/", "\\", "\x00")) or any(ord(ch) < 32 for ch in name):
        raise ValueError("name must be a safe basename, not a path")
    return name


def dihedral(
    top: PathLike,
    traj: PathLike | Sequence[PathLike],
    *,
    sele_list: Sequence[str],
    name: str,
    out_dir: PathLike | None = None,
    range360: bool = True,
    executor: Executor | None = None,
    graph_dir: PathLike | None = None,
    write_html: bool = False,
    write_png: bool = False,
    write_svg: bool = False,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Calculate the torsion described by four cpptraj atom selections.

    The returned DataFrame is cpptraj's table exactly as read. This raw layer
    does not rename columns, add time, convert units, or rewrite ``.dat``.
    """
    formats = raw_graph_formats(graph_dir, write_html, write_png, write_svg, overwrite)
    top_path = resolve_path(top, kind="topology")
    seles = list(sele_list)
    if len(seles) != 4 or any(not isinstance(sele, str) or not sele.strip() for sele in seles):
        raise ValueError("dihedral() requires exactly four non-empty selections in sele_list")
    seles = [validate_sele(top_path, sele, executor=executor) for sele in seles]
    if not isinstance(range360, bool):
        raise TypeError("range360 must be a bool")

    trajs = [traj] if isinstance(traj, (str, Path)) else list(traj)
    if not trajs:
        raise ValueError("dihedral() requires at least one trajectory")
    traj_paths = [resolve_path(item, kind="trajectory") for item in trajs]
    output_name = _validate_name(name)
    temporary = TemporaryDirectory(prefix="prowaps_") if out_dir is None else None
    if temporary is not None:
        output_dir = Path(temporary.name)
    else:
        assert out_dir is not None
        output_dir = ensure_dir(out_dir)
    dat_path = output_dir / f"{output_name}.dat"
    script_path = output_dir / f"{output_name}.in"

    try:
        render_to_file(
            "dihedral.in",
            script_path,
            top=cpptraj_path(top_path, cwd=output_dir),
            trajin_lines="\n".join(f"trajin {cpptraj_path(path, cwd=output_dir)}" for path in traj_paths),
            sele1=seles[0],
            sele2=seles[1],
            sele3=seles[2],
            sele4=seles[3],
            out=cpptraj_path(dat_path, cwd=output_dir),
            range360="range360" if range360 else "",
        )
        run_cpptraj(script_path, cwd=output_dir, executor=executor)

        df = pd.read_csv(dat_path, sep=r"\s+", engine="python")
        required = {"#Frame", "dihedral_calc"}
        if not required.issubset(df.columns):
            raise ValueError(
                f"cpptraj dihedral output must contain {sorted(required)}, got {list(df.columns)}"
            )
        frame = pd.to_numeric(df["#Frame"], errors="raise")
        values = pd.to_numeric(df["dihedral_calc"], errors="raise")
        if df.empty or not np.isfinite(frame.to_numpy(dtype=float)).all() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError("cpptraj dihedral output must be non-empty and finite")
        write_raw_graphs(df, graph_dir, name, formats, overwrite, "dihedral_calc", "Dihedral (degrees)")
        return df
    finally:
        if temporary is not None:
            temporary.cleanup()


@dataclass(frozen=True)
class _Residue:
    index: int
    name: str
    chain: str
    author_number: int | None
    atoms: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class _TopologyResidues:
    residues: dict[int, _Residue]
    bonds: frozenset[tuple[int, int]]


def _read_topology(top: PathLike) -> _TopologyResidues:
    """Read the small Amber-topology subset needed by named torsions."""
    top_path = resolve_path(top, kind="topology")
    try:
        labels = [str(value).upper() for value in read_prmtop_flag(top_path, "RESIDUE_LABEL")]
        pointers = [int(value) for value in read_prmtop_flag(top_path, "RESIDUE_POINTER")]
        atom_names = [str(value).upper() for value in read_prmtop_flag(top_path, "ATOM_NAME")]
    except KeyError as exc:
        raise ValueError(
            "named dihedral functions require an Amber prmtop containing ATOM_NAME and "
            "RESIDUE_POINTER; use generic dihedral() for an arbitrary topology"
        ) from exc
    if len(labels) != len(pointers):
        raise ValueError(f"{top_path}: residue labels and pointers disagree")

    try:
        numbers = [int(value) for value in read_prmtop_flag(top_path, "RESIDUE_NUMBER")]
        chains = [
            str(value)
            for value in read_prmtop_flag(
                top_path,
                "RESIDUE_CHAINID",
                preserve_empty=True,
            )
        ]
    except KeyError as exc:
        raise ValueError(
            f"{top_path.name} has no embedded author numbering. Rebuild through "
            "Experiment.tleap(), or use generic dihedral() with explicit selections."
        ) from exc
    if len(numbers) != len(labels) or len(chains) < len(labels):
        raise ValueError(
            f"{top_path.name} has incomplete embedded residue numbering or chain IDs"
        )
    chains = chains[:len(labels)]

    residues: dict[int, _Residue] = {}
    for index, label in enumerate(labels, start=1):
        start = pointers[index - 1] - 1
        stop = (pointers[index] - 1) if index < len(pointers) else len(atom_names)
        atoms: dict[str, list[int]] = {}
        for atom_index, atom in enumerate(atom_names[start:stop], start=start + 1):
            atoms.setdefault(atom, []).append(atom_index)
        residues[index] = _Residue(
            index=index,
            name=label,
            chain=chains[index - 1],
            author_number=numbers[index - 1],
            atoms={atom: tuple(indices) for atom, indices in atoms.items()},
        )

    bond_values: list[int] = []
    try:
        bond_values = [int(value) for value in read_prmtop_flag(top_path, "BONDS_WITHOUT_HYDROGEN")]
    except KeyError:
        pass
    bonds = set()
    for left, right, _parameter in zip(bond_values[0::3], bond_values[1::3], bond_values[2::3]):
        a, b = left // 3 + 1, right // 3 + 1
        bonds.add((min(a, b), max(a, b)))
    return _TopologyResidues(residues=residues, bonds=frozenset(bonds))


def _only_atom(residue: _Residue, atom: str, *, torsion: str, author: str) -> int:
    found = residue.atoms.get(atom.upper(), ())
    if len(found) != 1:
        what = "missing" if not found else "duplicate"
        raise ValueError(
            f"{torsion} for {author}: {what} required atom {atom!r} in topology "
            f"residue {residue.index} ({residue.name})"
        )
    return found[0]


def _residue_for_atom(topology: _TopologyResidues, atom: int) -> _Residue:
    for residue in topology.residues.values():
        if any(atom in atoms for atoms in residue.atoms.values()):
            return residue
    raise ValueError(f"atom {atom} is not assigned to a topology residue")


def _neighbour(
    topology: _TopologyResidues,
    current: _Residue,
    *,
    direction: int,
    torsion: str,
    author: str,
) -> _Residue:
    if not topology.bonds:
        raise ValueError(
            f"{torsion} for {author}: topology has no BONDS_WITHOUT_HYDROGEN data "
            "to validate the required neighbouring residue"
        )
    if direction == -1:
        current_atom, neighbour_atom = ("N", "C") if torsion in {"phi", "omega"} else ("P", "O3'")
    elif direction == 1:
        current_atom, neighbour_atom = ("C", "N") if torsion == "psi" else ("O3'", "P")
    else:  # pragma: no cover - callers use only +/- 1
        raise ValueError("neighbour direction must be +/-1")
    current_index = _only_atom(current, current_atom, torsion=torsion, author=author)
    candidates = []
    for a, b in topology.bonds:
        other = b if a == current_index else a if b == current_index else None
        if other is None:
            continue
        candidate = _residue_for_atom(topology, other)
        if candidate.index == current.index or candidate.chain != current.chain:
            continue
        if other in candidate.atoms.get(neighbour_atom, ()):
            candidates.append(candidate)
    if len(candidates) != 1:
        side = "previous" if direction == -1 else "next"
        raise ValueError(
            f"{torsion} for {author}: required {side} covalently connected residue is "
            f"missing or ambiguous (chain break or terminus)"
        )
    return candidates[0]


def _nucleic_atoms(residue: _Residue, torsion: str, author: str) -> tuple[tuple[int, str], ...]:
    base = residue.name.rstrip("35")
    if base in _PURINES:
        tail = ((0, "N9"), (0, "C4"))
    elif base in _PYRIMIDINES:
        tail = ((0, "N1"), (0, "C2"))
    else:
        raise ValueError(
            f"{torsion} for {author}: {residue.name!r} is not a supported canonical nucleotide; "
            "use generic dihedral() for modified residues"
        )
    first = {"nucleic_chi": "O4'", "h1p": "H1'", "c2p": "C2'"}[torsion]
    return ((0, first), (0, "C1'"), *tail)


def _daughter_seles(
    top: PathLike,
    sele: str,
    torsion: str,
    *,
    executor: Executor | None = None,
) -> tuple[str, ...]:
    topology = _read_topology(top)
    residue_index = resolve_one_sele(top, sele, executor=executor)
    current = topology.residues.get(residue_index)
    if current is None:
        raise ValueError(
            f"daughter-dihedral sele {sele!r} selected residue {residue_index}, "
            "which is absent from the parsed topology"
        )
    atoms: tuple[tuple[int, str], ...]
    if torsion == "chi":
        if current.name in _NO_CHI:
            raise ValueError(f"chi for {sele}: {current.name} has no protein chi1 torsion")
        try:
            atoms = ((0, "N"), (0, "CA"), (0, "CB"), (0, _CHI_ATOMS[current.name]))
        except KeyError as exc:
            raise ValueError(
                f"chi for {sele}: unsupported residue {current.name!r}; use generic dihedral()"
            ) from exc
    elif torsion in {"nucleic_chi", "h1p", "c2p"}:
        atoms = _nucleic_atoms(current, torsion, sele)
    else:
        atoms = _TORSIONS[torsion]

    relative = {0: current}
    if any(offset == -1 for offset, _ in atoms):
        relative[-1] = _neighbour(topology, current, direction=-1, torsion=torsion, author=sele)
    if any(offset == 1 for offset, _ in atoms):
        relative[1] = _neighbour(topology, current, direction=1, torsion=torsion, author=sele)
    seles = []
    for offset, atom in atoms:
        target = relative[offset]
        atom_index = _only_atom(target, atom, torsion=torsion, author=sele)
        seles.append(f"@{atom_index}")
    return tuple(seles)


def _daughter(
    torsion: str,
    top: PathLike,
    traj: PathLike | Sequence[PathLike],
    sele: str,
    *,
    name: str,
    out_dir: PathLike | None = None,
    range360: bool = True,
    executor: Executor | None = None,
) -> pd.DataFrame:
    seles = _daughter_seles(top, sele, torsion, executor=executor)
    result = dihedral(
        top, traj, sele_list=seles, out_dir=out_dir, name=name, range360=range360,
        executor=executor,
    )
    result.attrs.update({"torsion": torsion, "sele": sele, "sele_list": seles})
    return result


def _named(
    torsion, top, traj, sele, *, name, out_dir, range360, executor,
    graph_dir, write_html, write_png, write_svg, overwrite,
):
    formats = raw_graph_formats(graph_dir, write_html, write_png, write_svg, overwrite)
    result = _daughter(
        torsion, top, traj, sele, name=name, out_dir=out_dir,
        range360=range360, executor=executor,
    )
    write_raw_graphs(
        result, graph_dir, name, formats, overwrite, "dihedral_calc", f"{torsion} (degrees)",
    )
    return result


def alpha(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "alpha", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def beta(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "beta", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def gamma(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "gamma", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def delta(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "delta", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def epsilon(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "epsilon", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def zeta(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "zeta", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def nucleic_chi(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "nucleic_chi", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def c2p(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "c2p", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def h1p(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "h1p", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def phi(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "phi", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def psi(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "psi", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def omega(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "omega", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def chi(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "chi", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )


def pchi(
    top, traj, sele, *, name, out_dir=None, range360=True, executor=None,
    graph_dir=None, write_html=False, write_png=False, write_svg=False, overwrite=False,
):
    return _named(
        "chi", top, traj, sele, name=name, out_dir=out_dir, range360=range360,
        executor=executor, graph_dir=graph_dir, write_html=write_html, write_png=write_png,
        write_svg=write_svg, overwrite=overwrite,
    )

__all__ = [
    "alpha", "beta", "c2p", "chi", "delta", "dihedral", "epsilon", "gamma", "h1p",
    "nucleic_chi", "omega", "pchi", "phi", "psi", "zeta",
]
