"""Rewrite non-canonical amino acids to their natural counterparts.

This module is now a thin compatibility shim. The work moved to
:mod:`prowaps.pdbtools`, where it belongs: rewriting residue names and atom
names is PDB editing, not Amber wrapping, and doing it there means it shares
the single column-offset table and the single ncAA lookup with every other
PDB editor instead of carrying private copies of both.

Prefer :func:`prowaps.pdbtools.pdb_convert_residues` in new code. It does
everything this did, plus an ``inplace=`` option and an ``only=`` filter for
converting a chosen subset (which is what an interactive "ask first" caller
needs). :func:`convert_ncaas` remains as the name existing scripts import.

The conversion table itself lives at
:data:`prowaps.pdbtools.NCAA_TABLE` and is re-exported here unchanged.
"""

from __future__ import annotations

import logging
from pathlib import Path

from ..core import PathLike
from ..pdbtools import NCAA_TABLE, NcaaSpec, pdb_convert_residues

log = logging.getLogger(__name__)

__all__ = ["NCAA_TABLE", "NcaaSpec", "convert_ncaas"]


def convert_ncaas(
    pdb_in: PathLike,
    pdb_out: PathLike | None = None,
    *,
    residues: dict[str, NcaaSpec] | None = None,
) -> Path:
    """Rewrite non-canonical amino acids in ``pdb_in`` to their natural form.

    Retained for existing callers; new code should use
    :func:`prowaps.pdbtools.pdb_convert_residues` directly, which takes the
    same arguments plus ``inplace=`` and ``only=``.

    :param pdb_in: Source PDB.
    :param pdb_out: Destination. Defaults to ``<stem>_ncaa.pdb`` next to the
        input, so the original is never overwritten implicitly. (Note this
        differs from ``pdb_convert_residues``'s own default suffix, which is
        ``_conv`` -- the name is kept here so existing scripts still find
        the file they expect.)
    :param residues: Override the default :data:`NCAA_TABLE`.
    :returns: Path to the rewritten PDB.
    """
    pdb_in = Path(pdb_in).expanduser()
    if pdb_out is None:
        pdb_out = pdb_in.with_name(f"{pdb_in.stem}_ncaa.pdb")
    return pdb_convert_residues(pdb_in, pdb_out, residues=residues)
