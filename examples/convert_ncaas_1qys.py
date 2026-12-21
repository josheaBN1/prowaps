"""Convert the MSE (selenomethionine) residues in 1qys_p4a.pdb to MET.

Usage:
    python examples/convert_ncaas_1qys.py
"""

from __future__ import annotations

import logging
from pathlib import Path

from prowaps.MD import convert_ncaas

PDB_IN = Path("1qys_p4a.pdb")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = convert_ncaas(PDB_IN)
    print(f"Wrote {out}")
