"""Build one or more Systems and run production repeats synchronously.

The PDB argument may be one file or a directory. AmberTools and the selected
engine must be available on PATH.

Usage:
    python examples/pdb_to_3x10ns.py system.pdb --root ./run
    python examples/pdb_to_3x10ns.py ./pdbs --root ./run
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from prowaps import Experiment


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("pdb", type=Path, help="PDB file or directory of PDB files")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("./run"),
        help="Experiment output directory",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--duration-ns", type=float, default=10.0)
    parser.add_argument("--engine", default="pmemd.cuda")
    args = parser.parse_args()

    experiment = Experiment(args.root)
    experiment.tleap(args.pdb)
    created = experiment.runMD(
        preprod="RBsimple",
        production="default",
        repeats=args.repeats,
        duration_ns=args.duration_ns,
        engine=args.engine,
    )

    total = sum(len(indices) for indices in created.values())
    print(
        f"Done: {len(created)} System(s), {total} Simulation(s) "
        f"x {args.duration_ns:g} ns under {args.root}"
    )
    for system, indices in created.items():
        for index in indices:
            print(f"  {system}/sim{index:02d}")
    print(f"Lifecycle record: {experiment.layout.log_path}")


if __name__ == "__main__":
    main()
