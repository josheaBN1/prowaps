"""Test doubles.

:class:`FakeExecutor` impersonates tleap / pmemd / cpptraj by writing plausible
output files, so a complete Experiment can run without AmberTools or a GPU.

This exists because every subprocess call goes through the ``Executor`` seam.
It is the concrete payoff of that indirection: scientific orchestration can be
tested in milliseconds rather than GPU-days.

The synthetic RMSD trace is an exponential approach to a plateau::

    rmsd(t) = plateau * (1 - exp(-t / tau)) + noise

so a short trajectory looks like it is still climbing (unstable) and a long one
goes flat (stable). Give each replicate a different ``tau`` to make some
converge sooner than others.
"""

from __future__ import annotations

import re
import shlex
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .core.executor import CommandResult
from .core.units import DEFAULT_NS_PER_FRAME


@dataclass
class FakeExecutor:
    """Simulates AmberTools by fabricating output files."""

    tau_by_sim: dict[str, float] = field(default_factory=dict)
    default_tau: float = 7.0
    plateau: float = 2.0
    noise: float = 0.02
    seed: int = 0
    ns_per_frame: float = DEFAULT_NS_PER_FRAME

    calls: list[list[str]] = field(default_factory=list)
    #: trajectory path -> number of frames it contains
    _frames: dict[Path, int] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def run(self, argv, *, cwd=None, check=True) -> CommandResult:
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        tool = Path(argv[0]).name
        cwd = Path(cwd) if cwd else Path.cwd()

        stdout = ""
        if tool == "tleap":
            self._tleap(argv, cwd)
        elif tool.startswith(("pmemd", "sander")):
            self._amber(argv, cwd)
        elif tool == "cpptraj":
            stdout = self._cpptraj(argv, cwd)
        else:
            raise AssertionError(f"FakeExecutor does not know tool {tool!r}")

        return CommandResult(argv, 0, stdout, "")

    # ------------------------------------------------------------------
    #: How many solvent residues fake solvation adds. Small, but enough that
    #: solute and solvent are distinguishable, which is what topology
    #: renumbering needs to exercise its disjoint-range logic.
    fake_waters: int = 12
    fake_ions: int = 2

    def _tleap(self, argv, cwd: Path) -> None:
        script = Path(argv[argv.index("-f") + 1])
        prefix = "system"
        pdb_output = None
        pdb = None
        for line in script.read_text().splitlines():
            stripped = line.strip()
            if stripped.startswith("saveamberparm"):
                prefix = shlex.split(stripped)[2].rsplit(".", 1)[0]
            elif stripped.startswith("savepdb"):
                pdb_output = Path(shlex.split(stripped)[2])
            elif "loadpdb" in stripped:
                pdb = Path(shlex.split(stripped.split("loadpdb", 1)[1].strip())[0])

        (cwd / f"{prefix}.inpcrd").write_text("fake inpcrd\n")
        (cwd / (pdb_output or Path(f"{prefix}.pdb"))).write_text(self._fake_pdb(pdb))
        (cwd / f"{prefix}.prmtop").write_text(self._fake_prmtop(pdb))
        (cwd / "leap.log").write_text("fake tleap log\n")

    def _fake_pdb(self, pdb: Path | None) -> str:
        """Produce a small but structurally valid tleap-like output PDB."""
        from .pdbtools import pdb_edit_line, read_residues, solvent_category

        residues = [] if pdb is None or not pdb.exists() else read_residues(pdb)[0]
        lines: list[str] = []
        serial = 1
        output_residue = 1
        for residue in residues:
            if solvent_category(residue.id.name) is not None:
                continue
            for line in residue.lines:
                rewritten = pdb_edit_line(line, "atom_number", serial)
                rewritten = pdb_edit_line(rewritten, "chain_id", "")
                rewritten = pdb_edit_line(rewritten, "residue_number", output_residue)
                rewritten = pdb_edit_line(rewritten, "insertion_code", "")
                assert rewritten is not None
                lines.append(rewritten)
                serial += 1
            lines.append(
                self._pdb_atom(serial, "H", residue.id.name, "", output_residue, "", "H")
            )
            serial += 1
            output_residue += 1
        number = (max((residue.id.number for residue in residues), default=0) + 1)
        for _ in range(self.fake_ions):
            lines.append(self._pdb_atom(serial, "NA", "Na+", "", number, "", "NA", record="HETATM"))
            serial += 1
            number += 1
        for _ in range(self.fake_waters):
            lines.append(self._pdb_atom(serial, "O", "WAT", "", number, "", "O", record="HETATM"))
            serial += 1
            number += 1
        return "\n".join(lines) + "\n"

    @staticmethod
    def _pdb_atom(
        serial: int,
        atom: str,
        residue: str,
        chain: str,
        number: int,
        icode: str,
        element: str,
        *,
        record: str = "ATOM",
    ) -> str:
        return (
            f"{record:<6}{serial:5d} {atom:<4} {residue:>3} {chain:1}{number:4d}{icode:1}"
            f"   {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}{1.0:6.2f}{0.0:6.2f}          {element:>2}"
        )

    def _fake_prmtop(self, pdb: Path | None) -> str:
        """A prmtop with a real ``RESIDUE_LABEL``, derived from the input PDB.

        Not decoration: high-level numbering restoration reads that section to align the
        topology against the structure, so a prmtop whose contents are the
        string "fake prmtop" cannot exercise it at all. Solvent residues are
        appended after the solute, in tleap's own order (ions, then water) --
        which is exactly the reordering that makes crystallographic waters
        unmatchable, so the fake reproduces the situation the real matcher
        has to cope with.
        """
        residues: list[str] = []
        residue_atoms: list[list[str]] = []
        if pdb is not None and pdb.exists():
            from .pdbtools import read_residues, solvent_category

            parsed, _ = read_residues(pdb)
            residues = [r.id.name for r in parsed if solvent_category(r.id.name) is None]
            by_residue: dict[tuple[str, int, str, str], list[str]] = {}
            for line in pdb.read_text().splitlines():
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                key = (
                    line[21:22].strip(),
                    int(line[22:26]),
                    line[26:27].strip(),
                    line[17:20].strip(),
                )
                by_residue.setdefault(key, []).append(line[12:16].strip())
            residue_atoms = [
                by_residue.get(
                    (r.id.chain.strip(), r.id.number, r.id.icode.strip(), r.id.name.strip()),
                    ["N", "CA", "C", "O"],
                )
                for r in parsed
                if solvent_category(r.id.name) is None
            ]
        if not residues:
            residues = ["ALA"]
            residue_atoms = [["N", "CA", "C", "O"]]
        residues += ["Na+"] * self.fake_ions + ["WAT"] * self.fake_waters
        residue_atoms += [["NA"] for _ in range(self.fake_ions)]
        residue_atoms += [["O"] for _ in range(self.fake_waters)]

        def fields(values: list[str]) -> str:
            packed = "".join(f"{value:<4}" for value in values)
            return "\n".join(packed[i:i + 80] for i in range(0, len(packed), 80))

        pointers = []
        atom_names: list[str] = []
        for atoms in residue_atoms:
            pointers.append(len(atom_names) + 1)
            atom_names.extend(atoms)
        bonds: list[int] = []
        offset = 0
        previous_c = None
        for atoms in residue_atoms:
            indices = {name: offset + index + 1 for index, name in enumerate(atoms)}
            for left, right in (("N", "CA"), ("CA", "C"), ("C", "O")):
                if left in indices and right in indices:
                    bonds.extend([(indices[left] - 1) * 3, (indices[right] - 1) * 3, 1])
            if previous_c is not None and "N" in indices:
                bonds.extend([(previous_c - 1) * 3, (indices["N"] - 1) * 3, 1])
            previous_c = indices.get("C")
            offset += len(atoms)

        def integers(values: list[int]) -> str:
            packed = "".join(f"{value:8d}" for value in values)
            return "\n".join(packed[i:i + 80] for i in range(0, len(packed), 80))

        return (
            "%VERSION  VERSION_STAMP = V0001.000  DATE = 01/01/00  00:00:00\n"
            "%FLAG TITLE\n%FORMAT(20a4)\nfake\n"
            "%FLAG RESIDUE_LABEL\n%FORMAT(20a4)\n" + fields(residues) + "\n"
            "%FLAG ATOM_NAME\n%FORMAT(20a4)\n" + fields(atom_names) + "\n"
            "%FLAG RESIDUE_POINTER\n%FORMAT(10I8)\n" + integers(pointers) + "\n"
            "%FLAG BONDS_WITHOUT_HYDROGEN\n%FORMAT(10I8)\n" + integers(bonds) + "\n"
        )

    def _amber(self, argv, cwd: Path) -> None:
        def opt(flag):
            return Path(argv[argv.index(flag) + 1]) if flag in argv else None

        mdin, mdout, rst, nc = opt("-i"), opt("-o"), opt("-r"), opt("-x")
        text = mdin.read_text(encoding="utf-8")

        def num(key, default=0):
            m = re.search(rf"{key}\s*=\s*(-?\d+)", text)
            return int(m.group(1)) if m else default

        if mdout:
            mdout.write_text("fake amber output\n")
        rst.write_text("fake restart\n")

        if nc is not None and num("imin") == 0:
            nstlim, ntwx = num("nstlim"), num("ntwx", 1)
            frames = max(nstlim // ntwx, 1) if ntwx else 1
            nc.write_text(f"fake frames {frames}\n")
            self._frames[nc.resolve()] = frames

    def _cpptraj(self, argv, cwd: Path) -> str:
        if "-ms" in argv or "-mr" in argv:
            return self._mask_selection(argv, cwd)
        if "-tl" in argv:
            trajectory = (cwd / argv[argv.index("-y") + 1]).resolve()
            count = self._frames.get(trajectory)
            if count is None and trajectory.is_file():
                with trajectory.open("rb") as stream:
                    header = stream.read(64)
                if header.startswith(b"fake frames "):
                    count = int(header.split()[2])
            return f"Frames: {count or 1}\n"
        script = cwd / argv[argv.index("-i") + 1]
        lines = [
            line.strip()
            for line in script.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

        # `parmwrite` is a topology manipulation, not an analysis: no trajin,
        # no .dat. Handled first so the rms parsing below never sees it.
        parmwrite = [line for line in lines if line.startswith("parmwrite ")]
        if parmwrite and any(line.startswith("parmstrip ") for line in lines):
            source = cwd / shlex.split(lines[0])[1]
            mask = next(
                line.split()[1] for line in lines if line.startswith("parmstrip ")
            )
            removed = self._mask_selection(["-p", str(source), "-ms", mask], cwd)
            self._strip_topology(
                source,
                cwd / shlex.split(parmwrite[0])[-1],
                set(map(int, removed.split("=")[1].split())),
            )
            return ""
        if parmwrite:
            self._parmwrite(lines, parmwrite[0], cwd)
            return ""

        trajins = [
            (cwd / shlex.split(line)[1]).resolve()
            for line in lines
            if line.startswith("trajin ")
        ]
        for line in lines:
            if line.startswith("trajout "):
                total = 0
                for entry in lines:
                    if entry.startswith("trajin "):
                        parts = shlex.split(entry)
                        total += (
                            int(parts[3]) - int(parts[2]) + 1
                            if len(parts) == 4
                            else int(
                                self._cpptraj(
                                    ["cpptraj", "-tl", "-y", parts[1]], cwd
                                ).split()[1]
                            )
                        )
                output = cwd / shlex.split(line)[1]
                output.write_text(f"fake frames {total}")
                self._frames[output.resolve()] = total
                return ""
        out = None
        dihedral_command = None
        distance_command = None
        for line in lines:
            if line.startswith("rms ") and " out " in line:
                out = cwd / shlex.split(line.split(" out ", 1)[1])[0]
            if line.startswith("dihedral ") and " out " in line:
                out = cwd / shlex.split(line.split(" out ", 1)[1])[0]
                dihedral_command = line
            if line.startswith("distance ") and " out " in line:
                out = cwd / shlex.split(line.split(" out ", 1)[1])[0]
                distance_command = line
        if out is None or not trajins:
            raise AssertionError(
                f"FakeExecutor could not parse cpptraj script {script}"
            )

        for t in trajins:
            if t not in self._frames and t.is_file():
                with t.open("rb") as stream:
                    header = stream.read(64)
                if header.startswith(b"fake frames "):
                    self._frames[t] = int(header.split()[2])
        total = sum(self._frames.get(t.resolve(), 0) for t in trajins)
        if total == 0:
            raise AssertionError(f"no frames registered for {trajins}")

        # Dihedrals are deterministic angular data rather than RMSD-like
        # convergence traces.  The range keyword only changes representation.
        if dihedral_command is not None:
            frames = np.arange(1, total + 1)
            values = (frames * 37.0 + 11.0) % 360.0
            if "range360" not in dihedral_command:
                values = np.where(values > 180.0, values - 360.0, values)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w") as f:
                f.write("#Frame      dihedral_calc\n")
                for fr, val in zip(frames, values):
                    f.write(f"{fr:8d} {val:14.4f}\n")
            return ""

        if distance_command is not None:
            frames = np.arange(1, total + 1)
            # Ordinary distances stay positive and are deliberately varied so
            # strict lower/upper occupancy tests have both matches and misses.
            values = 6.0 + (frames % 11) * 0.17
            if " point " in distance_command:
                values += 40.0
            if "refindex 1" in distance_command:
                values += 2.0
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w") as f:
                f.write("#Frame      distance_calc\n")
                for fr, val in zip(frames, values):
                    f.write(f"{fr:8d} {val:14.4f}\n")
            return ""

        # Which replicate is this? Trajectories live in the sim directory,
        # which lives in the system directory. Replicate names repeat across
        # systems, so accept either the composite key or the bare name.
        sim_name = trajins[0].parent.name
        key = f"{trajins[0].parent.parent.name}/{sim_name}"
        tau = self.tau_by_sim.get(key, self.tau_by_sim.get(sim_name, self.default_tau))

        # crc32, not hash(): str hashing is salted per process, so hash() here
        # made the synthetic trace -- and therefore how many extensions the
        # Experiment needed to converge -- differ from run to run.
        rng = np.random.default_rng(zlib.crc32(key.encode()) + self.seed)
        frames = np.arange(1, total + 1)
        t = frames * self.ns_per_frame
        y = self.plateau * (1.0 - np.exp(-t / tau)) + rng.normal(0, self.noise, total)

        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            f.write("#Frame      rmsd_calc\n")
            for fr, val in zip(frames, y):
                f.write(f"{fr:8d} {val:14.4f}\n")
        return ""

    @staticmethod
    def _mask_selection(argv: list[str], cwd: Path) -> str:
        """Emulate cpptraj's read-only ``-ms``/``-mr`` sele inspection."""
        from .MD.prmtop import read_prmtop_flag

        topology = cwd / argv[argv.index("-p") + 1]
        flag = "-mr" if "-mr" in argv else "-ms"
        sele = argv[argv.index(flag) + 1]
        labels = list(read_prmtop_flag(topology, "RESIDUE_LABEL"))
        pointers = [
            int(value) for value in read_prmtop_flag(topology, "RESIDUE_POINTER")
        ]
        atom_names = [
            str(value).upper() for value in read_prmtop_flag(topology, "ATOM_NAME")
        ]
        try:
            chains = [
                str(value)
                for value in read_prmtop_flag(
                    topology,
                    "RESIDUE_CHAINID",
                    preserve_empty=True,
                )
            ][: len(labels)]
        except KeyError:
            chains = [""] * len(labels)

        selected_residues = set(range(1, len(labels) + 1))
        numeric = re.search(r"(?<!:):(-?\d+(?:-\d+)?(?:,-?\d+(?:-\d+)?)*)", sele)
        if numeric:
            selected_residues = set()
            for part in numeric.group(1).split(","):
                if "-" in part[1:]:
                    first, last = map(
                        int, re.fullmatch(r"(-?\d+)-(-?\d+)", part).groups()
                    )
                    selected_residues.update(
                        range(min(first, last), max(first, last) + 1)
                    )
                else:
                    selected_residues.add(int(part))
        else:
            chain_only = re.search(r"::([^&@,:]+)", sele)
            if chain_only:
                selected_residues = {
                    index
                    for index, chain in enumerate(chains, start=1)
                    if chain == chain_only.group(1)
                }

        named = re.fullmatch(r":([A-Za-z][A-Za-z0-9+,-]*)", sele)
        if named:
            names = named[1].split(",")
            selected_residues = {
                i for i, label in enumerate(labels, 1) if label in names
            }
        atom_selector = sele.rsplit("@", 1)[1] if "@" in sele else None
        requested_atoms = None
        requested_indices = None
        if atom_selector is not None:
            tokens = [
                value.strip() for value in atom_selector.split(",") if value.strip()
            ]
            if tokens and all(value.isdigit() for value in tokens):
                requested_indices = {int(value) for value in tokens}
            else:
                requested_atoms = {value.upper() for value in tokens}

        selected_atoms: list[int] = []
        residue_hits: set[int] = set()
        for residue_index in sorted(selected_residues):
            start = pointers[residue_index - 1] - 1
            stop = (
                pointers[residue_index] - 1
                if residue_index < len(pointers)
                else len(atom_names)
            )
            for atom_index, atom_name in enumerate(
                atom_names[start:stop], start=start + 1
            ):
                if (
                    (requested_atoms is None and requested_indices is None)
                    or atom_name in (requested_atoms or set())
                    or atom_index in (requested_indices or set())
                ):
                    selected_atoms.append(atom_index)
                    residue_hits.add(residue_index)
        selected = sorted(residue_hits) if flag == "-mr" else selected_atoms
        return "Selected=" + "".join(f" {value}" for value in selected) + "\n"

    @staticmethod
    def _strip_topology(source, out, removed):
        """Produce just the indexing sections consumed by simulated cpptraj calls."""
        from .MD.prmtop import read_prmtop_flag

        atoms = read_prmtop_flag(source, "ATOM_NAME")
        pointers = read_prmtop_flag(source, "RESIDUE_POINTER") + [len(atoms) + 1]
        kept = []
        starts = []
        names = []
        for i, (lo, hi) in enumerate(zip(pointers, pointers[1:])):
            entries = [atoms[n - 1] for n in range(lo, hi) if n not in removed]
            if entries:
                kept.append(i)
                starts.append(len(names) + 1)
                names.extend(entries)
        with out.open("w") as f:

            def write(key, items, ints=False):
                fmt = "10I8" if ints else "20a4"
                f.write(f"%FLAG {key}\n%FORMAT({fmt})\n")
                data = "".join(f"{v:8d}" if ints else f"{v:<4}" for v in items)
                for start in range(0, len(data), 80):
                    f.write(data[start : start + 80] + "\n")

            write("ATOM_NAME", names)
            write("RESIDUE_POINTER", starts, True)
            for key in ("RESIDUE_LABEL", "RESIDUE_NUMBER", "RESIDUE_CHAINID"):
                values = read_prmtop_flag(source, key, preserve_empty=True)
                write(key, [values[i] for i in kept], key == "RESIDUE_NUMBER")

    def _parmwrite(self, lines: list[str], command: str, cwd: Path) -> None:
        """Copy the loaded topology to the destination, recording what changed.

        The fake does not implement cpptraj's numbering semantics -- those are
        verified against the real binary (see ``MD/_numbering.py``). What
        it guarantees is the part Experiments depend on: ``parmwrite`` produces
        a topology at the named path, and the ``change`` commands that were
        asked for are readable back off it.
        """
        source = next(
            (cwd / shlex.split(line)[1] for line in lines if line.startswith("parm ")),
            None,
        )
        out = cwd / shlex.split(command.split(" out ", 1)[1])[0]
        if source is None or not source.exists():
            raise AssertionError(
                f"FakeExecutor: parmwrite with no readable parm ({source})"
            )
        changes = [line for line in lines if line.startswith("change ")]
        from .MD.prmtop import residue_labels

        count = len(residue_labels(source))
        numbers = list(range(1, count + 1))
        chains = [""] * count
        for change in changes:
            match = re.match(
                r"change oresnums of :(\d+)-(\d+) min (-?\d+) max (-?\d+)",
                change,
            )
            if match:
                first, last, minimum, maximum = map(int, match.groups())
                values = list(range(minimum, maximum + 1))
                numbers[first - 1 : last] = values
                continue
            match = re.match(r"change chainid of :(\d+)-(\d+) to (\S+)", change)
            if match:
                first, last = int(match.group(1)), int(match.group(2))
                chains[first - 1 : last] = [match.group(3)] * (last - first + 1)

        def integer_fields(values: list[int]) -> str:
            packed = "".join(f"{value:8d}" for value in values)
            return "\n".join(packed[index : index + 80] for index in range(0, len(packed), 80))

        def text_fields(values: list[str]) -> str:
            packed = "".join(f"{value:<4}" for value in values)
            return "\n".join(packed[index : index + 80] for index in range(0, len(packed), 80))

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            source.read_text()
            + "%FLAG RESIDUE_NUMBER\n%FORMAT(10I8)\n"
            + integer_fields(numbers)
            + "\n%FLAG RESIDUE_CHAINID\n%FORMAT(20a4)\n"
            + text_fields(chains)
            + "\n%COMMENT applied by FakeExecutor\n"
            + "".join(f"%COMMENT {c}\n" for c in changes)
        )
