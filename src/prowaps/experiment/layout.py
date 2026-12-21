"""Names and validates the version-5 Experiment layout."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..core import LayoutError, PathLike, ensure_dir
from ..pdbtools import TRDY_SUFFIX

_EXT_RE = re.compile(r"^ext(\d+)$")
_SIM_RE = re.compile(r"^sim(?P<replicate>\d+)$")
SIM_INDEX_WIDTH = 2
RESERVED_DIR_NAMES = frozenset({"plots", "build", "analysis", "concatenations", "bools", "graphs"})
ANALYSIS_DIR_NAMES = frozenset(
    {
        "rmsd",
        "distance",
        "dihedral",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "nucleic_chi",
        "c2p",
        "h1p",
        "phi",
        "psi",
        "omega",
        "chi",
        "pchi",
    }
)


def system_name_for_pdb(pdb: PathLike) -> str:
    """Return the System name for a prepared or original PDB."""
    name = Path(pdb).stem
    if name.endswith(TRDY_SUFFIX) and len(name) > len(TRDY_SUFFIX):
        name = name[: -len(TRDY_SUFFIX)]
    if not name:
        raise LayoutError(f"cannot derive a system name from {pdb!r}")
    if name in RESERVED_DIR_NAMES:
        raise LayoutError(
            f"{Path(pdb).name!r} would create reserved System directory {name!r}"
        )
    return name


@dataclass(frozen=True)
class Sim:
    """One Simulation directory."""

    name: str
    system: str
    dir: Path
    topology: Path

    @property
    def key(self) -> str:
        return f"{self.system}/{self.name}"

    @property
    def index(self) -> int:
        match = _SIM_RE.fullmatch(self.name)
        if match is None:
            raise LayoutError(f"invalid Simulation name {self.name!r}")
        return int(match.group("replicate"))

    @property
    def prod_traj(self) -> Path:
        return self.dir / "prod.nc"

    @property
    def prod_restart(self) -> Path:
        return self.dir / "prod.rst7"

    @property
    def has_production(self) -> bool:
        return self.prod_traj.is_file() and self.prod_restart.is_file()

    @property
    def extension_indices(self) -> list[int]:
        indices: list[int] = []
        for trajectory in self.dir.glob("ext*.nc"):
            match = _EXT_RE.fullmatch(trajectory.stem)
            if match and (self.dir / f"{trajectory.stem}.rst7").is_file():
                indices.append(int(match.group(1)))
        return sorted(indices)

    @property
    def trajectories(self) -> list[Path]:
        if not self.has_production:
            raise LayoutError(f"{self.key}: no completed production trajectory")
        return [self.prod_traj, *(self.dir / f"ext{i}.nc" for i in self.extension_indices)]

    @property
    def analysis_trajectories(self) -> list[Path]:
        return self.trajectories

    @property
    def latest_restart(self) -> Path:
        if self.extension_indices:
            return self.dir / f"ext{self.extension_indices[-1]}.rst7"
        if self.prod_restart.is_file():
            return self.prod_restart
        raise LayoutError(f"{self.key}: nothing to extend; run production first")

    @property
    def next_extension_name(self) -> str:
        return f"ext{self.extension_indices[-1] + 1 if self.extension_indices else 1}"


class SystemLayout:
    """All version-5 paths for one System."""

    def __init__(self, directory: PathLike, name: str) -> None:
        self.dir = Path(directory).expanduser().resolve()
        self.name = name

    @property
    def build_dir(self) -> Path:
        return self.dir / "build"

    @property
    def analysis_dir(self) -> Path:
        return self.dir / "analysis"

    def analysis_subdir(self, name: str) -> Path:
        return ensure_dir(self.analysis_dir / name)

    @property
    def topology(self) -> Path:
        return self.build_dir / "system.prmtop"

    @property
    def coordinates(self) -> Path:
        return self.build_dir / "system.inpcrd"

    @property
    def solvated_pdb(self) -> Path:
        return self.build_dir / "system.pdb"

    @property
    def tleap_input(self) -> Path:
        return self.build_dir / "system.tleap.in"

    @property
    def tleap_log(self) -> Path:
        return self.build_dir / "system.leap.log"

    @property
    def prepared_sources(self) -> tuple[Path, ...]:
        if not self.build_dir.is_dir():
            return ()
        return tuple(
            path
            for path in sorted(self.build_dir.glob("*.pdb"))
            if path.name != self.solvated_pdb.name
        )

    @property
    def prepared_source(self) -> Path:
        sources = self.prepared_sources
        if len(sources) != 1:
            raise LayoutError(
                f"System {self.name!r} must contain exactly one prepared source PDB; "
                f"found {[path.name for path in sources]}"
            )
        return sources[0]

    @property
    def is_built(self) -> bool:
        required = (
            self.topology,
            self.coordinates,
            self.solvated_pdb,
            self.tleap_input,
            self.tleap_log,
        )
        return all(path.is_file() for path in required) and len(self.prepared_sources) == 1

    def require_built(self) -> None:
        if not self.is_built:
            raise LayoutError(f"System {self.name!r} has no validated version-5 Build")

    def sim_name(self, index: int) -> str:
        if isinstance(index, bool) or not isinstance(index, int) or index < 1:
            raise ValueError("Simulation indices must be positive integers")
        return f"sim{index:0{SIM_INDEX_WIDTH}d}"

    def sim(self, name: str) -> Sim:
        return Sim(name=name, system=self.name, dir=self.dir / name, topology=self.topology)

    def make_sim(self, index: int) -> Sim:
        name = self.sim_name(index)
        ensure_dir(self.dir / name)
        return self.sim(name)

    def sims(self) -> list[Sim]:
        found = [
            path
            for path in self.dir.glob("sim*")
            if path.is_dir() and _SIM_RE.fullmatch(path.name)
        ]
        return [self.sim(path.name) for path in sorted(found, key=lambda path: self.sim(path.name).index)]

    def __repr__(self) -> str:
        return f"SystemLayout({self.name!r}, {self.dir})"


class ExperimentLayout:
    """Experiment-scope paths and validated System discovery."""

    def __init__(self, root: PathLike) -> None:
        self.root = Path(root).expanduser().resolve()

    @property
    def log_path(self) -> Path:
        return self.root / "experiment.log"

    @property
    def settings_path(self) -> Path:
        return self.root / "experiment.json"

    @property
    def plots_dir(self) -> Path:
        return self.root / "plots"

    def system(self, name: str) -> SystemLayout:
        return SystemLayout(self.root / name, name)

    def systems(self) -> list[SystemLayout]:
        if not self.root.is_dir():
            return []
        candidates = (
            self.system(path.name)
            for path in sorted(self.root.iterdir(), key=lambda item: item.name)
            if path.is_dir() and path.name not in RESERVED_DIR_NAMES and not path.name.startswith(".")
        )
        return [system for system in candidates if system.is_built]

    def require_systems(self) -> list[SystemLayout]:
        systems = self.systems()
        if not systems:
            raise LayoutError(f"no validated Systems under {self.root}; run tleap first")
        return systems

    def sims(self) -> list[Sim]:
        return [sim for system in self.require_systems() for sim in system.sims()]

    def __repr__(self) -> str:
        return f"ExperimentLayout({self.root})"
