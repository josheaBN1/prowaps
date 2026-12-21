"""Editable AMBER 26 fields and their dependencies.

Page numbers refer to the printed pages of the local Amber26.pdf manual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .namelist import parse_amber_value


@dataclass(frozen=True)
class Field:
    label: str
    unit: str
    page: int
    kind: str = "real"
    default: Any = None
    options: tuple[tuple[int, str], ...] = ()
    minimum: float | None = None
    positive: bool = False
    maximum: float | None = None
    unavailable: str = ""

    def parse(self, text: str) -> Any:
        if self.kind == "text":
            value = text.strip()
            if not value:
                raise ValueError("Enter a value")
            return value
        value = parse_amber_value(text, allow_placeholder=False)
        if self.kind == "integer" and type(value) is not int:
            raise ValueError("Enter a whole number")
        if self.kind == "real" and type(value) not in (int, float):
            raise ValueError("Enter a number")
        if self.options and value not in {option for option, _ in self.options}:
            raise ValueError("Choose one of the listed values")
        if self.positive and value <= 0:
            raise ValueError(f"Enter a positive value in {self.unit}")
        if self.minimum is not None and value < self.minimum:
            raise ValueError(f"Minimum is {self.minimum:g} {self.unit}")
        if self.maximum is not None and value > self.maximum:
            raise ValueError(f"Maximum is {self.maximum:g} {self.unit}")
        return value


def choices(label: str, page: int, default: int | None, *options: tuple[int, str]) -> Field:
    return Field(label, "dimensionless", page, "integer", default, options)


FIELDS = {
    "imin": choices("Calculation type", 433, 0, (0, "Molecular dynamics"), (1, "Minimization")),
    "ntmin": choices("Minimization method", 437, 1, (0, "Conjugate gradient"),
                     (1, "Steepest descent, then conjugate gradient"), (2, "Steepest descent"),
                     (3, "XMIN"), (4, "LMOD"), (5, "DL-Find")),
    "maxcyc": Field("Maximum minimization cycles", "cycles", 437, "integer", 1000, minimum=1),
    "ncyc": Field("Steepest descent cycles before switching", "cycles", 437, "integer", 500, minimum=0),
    "drms": Field("Minimization convergence threshold", "kcal/(mol Å)", 437, default=0.0001, minimum=0),
    "dt": Field("Integration timestep", "ps", 437, default=0.002, positive=True),
    "nstlim": Field("Integration steps", "steps", 437, "integer", minimum=1),
    "ntc": choices("Bond constraints", 442, 2, (1, "None"), (2, "Bonds involving hydrogen"), (3, "All bonds")),
    "ntf": choices("Force evaluation", 458, 2,
                   (1, "Complete interaction is calculated (default)"),
                   (2, "Bond interactions involving H-atoms omitted"),
                   (3, "All the bond interactions are omitted"),
                   (4, "Angle involving H-atoms and all bonds are omitted"),
                   (5, "All bond and angle interactions are omitted"),
                   (6, "Dihedrals involving H-atoms and all bonds and all angle interactions are omitted"),
                   (7, "All bond, angle and dihedral interactions are omitted"),
                   (8, "All bond, angle, dihedral and non-bonded interactions are omitted")),
    "tol": Field("SHAKE geometry tolerance", "dimensionless", 442, default=0.00001, minimum=0),
    "ntb": choices("Periodic boundaries", 458, 1, (0, "Nonperiodic"), (1, "Periodic, constant volume"),
                   (2, "Periodic, constant pressure")),
    "igb": choices("Implicit solvent model", 459, 0, (0, "Off"), (1, "GB HCT"), (2, "GB OBC I"),
                   (5, "GB OBC II"), (6, "Vacuum"), (7, "GBn"), (8, "GBn2"), (10, "Poisson–Boltzmann")),
    "saltcon": Field("Salt concentration", "mol/L", 73, default=0.0, minimum=0),
    "cut": Field("Nonbonded cutoff", "Å", 459, default=8.0, minimum=0),
    "ntp": choices("Pressure scaling", 441, 1, (0, "Off"), (1, "Isotropic"), (2, "Anisotropic"),
                   (3, "Semi-isotropic"), (4, "Target volume")),
    "baro_stochastic": choices("Stochastic cell rescaling", 448, 0,
                               (0, "Standard Berendsen pressure scaling"), (1, "Stochastic cell rescaling")),
    "barostat": choices("Barostat", 441, 2, (1, "Berendsen"), (2, "Monte Carlo")),
    "pres0": Field("Reference pressure", "bar", 441, default=1.0),
    "taup": Field("Pressure relaxation time", "ps", 441, default=2.0, minimum=0),
    "mcbarint": Field("Volume move interval", "steps", 441, "integer", 100, minimum=1),
    "irest": choices("Starting velocities", 434, 0, (0, "Initialize velocities"), (1, "Continue from restart")),
    "ntx": choices("Input restart contents", 434, 1, (1, "Coordinates"), (5, "Coordinates and velocities")),
    "ntt": choices("Thermostat", 438, 3, (0, "Off"), (1, "Weak coupling"), (2, "Andersen-like"),
                   (3, "Langevin"), (9, "Optimized isokinetic Nosé–Hoover"), (10, "SINR"), (11, "Bussi")),
    "temp0": Field("Target temperature", "K", 439, default=300.0, minimum=0),
    "temp0les": Field("Temperature target for LES particles", "K", 439),
    "tempi": Field("Initial temperature", "K", 439, default=300.0, minimum=0),
    "gamma_ln": Field("Collision frequency", "ps⁻¹", 440, default=5.0, minimum=0),
    "tautp": Field("Thermostat coupling time", "ps", 439, default=1.0, minimum=0),
    "vrand": Field("Velocity randomization interval", "steps", 440, "integer", 1000, minimum=0),
    "ig": Field("Random seed", "dimensionless", 439, "integer", -1),
    "ntr": choices("Positional restraints", 436, 0, (0, "Off"), (1, "On")),
    "restraint_wt": Field("Positional restraint weight", "kcal/(mol Å²)", 436, default=1.0, minimum=0),
    "restraintmask": Field("Restrained atoms", "AMBER mask", 436, "text"),
    "ntpr": Field("Report interval", "steps", 434, "integer", 1000, minimum=1),
    "ntwr": Field("Restart write interval", "steps", 435, "integer", 10000),
    "ntwx": Field("Coordinate trajectory write interval", "steps", 435, "integer", 10000, minimum=0),
    "ioutfm": choices("Coordinate trajectory format", 435, 1, (0, "ASCII"), (1, "NetCDF")),
    "iwrap": choices("Coordinate wrapping", 435, 0, (0, "Off"), (1, "Primary box")),
    "ntxo": choices("Restart format", 434, 2, (1, "ASCII"), (2, "NetCDF")),
    "ibelly": choices("Belly dynamics", 436, 0, (0, "Off"), (1, "On")),
    "bellymask": Field("Movable atoms", "AMBER mask", 436, "text"),
    "noshakemask": Field("Exclude atoms from SHAKE", "AMBER mask", 444, "text"),
    "intdiel": Field("Solute dielectric constant", "dimensionless", 73, positive=True),
    "extdiel": Field("Solvent dielectric constant", "dimensionless", 73, positive=True),
    "rgbmax": Field("GB interaction cutoff", "Å", 73, positive=True),
    "rbornstat": choices("Born radii statistics", 74, 0, (0, "Off"), (1, "On")),
    "offset": Field("GB radius offset", "Å", 74),
    "gbsa": Field("GB nonpolar solvation model", "dimensionless", 74, "integer"),
    "surften": Field("GB surface tension", "kcal/(mol Å²)", 74),
    "arad": Field("ALPB effective electrostatic radius", "Å", 80, positive=True),
    "alpb": choices("ALPB electrostatics", 79, 0, (0, "Off"), (1, "On")),
    "ninterface": Field("Number of interfaces", "interfaces", 442, "integer", minimum=2),
    "nkija": Field("Thermostat substeps", "substeps", 440, "integer", minimum=1),
    "idistr": Field("Thermostat velocity distribution interval", "steps", 440, "integer", minimum=0),
    "sinrtau": Field("SINR thermostat time scale", "ps", 440, positive=True),
    "gamma_ten": Field("Surface tension", "dyne/cm", 442),
    "jfastw": choices("Fast water settings", 443, 0, (0, "Use fast water SHAKE"), (4, "Disable fast water SHAKE")),
    "watnam": Field("Water residue name", "residue name", 443, "text"),
    "owtnm": Field("Water oxygen name", "atom name", 443, "text"),
    "hwtnm1": Field("First water hydrogen name", "atom name", 443, "text"),
    "hwtnm2": Field("Second water hydrogen name", "atom name", 443, "text"),
    "baroscalingdir": choices("Directional Monte Carlo pressure scaling", 442, 0,
                             (0, "Random axis"), (1, "x axis"), (2, "y axis"), (3, "z axis")),
    "comp": Field("Compressibility", "10⁻⁶ bar⁻¹", 441),
    "dx0": Field("Initial minimization step length", "Å", 437),
    "ntave": Field("Running average interval", "steps", 434, "integer"),
    "ntwprt": Field("Atoms written to trajectory", "atoms", 436, "integer"),
    "nscm": Field("Center of mass removal interval", "steps", 437, "integer"),
    "nrespa": Field("Slow force evaluation interval", "steps", 438, "integer"),
    "t": Field("Initial simulation time", "ps", 437),
    "vlimit": Field("Velocity component limit", "Å/ps", 440),
    "dielc": Field("Electrostatic dielectric multiplier", "dimensionless", 459),
    "fswitch": Field("Force switching distance", "Å", 459),
    "nsnb": Field("Nonbonded neighbor list update interval", "steps", 459, "integer"),
    "ntwe": Field("Energy file write interval", "steps", 435, "integer"),
    "ntwf": Field("Force file write interval", "steps", 435, "integer"),
    "ionstepvelocities": choices("Velocity output convention", 435, 0,
                                (0, "Half-step-ahead velocities"), (1, "On-step velocities")),
    "ntwv": Field("Velocity file write interval", "steps", 435, "integer"),
    "ischeme": choices("Integrator", 448, 0, (0, "Conventional"), (1, "Leapfrog middle scheme")),
    "ithermostat": choices("Middle-scheme thermostat", 448, 1, (1, "Langevin"), (2, "Andersen")),
    "therm_par": Field("Middle-scheme thermostat frequency", "ps⁻¹", 449, positive=True),
    "efn": choices("Scale electric field to box size", 460, 0, (0, "Off"), (1, "On")),
    "efphase": Field("Electric field phase", "degrees", 460),
    "effreq": Field("Electric field frequency", "GHz", 460),
    "nmd": Field("MD steps per water-equilibration cycle", "steps", 460, "integer", minimum=1),
    "nmc": Field("Monte Carlo steps per water-equilibration cycle", "steps", 460, "integer", minimum=1),
    "mcwatmask": Field("Water-equilibration center of mass atoms", "AMBER mask", 461, "text"),
    "icfe": choices("Alchemical free energy calculation", 555, 0, (0, "Off"), (1, "On")),
    "clambda": Field("Alchemical coupling parameter", "dimensionless", 555, minimum=0, maximum=1),
    "klambda": Field("Alchemical mixing exponent", "dimensionless", 555, "integer", minimum=1, maximum=6),
    "timask1": Field("First thermodynamic-integration region", "AMBER mask", 556, "text"),
    "timask2": Field("Second thermodynamic-integration region", "AMBER mask", 556, "text"),
    "crgmask": Field("Atoms with charges set to zero", "AMBER mask", 560, "text"),
    "scmask": Field("Soft-core atoms", "AMBER mask", 560, "text"),
    "scmask1": Field("Soft-core atoms in the first region", "AMBER mask", 560, "text"),
    "scmask2": Field("Soft-core atoms in the second region", "AMBER mask", 560, "text"),
    "efx": Field("Electric field x component", "kcal/(mol Å e)", 460),
    "efy": Field("Electric field y component", "kcal/(mol Å e)", 460),
    "efz": Field("Electric field z component", "kcal/(mol Å e)", 460),
    "mdout_flush_interval": Field("MD output flush interval", "seconds", 502, "integer", minimum=0, maximum=3600),
    "mdinfo_flush_interval": Field("MD info flush interval", "seconds", 502, "integer", minimum=0, maximum=3600),
    "ene_avg_sampling": Field("Energy average sampling interval", "steps", 503, "integer"),
    "es_cutoff": Field("Electrostatics cutoff", "Å", 502),
    "vdw_cutoff": Field("Van der Waals cutoff", "Å", 502),
    "rdt": Field("Tolerance for merging Born radii", "Å", 74, default=0.0, minimum=0),
    "gbion": choices("Implicit solvent with explicit ions", 77, 0, (0, "Off"),
                     (1, "Ion-independent Born radius coefficient"),
                     (2, "Ion-independent screening coefficient"), (3, "Atom-type-dependent coefficients")),
    "inp": choices("Nonpolar solvation model", 82, 0, (0, "Off"), (1, "Surface-area term")),
    "nmropt": choices("NMR restraints and weight changes", 434, 0, (0, "Off"),
                      (1, "Restraints and weight changes"), (2, "Include additional NMR observables")),
    "idecomp": choices("Energy decomposition", 436, 0, (0, "Off"),
                      (1, "Per residue, include 1–4 terms in internal energy"),
                      (2, "Per residue, separate electrostatic and van der Waals terms"),
                      (3, "Pairwise, include 1–4 terms in internal energy"),
                      (4, "Pairwise, separate electrostatic and van der Waals terms")),
    "csurften": choices("Constant surface tension", 442, 0, (0, "Off"),
                        (1, "Interface in the yz plane"), (2, "Interface in the xz plane"),
                        (3, "Interface in the xy plane")),
    "ivcap": choices("Solvent cap", 456, 0, (0, "Use cap defined in the topology"),
                     (1, "Cut a spherical cap"), (2, "Disable the cap"),
                     (5, "Cut a water shell for single-step minimization")),
    "fcap": Field("Solvent cap force constant", "AMBER force constant", 457),
    "cutcap": Field("Solvent cap radius or shell thickness", "Å", 457, positive=True),
    "xcap": Field("Solvent cap center x", "Å", 457),
    "ycap": Field("Solvent cap center y", "Å", 457),
    "zcap": Field("Solvent cap center z", "Å", 457),
    "iscale": Field("Additional NMR scaling variables", "count", 457, "integer", 0, minimum=0),
    "noeskp": Field("NOESY recalculation interval", "steps", 457, "integer", 1, minimum=1),
    "ipnlty": choices("NOESY and chemical shift penalty", 457, 1, (1, "Absolute error"),
                      (2, "Squared error"), (3, "Squared transformed NOESY intensity error")),
    "mxsub": Field("Maximum NOESY submolecules", "count", 457, "integer", 1, minimum=1),
    "scalm": Field("NMR scaling variable mass", "amu", 457, default=100.0, positive=True),
    "pencut": Field("Constraint deviation reporting threshold", "penalty value", 457, default=0.1),
    "tausw": Field("NOESY perturbation theory crossover time", "seconds", 458, default=0.1, minimum=0),
    "iemap": Field("Electron-density map restraint switch", "dimensionless", 458, "integer", 0, minimum=0),
    "gammamap": Field("Electron-density map friction", "ps⁻¹", 458, default=1.0, minimum=0),
    "ipol": choices("Polarizable force field", 459, 0, (0, "Off"), (1, "On")),
    "ipgm": choices("Polarizable Gaussian multipoles", 459, 0, (0, "Off"), (1, "On")),
    "ifqnt": choices("Quantum mechanics / molecular mechanics", 459, 0, (0, "Off"), (1, "On")),
    "ipb": Field("Poisson–Boltzmann solvent selection", "dimensionless", 459, "integer"),
    "irism": choices("3D-RISM solvation", 459, 0, (0, "Off"), (1, "On")),
    "ievb": choices("Empirical valence bond potential", 459, 0, (0, "Off"), (1, "On")),
    "iamoeba": choices("AMOEBA force field", 460, 0, (0, "Off"), (1, "On")),
    "lj1264": choices("Lennard–Jones 12–6–4 potential", 460, None, (0, "Off"), (1, "On")),
    "plj1264": choices("Polarized Lennard–Jones 12–6–4 potential", 460, None, (0, "Off"), (1, "On")),
    "mcwat": choices("Monte Carlo water equilibration", 460, 0, (0, "Off"), (1, "On")),
    "mcligshift": Field("Monte Carlo region half-width", "Å", 461, positive=True),
    "ntwd": choices("Thermodynamic integration decomposition", 461, 0, (0, "Off"), (1, "On")),
    "ligmask": Field("Decomposition ligand atoms", "AMBER mask", 461, "text"),
    "ramdboost": Field("RAMD boost acceleration", "AMBER acceleration units", 461, default=1.0),
    "ramdint": Field("RAMD boost interval", "steps", 462, "integer", 0, minimum=0),
    "ramdboostfreq": Field("RAMD boost increase interval", "steps", 462, "integer", 0, minimum=0),
    "ramdboostrate": Field("RAMD acceleration increment", "AMBER acceleration units", 462, default=0.0),
    "ramdmaxdist": Field("RAMD termination displacement", "Å", 462, positive=True),
    "ramdligmask": Field("RAMD accelerated atoms", "AMBER mask", 462, "text"),
    "ramdprotmask": Field("RAMD protein reference atoms", "AMBER mask", 462, "text"),
    "reweight": choices("Re-evaluate a saved trajectory", 462, 0, (0, "Off"), (1, "On")),
    "midpoint": choices("Midpoint domain decomposition", 462, 0, (0, "Off"), (1, "On")),
    "no_intermolecular_bonds": choices("Molecule definition for pressure scaling", 503, 1,
                                        (0, "Keep topology molecule definitions"),
                                        (1, "Merge covalently connected molecules")),
    "itgtmd": choices("Targeted molecular dynamics", 534, 0, (0, "Off"), (1, "Single target"), (2, "Multiple targets")),
    "tgtrmsd": Field("Target RMSD", "Å", 535, default=0.0, minimum=0),
    "tgtmdfrc": Field("Targeted MD force constant", "AMBER force constant", 535, default=0.0),
    "tgtfitmask": Field("Targeted MD fitting atoms", "AMBER mask", 535, "text"),
    "tgtrmsmask": Field("Targeted MD RMSD atoms", "AMBER mask", 535, "text"),
    "ilrt": choices("Linear interaction energy", 576, 0, (0, "Off"), (1, "On")),
    "lrt_interval": Field("Linear interaction energy sampling interval", "steps", 576, "integer", 50, minimum=1),
    "lrtmask": Field("Linear interaction energy solute atoms", "AMBER mask", 576, "text"),
    "numexchg": Field("Replica exchange attempts", "count", 578, "integer", minimum=1),
    "gremd_acyc": choices("Hamiltonian replica exchange pairing", 578, 0,
                         (0, "Allow end-to-end exchange"), (1, "Disable exchange between the first and last replicas")),
    "infe": choices("Nonequilibrium free-energy blocks", 607, 0, (0, "Off"), (1, "On")),
    "jar": choices("Jarzynski steered MD", 620, 0, (0, "Off"), (1, "On")),
    "ifsc": choices("Soft-core potentials", 559, 0, (0, "Off"), (1, "On")),
    "logdvdl": Field("Stepwise alchemical derivative output", "dimensionless", 559, "integer"),
    "dvdl_norest": Field("Deprecated restraint derivative switch", "dimensionless", 559, "integer"),
    "gti_lam_sch": choices("Alchemical lambda schedule", 562, 0, (0, "Off"), (1, "Read external schedule")),
    "gti_ele_sc": choices("Electrostatic soft-core smoothing", 563, None, (0, "Off"), (1, "Use schedule")),
    "gti_vdw_sc": choices("Van der Waals soft-core smoothing", 563, None, (0, "Off"), (1, "Use schedule")),
    "gti_scale_beta": choices("Alternate soft-core form", 563, 0, (0, "Off"), (1, "On")),
    "gti_vdw_exp": choices("Van der Waals soft-core exponent", 563, 6, (2, "2"), (4, "4"), (6, "6")),
    "gti_ele_exp": choices("Electrostatic soft-core exponent", 563, 2, (2, "2"), (4, "4"), (6, "6")),
    "gti_cut_sc": choices("Soft-core tail smoothing", 563, None, (0, "Off"),
                          (1, "Van der Waals"), (2, "Van der Waals and electrostatics")),
    "gti_cut_sc_on": Field("Soft-core smoothing start distance", "Å", 563),
    "gti_cut_sc_off": Field("Soft-core smoothing end distance", "Å", 563),
    "gti_add_sc": Field("Soft-core nonbonded scaling scheme", "dimensionless", 564, "integer", 1,
                        minimum=0, maximum=6),
    "gti_bat_sc": choices("Soft-core bonded term scaling", 565, 0, (0, "Legacy behavior"),
                          (1, "Automatic scaling"), (2, "Explicit exclusion masks")),
    "sc_bond_mask1": Field("Region 1 bond scaling exclusions", "AMBER mask", 565, "text"),
    "sc_bond_mask2": Field("Region 2 bond scaling exclusions", "AMBER mask", 565, "text"),
    "sc_angle_mask1": Field("Region 1 angle scaling exclusions", "AMBER mask", 565, "text"),
    "sc_angle_mask2": Field("Region 2 angle scaling exclusions", "AMBER mask", 565, "text"),
    "sc_torsion_mask1": Field("Region 1 torsion scaling exclusions", "AMBER mask", 565, "text"),
    "sc_torsion_mask2": Field("Region 2 torsion scaling exclusions", "AMBER mask", 565, "text"),
    "gti_nmropt": choices("Scale NMR restraints with lambda", 566, None, (0, "Off"), (1, "On")),
    "gti_sc_sc_energy_terms": Field("Energy terms within the soft-core region", "AMBER term list", 566, "literal"),
    "gti_sc_cc_energy_terms": Field("Energy terms between soft-core and common regions", "AMBER term list", 566, "literal"),
    "gti_sc_scale_dihedral": Field("Additional scaled dihedrals", "AMBER mask pairs", 566, "literal"),
    "gti_sc_noscale_dihedral": Field("Dihedrals exempt from scaling", "AMBER mask pairs", 566, "literal"),
    "gti_syn_mass": choices("TI common-atom synchronization", 570, None, (0, "Interpolate"),
                            (1, "Copy from V0 to V1"), (2, "Copy from V1 to V0"),
                            (3, "Interpolate and synchronize qualifying SHAKE bonds")),
    "gti_output": choices("Detailed TI output", 571, 0, (0, "Standard output"), (1, "Term-by-term output")),
    "gti_cut": choices("Internal soft-core nonbonded cutoff", 571, 1,
                       (0, "Apply the nonbonded cutoff"), (1, "Evaluate without the cutoff")),
    "gti_cpu_output": choices("Alchemical output layout", 571, 1, (0, "Separate TI regions"), (1, "CPU-compatible layout")),
    "gti_chg_keep": choices("Keep soft-core partial charges", 571, 1,
                            (0, "Use legacy near-neutral charge adjustment"), (1, "Keep charges")),
    "ifmbar": choices("MBAR postprocessing output", 574, 0, (0, "Off"), (1, "On")),
    "mbar_states": Field("Number of MBAR lambda windows", "count", 574, "integer", minimum=1),
    "mbar_lambda": Field("MBAR lambda windows", "dimensionless list", 574, "literal"),
    "rmsd_mask": Field("Floating RMSD restraint atom sets", "up to 4 AMBER masks", 575, "literal"),
    "rmsd_strength": Field("Floating RMSD restraint strengths", "up to 4 force constants", 575, "literal"),
    "rmsd_strength_factor": Field("Floating RMSD strength normalization", "atomcount or none", 575, "text", "atomcount"),
    "rmsd_ti": Field("Floating RMSD restraint lambda regions", "up to 4 integers from 1–3", 575, "literal"),
}

# This index records the fields identified in the core manual sections even
# when their advanced input requirements lie outside the protocol workflow.
_ADVANCED = {
    460: "mcwatmaxdif mcboxshift",
    571: "gti_ele_gauss gti_auto_alpha",
}
for page, names in _ADVANCED.items():
    for name in names.split():
        FIELDS.setdefault(name, Field(name, "AMBER input", page, "literal"))

_PREREQUISITES = {
    "rdt": "Requires generalized Born with locally enhanced sampling",
    "gbion": "Requires GBION coefficients for the explicit ions",
    "idecomp": "Requires a supported energy-decomposition workflow",
    "ivcap": "Requires an AMBER solvent-cap workflow",
    "fcap": "Requires an AMBER solvent-cap workflow",
    "cutcap": "Requires an AMBER solvent-cap workflow",
    "xcap": "Requires an AMBER solvent-cap workflow",
    "ycap": "Requires an AMBER solvent-cap workflow",
    "zcap": "Requires an AMBER solvent-cap workflow",
    "iscale": "Requires the relevant NMR restraints",
    "noeskp": "Requires NOESY restraints",
    "ipnlty": "Requires NOESY or chemical shift restraints",
    "mxsub": "Requires NOESY restraints",
    "scalm": "Requires the relevant NMR restraints",
    "pencut": "Requires NMR constraint penalties",
    "tausw": "Requires NOESY with nmropt=2",
    "gammamap": "Requires a mobile EMAP restraint map",
    "ipol": "Requires an appropriate polarizable force field and sander",
    "ligmask": "Requires the alchemical free-energy decomposition workflow",
    "reweight": "Requires trajectory input in place of starting coordinates",
    "tgtrmsd": "Requires a targeted MD reference",
    "tgtfitmask": "Requires a targeted MD reference",
    "tgtrmsmask": "Requires a targeted MD reference",
    "nmropt": "The heating ramp editor writes this flag and its &wt schedule",
    "inp": "Requires the applicable implicit-solvent namelist",
    "infe": "Requires a non-equilibrium free-energy namelist",
    "jar": "Requires a steered dynamics restraint schedule",
    "numexchg": "Requires a replica-exchange workflow",
    "gremd_acyc": "Requires a replica-exchange workflow",
    "mcwat": "Requires the Monte Carlo water workflow and topology",
    "nmd": "Requires the Monte Carlo water workflow",
    "nmc": "Requires the Monte Carlo water workflow",
    "mcwatmaxdif": "Requires the Monte Carlo water workflow",
    "mcwatmask": "Requires the Monte Carlo water workflow",
    "mcligshift": "Requires the Monte Carlo water workflow",
    "mcboxshift": "Requires the Monte Carlo water workflow",
    "ntwd": "Requires the alchemical free-energy decomposition workflow",
    "ramdboost": "Requires the RAMD workflow",
    "ramdint": "Requires the RAMD workflow",
    "ramdboostfreq": "Requires the RAMD workflow",
    "ramdboostrate": "Requires the RAMD workflow",
    "ramdmaxdist": "Requires the RAMD workflow",
    "ramdligmask": "Requires the RAMD workflow",
    "ramdprotmask": "Requires the RAMD workflow",
    "itgtmd": "Requires a targeted MD reference",
    "tgtmdfrc": "Requires a targeted MD reference",
    "rmsd_mask": "Requires the pmemd.cuda floating RMSD workflow",
    "rmsd_strength": "Requires the pmemd.cuda floating RMSD workflow",
    "rmsd_strength_factor": "Requires the pmemd.cuda floating RMSD workflow",
    "rmsd_ti": "Requires the pmemd.cuda floating RMSD workflow and alchemical setup",
    "dvdl_norest": "Deprecated in AMBER",
    "gti_ele_gauss": "Documented for internal testing only",
    "gti_auto_alpha": "Documented for internal testing only",
    "ifqnt": "Requires the &qmmm block",
    "ipgm": "Requires the &pol_gauss block",
    "iamoeba": "Requires an AMOEBA run and topology",
    "ipb": "Requires Poisson–Boltzmann setup",
    "irism": "Requires the RISM input block and solvent susceptibility data",
    "ievb": "Requires the EVB input block and potential data",
    "iemap": "Requires electron-density map inputs",
    "es_cutoff": "Requires CPU pmemd and replacing cut with the two separate cutoffs",
    "vdw_cutoff": "Requires CPU pmemd and replacing cut with the two separate cutoffs",
    "ntwe": "Requires a step-specific energy output",
    "ntwf": "Requires force-output handling",
    "ntwv": "Requires velocity-output handling",
    "ionstepvelocities": "Requires velocity-output handling",
    "temp0les": "Requires locally enhanced sampling",
}


def unavailable(name: str, kind: str) -> str:
    if kind == "production" and name in {"imin", "nstlim", "irest", "ntx"}:
        return "Set by runMD"
    if name in _PREREQUISITES:
        return _PREREQUISITES[name]
    field = FIELDS[name]
    if 555 <= field.page <= 574:
        return "Requires the AMBER alchemical free-energy workflow"
    return field.unavailable


GB_MODELS = frozenset({1, 2, 5, 7, 8})
GB_FIELDS = frozenset({
    "igb", "saltcon", "intdiel", "extdiel", "rgbmax", "rbornstat", "offset",
    "gbsa", "surften", "arad", "alpb", "rdt", "gbion",
})
PRESSURE_FIELDS = frozenset({
    "ntp", "barostat", "pres0", "taup", "mcbarint", "comp", "baroscalingdir", "baro_stochastic",
    "csurften", "gamma_ten", "ninterface",
})


def required_fields(
    kind: str, step_kind: str, values: dict[str, Any], ramp: bool | None,
    *, solvent_system: str | None = None,
) -> list[str]:
    """Return applicable prompts in start-to-finish order."""
    if step_kind == "min":
        ahead = ["ntmin", "maxcyc"]
        if values.get("ntmin", 1) == 1:
            ahead.append("ncyc")
        ahead.append("drms")
    else:
        ahead = ["dt"]
        if kind == "preproduction":
            ahead.append("nstlim")
        ahead.extend(("ntc", "ntf"))
    ahead.append("solvent_system")
    if solvent_system is None and ("ntb" in values or "igb" in values):
        solvent_system = "implicit" if values.get("igb") in GB_MODELS | {10} else "explicit"
    if solvent_system == "explicit":
        ahead.append("ntb")
    elif solvent_system == "implicit":
        ahead.append("igb")
        if values.get("igb") in GB_MODELS:
            ahead.append("saltcon")
        if values.get("alpb") == 1:
            ahead.append("arad")
    if step_kind == "md":
        if solvent_system == "explicit" and values.get("ntb") == 2:
            ahead.append("ntp")
        if solvent_system == "explicit" and values.get("ntp", 0) > 0:
            ahead.extend(("barostat", "pres0"))
            if values.get("barostat") in (1, 2):
                ahead.append("taup" if values["barostat"] == 1 else "mcbarint")
        if values.get("ntp") == 3:
            ahead.append("csurften")
        if values.get("csurften", 0) != 0:
            ahead.extend(("gamma_ten", "ninterface"))
        ahead.append("cut")
        if kind == "preproduction":
            ahead.append("irest")
        ahead.append("ntt")
        if values.get("ischeme") == 1:
            ahead.extend(("ithermostat", "therm_par"))
        thermostat = values.get("ntt")
        if thermostat not in (None, 0):
            if kind == "preproduction":
                ahead.append("ramp_mode")
            ahead.append("temp0")
            if ramp:
                ahead.append("ramp_start")
            linked = {1: "tautp", 2: "vrand", 3: "gamma_ln", 9: "gamma_ln", 10: "gamma_ln", 11: "tautp"}
            if thermostat in linked:
                ahead.append(linked[thermostat])
        if not ramp and values.get("irest", 0) == 0:
            ahead.append("tempi")
        if values.get("ilrt") == 1:
            ahead.append("lrtmask")
        if thermostat in (2, 3, 9, 10, 11) or values.get("tempi", 0) > 0:
            ahead.append("ig")
    if step_kind == "min":
        ahead.append("cut")
    ahead.append("ntr")
    if values.get("ntr") == 1:
        ahead.extend(("restraint_wt", "restraintmask"))
        if kind == "preproduction":
            ahead.append("reference")
    ahead.append("ntpr")
    if step_kind == "md":
        ahead.extend(("ntwr", "ntwx"))
        if values.get("ntwx", 0) > 0:
            ahead.append("ioutfm")
    if values.get("ibelly") == 1:
        ahead.insert(ahead.index("ntr"), "bellymask")
    return ahead


def numeric_limits(field: Field) -> tuple[str, ...]:
    unit = f" {field.unit}" if field.unit != "dimensionless" else ""
    limits = []
    if field.positive:
        limits.append(f"Value > 0{unit}")
    if field.minimum is not None:
        limits.append(f"Value ≥ {field.minimum:g}{unit}")
    if field.maximum is not None:
        limits.append(f"Value ≤ {field.maximum:g}{unit}")
    return tuple(limits)


def suggested_ntc(timestep_ps: float | None) -> int | None:
    """Match the timestep guidance in Amber26 section 23.6.6."""
    if timestep_ps is None:
        return None
    if 0 < timestep_ps <= 0.002:
        return 2
    return None


def option_requirement(name: str, value: int, step_kind: str) -> str:
    if name == "ioutfm" and value == 0:
        return "The workflow uses NetCDF coordinate trajectories"
    if name == "ntb" and value == 2 and step_kind == "min":
        return "Constant pressure requires an MD step"
    if name == "ntp" and value == 4:
        return "Requires the target-volume &ewald settings"
    if name == "ntmin" and value == 5:
        return "Requires DL-Find inputs"
    if name == "igb" and value == 10:
        return "Requires Poisson–Boltzmann setup"
    return ""
