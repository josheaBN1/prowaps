"""Prompt guidance grounded in the printed pages of Amber26.pdf."""

NTC_TIMESTEPS = {
    1: "dt ≤ 0.001 ps when the model permits no SHAKE",
    2: "dt ≤ 0.002 ps, up to 0.004 ps with a validated HMR topology",
    3: "Use the ordinary SHAKE guidance of dt ≤ 0.002 ps where supported",
}

FIELD_HELP = {
    "imin": (
        "Minimization reduces the potential energy of the starting structure. Molecular dynamics integrates "
        "the equations of motion from the input coordinates and, when requested, restart velocities."
    ),
    "ntmin": (
        "AMBER defaults to 1, which runs steepest descent before switching to conjugate gradient. "
        "Use ncyc to set the switch point. If the switch point equals the cycle limit, the step "
        "can finish without a conjugate-gradient cycle. See Amber26, p. 437."
    ),
    "maxcyc": (
        "This is the maximum number of minimization cycles. The step can finish earlier if the RMS "
        "gradient meets the drms threshold. With ntmin=1, ncyc controls when conjugate gradient begins."
    ),
    "ncyc": (
        "Switch from steepest descent to conjugate gradient after ncyc cycles. When ncyc equals maxcyc, "
        "the cycle limit leaves no conjugate-gradient cycles. AMBER uses 10 cycles if ncyc is omitted."
    ),
    "drms": (
        "Minimization stops when the root-mean-square of the Cartesian components of the energy gradient "
        "is below this threshold. A smaller value asks for tighter convergence and may require more cycles. "
        "AMBER's default is 0.0001 kcal/(mol Å)."
    ),
    "dt": (
        "This is the time advanced by one integration step. Amber26 recommends a maximum of 0.001 ps "
        "without SHAKE and 0.002 ps with ordinary SHAKE. SHAKE with hydrogen mass repartitioning can "
        "permit up to 0.004 ps when the topology has already been prepared for it. "
        "The manual also advises smaller steps above 300 K. See Amber26, p. 437."
    ),
    "nstlim": (
        "Enter the number of integration steps for this MD stage. The live equation multiplies the step "
        "count by dt and shows the physical duration. AMBER uses one step if nstlim is omitted."
    ),
    "ntc": (
        "AMBER defaults to ntc=1 with SHAKE off, while SHAKE removes fast bond stretching and can permit a longer timestep. "
        "For TIP3P the manual pairs ntc=2 with ntf=2. Its ordinary SHAKE timestep guidance applies to "
        "both SHAKE choices, with no separate higher limit for constraining all bonds. The all-bond choice "
        "is unavailable in parallel or QM/MM sander runs. See Amber26, pp. 437 and 442."
    ),
    "ntf": (
        "AMBER can skip the bond-stretching force for a bond whose length SHAKE constrains. "
        "With ntf=2, hydrogen atoms still participate in nonbonded and other retained force terms. "
        "AMBER defaults to 1 when omitted. The usual pairing is ntf=ntc for choices 1 through 3. "
        "See Amber26, pp. 442 and 458."
    ),
    "tol": (
        "This controls how closely SHAKE restores the constrained bond geometry. AMBER defaults to 0.00001. "
        "A smaller tolerance asks SHAKE to satisfy the constraints more tightly. Amber26 lists a "
        "recommended tolerance < 0.00005 Å on p. 442."
    ),
    "solvent_system": (
        "Explicit solvent uses individual solvent molecules from the topology. Implicit solvent uses a continuum "
        "model and opens the AMBER implicit-solvent choices. This selection controls the simulation input. "
        "Prepare a topology that matches the chosen solvent system."
    ),
    "ntb": (
        "This determines whether nonbonded interactions use periodic boundaries. A periodic choice requires "
        "a box in the topology. Constant volume holds the box fixed, while constant pressure allows box "
        "scaling to adjust density. Minimization does not use constant-pressure dynamics. See Amber26, pp. 458-459."
    ),
    "igb": (
        "This selects the continuum model used to represent the solvent's electrostatic response. "
        "AMBER's omitted value of 0 disables generalized Born. The implicit-solvent menu shows the GB models "
        "and identifies Poisson-Boltzmann as dependent on its separate setup. Use a compatible topology and radii. "
        "See Amber26, chapter 4 and p. 459."
    ),
    "saltcon": (
        "This sets the concentration of mobile 1:1 ions for screening in the applicable generalized Born models. "
        "The default of 0 mol/L adds no Debye-Huckel screening. A positive value represents screening at "
        "that concentration within the model."
    ),
    "cut": (
        "This is the nonbonded cutoff in angstroms. In PME it limits the direct-space sum, with long-range "
        "electrostatics handled by the reciprocal-space calculation. In generalized Born it truncates "
        "nonbonded interactions. Use the cutoff appropriate to the force field and method. See Amber26, p. 459."
    ),
    "ntp": (
        "Pressure scaling changes the coordinates and box dimensions to control pressure. Isotropic scaling "
        "changes all axes together, and anisotropic scaling can change the axes independently. "
        "Semi-isotropic scaling requires an orthogonal box and a surface-tension interface. "
        "AMBER's default of 0 leaves pressure scaling off. See Amber26, pp. 441-442."
    ),
    "baro_stochastic": (
        "This adds stochastic cell rescaling to pressure coupling with barostat=1 and positive ntp. "
        "The AMBER default of 0 uses standard Berendsen pressure scaling. See Amber26, pp. 448-449."
    ),
    "ionstepvelocities": (
        "This chooses which integration point to use when writing velocities. AMBER defaults to "
        "half-step-ahead velocities, which can be useful for restarting. On-step velocities correspond "
        "to the reported kinetic energy and temperature."
    ),
    "temp0les": (
        "This sets a separate target temperature for locally enhanced sampling particles. A negative value "
        "uses one shared bath. This field applies to the LES workflow."
    ),
    "barostat": (
        "This selects how AMBER adjusts the box to control pressure. Berendsen couples the box continuously "
        "to the target pressure. The Monte Carlo barostat attempts discrete volume changes at the mcbarint interval."
    ),
    "pres0": (
        "This is the reference pressure for pressure-coupled dynamics. AMBER and the bundled production "
        "preset both use 1 bar as their default pressure target."
    ),
    "taup": (
        "This controls the timescale of pressure relaxation under pressure coupling. AMBER defaults to 1 ps "
        "and discusses 1 to 5 ps as a usual range. A longer relaxation time gives the box more time to respond."
    ),
    "mcbarint": (
        "This counts integration steps between Monte Carlo volume-change attempts. AMBER defaults to 100 steps. "
        "An attempt need not change the box because the proposed move can be rejected."
    ),
    "irest": (
        "A fresh step initializes its velocities, while a continuation reads them from the preceding MD restart. "
        "The builder pairs these choices with the appropriate ntx input. An initial coordinate or minimization "
        "restart does not provide a preceding MD velocity state."
    ),
    "ntx": (
        "This tells AMBER what to take from the input coordinate file. Value 1 reads coordinates. "
        "Value 5 also reads velocities when the step continues from a restart."
    ),
    "ntt": (
        "This selects the temperature-control algorithm. AMBER defaults to 0, which leaves temperature "
        "uncontrolled. Weak coupling, Andersen-like velocity reassignment and Langevin dynamics couple "
        "temperature in different ways and use different settings. The bundled protocols use Langevin. "
        "See Amber26, pp. 438-440 for the specialized thermostat options."
    ),
    "ramp_mode": (
        "A fixed schedule uses one target temperature for the whole step. A linear ramp changes the target "
        "from the start temperature to temp0 over the preproduction step."
    ),
    "ramp_start": (
        "This is the start of the temperature ramp. AMBER moves the target toward temp0 across nstlim steps. "
        "With fresh velocities, the builder also uses the start temperature to initialize them."
    ),
    "temp0": (
        "This is the reference temperature for an enabled thermostat. With a linear ramp it is the final "
        "temperature target. AMBER defaults to 300 K in the absence of a supplied target."
    ),
    "tempi": (
        "This is used when initializing fresh velocities. Zero tells AMBER to derive the initial velocities "
        "from the forces. A positive value samples velocities at that temperature."
    ),
    "gamma_ln": (
        "This is the Langevin collision frequency in inverse picoseconds. Increasing it strengthens "
        "coupling to the heat bath and changes how strongly the motion is damped. AMBER defaults to zero. "
        "The manual discusses "
        "values around 2 to 5 inverse picoseconds as examples and lower values for some implicit-solvent runs."
    ),
    "tautp": (
        "This is the temperature coupling time. Under weak coupling, smaller values hold the temperature "
        "more tightly to the target. AMBER defaults to 1 ps and discusses 0.5 to 5 ps for weak coupling."
    ),
    "vrand": (
        "This sets the interval between velocity randomizations for the Andersen-like thermostat. "
        "At positive intervals, the selected velocities are reassigned at the target temperature. "
        "Zero disables periodic randomization."
    ),
    "ig": (
        "This seeds AMBER's random number generator for operations such as velocity initialization "
        "and stochastic temperature regulation. AMBER uses a time-derived seed when the value is -1."
    ),
    "ntr": (
        "This turns on positional restraints that penalize deviations from a reference structure. "
        "With restraints enabled, choose the atoms, restraint weight and reference coordinates."
    ),
    "restraint_wt": (
        "This controls the strength of the harmonic positional restraint. At the same displacement, "
        "a larger weight gives a larger restoring force. The weight applies only to atoms in restraintmask."
    ),
    "restraintmask": (
        "This AMBER mask selects atoms for positional restraints. Use the residue and atom identifiers "
        "in the prepared topology."
    ),
    "reference": (
        "The reference supplies the coordinates the selected atoms are restrained toward. "
        "In preproduction it can be the original coordinates or an eligible earlier restart. "
        "Restrained production and its extensions share the final preproduction restart as the reference."
    ),
    "ntpr": (
        "This is the integration-step interval between progress and energy reports in the text output. "
        "A smaller interval makes the log more detailed. For example, 1,000 steps at dt=0.002 ps is 2 ps."
    ),
    "ntwr": (
        "This controls checkpoint writing during MD. Negative values use separately numbered checkpoints "
        "in AMBER. The final restart remains the file used to continue into the next stage."
    ),
    "ntwx": (
        "This is the integration-step interval between coordinate frames. Zero disables coordinate trajectory "
        "writing in a preproduction step. At dt=0.002 ps, 1,000 to 10,000 steps means one frame every "
        "0.002 to 0.020 ns. Production requires a positive interval."
    ),
    "ioutfm": (
        "This controls the coordinate trajectory format. NetCDF stores frames in binary format. "
        "The prowaps trajectory workflow uses NetCDF."
    ),
    "iwrap": (
        "This changes how coordinates are written for a periodic system. Value 1 wraps molecules back "
        "into the primary box. AMBER defaults to 0, which leaves the written coordinates unwrapped."
    ),
    "ntxo": (
        "This chooses the restart file format. AMBER supports formatted ASCII and NetCDF restarts. "
        "A restart can carry coordinates, velocities and the periodic box needed for continuation."
    ),
    "ibelly": (
        "This allows motion only for atoms selected by bellymask. Atoms outside that mask are held fixed. "
        "It changes how atoms can move during the simulation."
    ),
    "bellymask": (
        "This AMBER mask selects the atoms allowed to move when ibelly is enabled. All other atoms are "
        "held fixed, so check the selected residues against the topology."
    ),
    "noshakemask": (
        "This mask excludes selected atoms from SHAKE. It changes which bonds are constrained, so keep "
        "the timestep and force evaluation appropriate to the resulting constraint set."
    ),
    "intdiel": (
        "This specifies the dielectric constant inside the solute for the applicable GB model. Changing "
        "it changes the model's electrostatic interactions and can change the relative energies."
    ),
    "extdiel": (
        "This specifies the exterior dielectric constant in generalized Born. It represents the surrounding "
        "continuum and affects electrostatic screening."
    ),
    "rgbmax": (
        "This limits the distance used for contributions to effective Born radii. It is part of the GB "
        "solvation model and controls which surrounding atoms contribute to those radii."
    ),
    "rbornstat": (
        "This controls whether statistics on effective Born radii are collected. Enable it for diagnostics "
        "when you need that information about the generalized Born calculation."
    ),
    "offset": (
        "This offset adjusts the dielectric radii in generalized Born calculations. It is part of the implicit "
        "solvent model, so its value should match the chosen model and radius parameters."
    ),
    "gbsa": (
        "This selects the surface-area contribution for generalized Born solvation. It changes how the "
        "nonpolar contribution to solvation is represented. See Amber26, p. 74 for the model-specific modes."
    ),
    "surften": (
        "This specifies how strongly surface area contributes to the nonpolar generalized Born solvation term. "
        "Its meaning depends on the selected GB surface-area model."
    ),
    "alpb": (
        "This enables the analytical linearized Poisson-Boltzmann correction to GB electrostatics. "
        "When it is enabled, supply the solute's effective electrostatic radius in arad."
    ),
    "arad": (
        "This is the effective electrostatic radius of the solute for ALPB. The correction uses it to "
        "represent the overall dimensions of the molecule."
    ),
    "comp": (
        "This sets the compressibility used in pressure coupling. AMBER expresses values in units of "
        "one millionth of an inverse bar. The manual gives 44.6 as the default appropriate to water."
    ),
    "csurften": (
        "This sets the plane of the interface for constant-surface-tension dynamics. It applies in an "
        "orthogonal periodic box with anisotropic or semi-isotropic pressure scaling. Choose the plane "
        "to match the interfaces in the prepared system. See Amber26, p. 442."
    ),
    "gamma_ten": (
        "This is the surface tension target for the selected interface. AMBER uses dyne/cm and defaults to zero. "
        "The field applies when constant surface tension is enabled."
    ),
    "ninterface": (
        "This is the number of interfaces in the periodic box. There must be at least two. "
        "AMBER defaults to two, as appropriate for a bilayer with one interface on each side."
    ),
    "dx0": (
        "This is the initial minimization step length. A large first move can give a high energy, "
        "so the minimizer adjusts the step length as it proceeds. The AMBER default is 0.01 angstrom."
    ),
    "ntave": (
        "This sets the interval used to report averages and fluctuations in the AMBER output. "
        "It controls reporting separately from coordinate trajectory sampling."
    ),
    "ntwprt": (
        "This limits how many atoms AMBER writes to the coordinate or velocity trajectory. "
        "Any later analysis needs a topology whose atoms match the trajectory."
    ),
    "nscm": (
        "This controls how often AMBER removes center-of-mass motion. The exact handling depends on periodicity "
        "and the thermostat. AMBER defaults to 1,000 steps. See Amber26, p. 437."
    ),
    "nrespa": (
        "This controls how often slow force terms are evaluated in multiple-time-step integration. "
        "Evaluating slow forces less often changes how the trajectory is integrated."
    ),
    "t": (
        "This sets the starting time label in picoseconds. When continuing a run, AMBER can take the time "
        "from the restart file instead."
    ),
    "vlimit": (
        "This caps individual velocity components when supported by the executable. It can help with "
        "occasional integration instabilities. AMBER documents a CPU default of 20 and a special GPU default "
        "of -1 for executables without velocity limiting. See Amber26, p. 440."
    ),
    "dielc": (
        "This multiplies the dielectric used in ordinary electrostatic interactions. It is separate from "
        "the dielectric values used in generalized Born or Poisson-Boltzmann. AMBER defaults to 1."
    ),
    "fswitch": (
        "This sets the distance at which force switching begins for the method that supports it. "
        "The switching region ends at the nonbonded cutoff, so choose the values together."
    ),
    "nsnb": (
        "This sets the neighbor-list update interval for the supported nonbonded list mode. "
        "Other modes update the list differently, so this setting can be inactive."
    ),
    "jfastw": (
        "AMBER normally identifies water by residue and atom names and uses a specialized SHAKE routine. "
        "Value 4 disables that routine. You can supply water naming fields if the topology uses different names."
    ),
    "baroscalingdir": (
        "This chooses the box axis changed by the Monte Carlo barostat in anisotropic pressure scaling. "
        "The default lets AMBER choose the axis randomly for each scaling step."
    ),
    "ischeme": (
        "This chooses the conventional integrator or the leapfrog middle scheme. The middle scheme "
        "uses its own thermostat choice and thermostat frequency. See Amber26, pp. 448-449."
    ),
    "ithermostat": (
        "This chooses the temperature-control algorithm for the leapfrog middle scheme. "
        "The associated therm_par value is interpreted according to the chosen thermostat."
    ),
    "therm_par": (
        "This is the thermostat frequency for the middle scheme. It gives the friction parameter "
        "for Langevin or the collision frequency for Andersen dynamics."
    ),
    "ilrt": (
        "This enables linear interaction energy contributions in the documented sander workflow. "
        "Select the solute atoms with lrtmask and use lrt_interval for the sampling interval."
    ),
    "lrt_interval": (
        "This sets the integration-step interval between linear interaction energy samples. "
        "AMBER defaults to 50 steps and notes that frequent evaluation increases the calculation cost."
    ),
    "lrtmask": (
        "This mask selects the solute atoms for linear interaction energy. The calculation reports "
        "the interactions between those atoms and the rest of the system."
    ),
    "nkija": (
        "For ntt=9, this sets the number of thermostat integration substeps. For ntt=10, it sets the "
        "number of auxiliary velocity variables. AMBER defaults to 1 for both methods."
    ),
    "idistr": (
        "This controls how often AMBER accumulates thermostat velocity distributions. "
        "It applies to the isokinetic ntt=9 integrator."
    ),
    "sinrtau": (
        "This is the timescale used to set the auxiliary velocity masses in the ntt=10 SINR thermostat. "
        "It controls how strongly those variables couple to the physical velocities. AMBER defaults to 1 ps."
    ),
    "watnam": (
        "This is the residue name AMBER searches for when identifying water for its fast constraint routines. "
        "The default is WAT. Change it only to match the prepared topology."
    ),
    "owtnm": (
        "This is the water oxygen atom name used by the water constraint routines. "
        "The default is O. Match the atom name in the topology."
    ),
    "hwtnm1": (
        "This is the name of the first water hydrogen for the water constraint routines. "
        "The default is H1. Match the atom name in the topology."
    ),
    "hwtnm2": (
        "This is the name of the second water hydrogen for the water constraint routines. "
        "The default is H2. Match the atom name in the topology."
    ),
    "efn": (
        "When enabled, CPU pmemd divides each applied electric field component by the matching box length. "
        "AMBER defaults to leaving the specified components unscaled."
    ),
    "efphase": (
        "This specifies the phase of a time-dependent electric field in degrees. It shifts where the "
        "field starts in its oscillation. The manual describes this control for serial and MPI pmemd."
    ),
    "effreq": (
        "This controls how rapidly the applied electric field oscillates in time. The manual gives the "
        "time dependence in terms of dt, step number and phase. See Amber26, p. 460 for the CPU pmemd formula."
    ),
    "efx": (
        "This sets the electric field along x in kcal per mole, angstrom and elementary charge. "
        "AMBER defaults to zero. The manual describes this control for serial and MPI pmemd."
    ),
    "efy": (
        "This sets the electric field along y in kcal per mole, angstrom and elementary charge. "
        "AMBER defaults to zero. The manual describes this control for serial and MPI pmemd."
    ),
    "efz": (
        "This sets the electric field along z in kcal per mole, angstrom and elementary charge. "
        "AMBER defaults to zero. The manual describes this control for serial and MPI pmemd."
    ),
    "mdout_flush_interval": (
        "This sets how often pmemd reopens the main text output so buffered progress becomes visible on disk. "
        "The default is 300 seconds. Zero updates it on every printed step."
    ),
    "mdinfo_flush_interval": (
        "This sets how often pmemd reopens the progress summary. The default is 60 seconds. "
        "Zero updates it on every printed step, and a periodic update may miss the last step."
    ),
    "ene_avg_sampling": (
        "This sets the integration-step interval at which pmemd samples energies for averages. It defaults "
        "to ntpr, while 1 samples every step. It applies during MD and is effectively inactive with "
        "nonzero ntave or multiple-time-step force evaluation. See Amber26, p. 503."
    ),
    "lj1264": (
        "This controls the Lennard-Jones 12-6-4 correction. AMBER enables it by default when the topology "
        "has its C-coefficients. Enabling it without those coefficients is an error, and disabling it "
        "on such a topology leaves the other parameters fitted for the correction."
    ),
    "plj1264": (
        "This controls the related correction that uses the topology's D-coefficients. "
        "Omitting the field lets AMBER activate it based on whether those coefficients are present."
    ),
    "midpoint": (
        "This enables experimental midpoint domain decomposition. Amber26 documents it for pmemd.MPI "
        "and the runner checks that executable when it is enabled."
    ),
    "no_intermolecular_bonds": (
        "pmemd normally groups molecules linked by covalent bonds together for pressure and virial "
        "calculations. Setting 0 retains the topology's molecule definitions. That option is unavailable "
        "with extra-point force fields. See Amber26, p. 503."
    ),
}

FIELD_EXAMPLES = {
    'dt': ('Up to 0.001 ps is the manual’s suggested maximum without SHAKE. For a timestep above 0.001 ps and up to 0.002 ps, review the bond constraints. The built-ins use ntc=2 and ntf=2 at 0.002 ps.'),
    'drms': ('An example threshold of 0.001 kcal/(mol Å) is looser than 0.0001 kcal/(mol Å). A smaller threshold asks the minimizer to converge further, if the cycle limit allows.'),
    'maxcyc': ('With maxcyc=1,000 and ncyc=250, AMBER switches after 250 steepest-descent cycles and can perform up to 750 subsequent cycles if needed.'),
    'ncyc': ('With maxcyc=1,000 and ncyc=250, AMBER switches after 250 steepest-descent cycles and can perform up to 750 subsequent cycles if needed.'),
    'restraint_wt': ('RBrigour uses weights in the 0.1–0.5 and 1–5 kcal/(mol Å²) ranges at different stages. For the same displacement, the larger value applies a stronger restoring force.'),
    'restraintmask': ('!@H= selects all atoms except hydrogens. :1-100&!@H= limits that selection to residues 1–100.'),
    'ntpr': ('At dt=0.002 ps, 1,000–10,000 steps corresponds to 0.002–0.020 ns between writes.'),
    'ntwr': ('At dt=0.002 ps, 1,000–10,000 steps corresponds to 0.002–0.020 ns between writes.'),
    'cut': ('The production preset uses 8 Å. The standalone heating example uses 10 Å. Use the cutoff appropriate for the solvent and nonbonded method.'),
    'tempi': ('tempi=0 K initializes velocities from forces. A positive value, such as 300 K, uses velocity sampling at that temperature.'),
    'mcbarint': ('100 steps is the manual default. At dt=0.002 ps, that schedules an attempted volume change every 0.2 ps.'),
    'saltcon': ('0 mol/L adds no Debye-Huckel screening. A value such as 0.15 mol/L adds screening for that concentration of 1:1 mobile ions.'),
    'pres0': ('The default production protocol targets 1 bar. Set the pressure appropriate to the simulation.'),
    'taup': ('Amber26 gives 1.0 to 5.0 ps as a typical range for the pressure relaxation time. The builder accepts values outside that example range.'),
    'temp0': ('The default production protocol targets 300 K. For a linear ramp, temp0 is the final target temperature.'),
    'ramp_start': ("The packaged heating example starts at 0 K. The start and target temperatures define the endpoints of this step's ramp."),
    'gamma_ln': ('The heating and production examples use 2 and 5 per ps. These values describe thermostat coupling strength.'),
    'tautp': ('Amber26 gives 0.5 to 5.0 ps for weak coupling. Smaller values couple more tightly to the target temperature.'),
}
