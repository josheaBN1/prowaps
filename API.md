# prowaps public API

## Types

```python
Subjects = str | list[str] | dict[str, list[int]] | None
SystemSubjects = str | list[str] | None
CreatedSubjects = dict[str, list[int]]
AnalysisResults[T] = T | dict[str, T] | dict[str, dict[str, T]]
PreparationInstruction = list[int | str]
PreparationPlan = dict[str, list[PreparationInstruction]]

SimulationStatus = Literal[
    "completed",
    "in-progress",
    "failed_preprod",
    "failed_prod",
]
```

Simulation indices in `Subjects` are integers; result keys use formatted
simulation names such as `sim01`. `None` and System lists return nested results;
a System string or one-System mapping with several simulations returns a
simulation mapping; an exact one-Simulation mapping returns the leaf directly.

## Experiment

```python
Experiment(
    root,
    *,
    executor=None,
    ion1=None,
    ion2=None,
    log_level=logging.INFO,
)
```

`experiment.systems -> list[str]` lists only Systems with validated version-5
Builds.

### Preparation and Build

```python
instructions = experiment.pdb_check(
    pdb_source,
    *,
    remove_atoms=None,
    remove_records=None,
    keep_model=1,
    convert_res=None,
    resolve_nonunique_resids="auto",
    keep_altloc="A",
    report=True,
    library=None,
    extra_lib_dirs=(),
) -> PreparationPlan
prepared = experiment.prep_pdb4tleap(pdb_source, instructions)

experiment.tleap(
    pdb_source=None,
    *,
    force=False,
    overwrite=False,
    subjects=None,
    ff="ff14SB",
    solvent_ff="tip3p",
    solvent_coords="model-paired",
    solvent_geometry=("Oct", 10.0),
    ion_frcmod=None,
    ion1=None,
    ion2=None,
    library=None,
    extra_lib_dirs=(),
) -> dict[str, SystemLayout]
```

`pdb_check()` returns a `PreparationPlan` for both a file and directory.
`remove_atoms=None` means `solvent`, `additives`, `salts`, and `hydrogens`;
metals remain. Externally, `solvent` means water and `salts` combines monatomic
ions with polyatomic salts. `remove_records=None` means altLocs, ANISOU,
SIGATM, SIGUIJ, and CONECT. Empty collections suppress those defaults.
`convert_res=None` uses the immutable MSE→MET default while `{}` disables
conversion. Other conversions retain N, CA, C, O, and OXT only. Conversion
targets must be canonical or present in the resolved residue library.

`resolve_nonunique_resids` is `"auto"`, `"chain"`, or `"resnum"`. Identity
includes chain, residue number, and insertion code. Automatic mode relabels
TER-separated conflicting chains when possible and otherwise renumbers from
the current global maximum, using Hybrid-36 when needed. Retaining CONECT
while deleting atoms emits a stale-reference warning.

`pdb_source` may be a PDB file or a directory of PDBs. `subjects` filters names
from that source. Every high-level build restores topology residue metadata and
the identifiers in `system.pdb`. Successful builds are returned even when
another input fails; the raised `BuildAggregateError` exposes
`.successful_systems` and `.failures`, each failure containing its System,
source, quarantine path, and original exception.

`solvent_coords="model-paired"` resolves as follows: tip3p→TIP3PBOX,
opc→OPCBOX, opc3→OPC3BOX, tip4pew→TIP4PEWBOX, spce→SPCBOX, fb3→FB3BOX, and
fb4→FB4BOX. An explicit mismatch warns. `solvent_geometry` is a two- or
three-item list/tuple containing `"Oct"` or `"Box"`, a positive buffer, and
an optional positive closeness. Omitting closeness uses tleap's 1.0 default.
`ion_frcmod` accepts a name with or without `frcmod.` and is loaded immediately
after the solvent script as an explicit override. Used residue-library unit,
prep, and frcmod files are deduplicated, safely quoted, and loaded before
`loadpdb`.

The default build attempts the original PDB. Set `overwrite=True` with a
PDB source to authorise a prepared retry. `force=True` controls replacement
of an existing build before simulations have been allocated.
`experiment.pdb2prmtop(...)` also accepts preparation options.

### Simulation

```python
experiment.runMD(
    *,
    preprod="RBsimple",
    production="default",
    repeats=1,
    duration_ns=10.0,
    engine="pmemd.cuda",
    subjects=None,
    temp=None,
    timestep_ps=None,
    **amber_cntrl,
) -> CreatedSubjects

experiment.extend(*, subjects, ns, engine=None) -> CreatedSubjects
```

`runMD()` allocates the next indices independently for each
selected System and synchronously runs preproduction then production for every
new simulation. `extend()` requires existing completed simulation subjects.

Register custom protocols globally before use:

```python
register_preprod(name, stages)
register_conditions(name, **amber_cntrl)
```

### Information

```python
info = experiment.info(subjects=None) -> ExperimentInfo
info.systems -> Mapping[str, SystemInfo]
info.system -> SystemInfo | dict[str, SystemInfo]
info.simulations -> Mapping[str, SimulationInfo]
info.duration_ns -> float
info.status -> SimulationStatus
info.preprod -> str
info.prod -> str
info.as_dict() -> dict
```

`SystemInfo` contains the System `name`, ordered input-PDB residue selectors
(`opdb_reslist`), and every one-indexed topology residue through final solvent
(`ind1_reslist`). Use `info.simulations["protein/sim01"]` or
`info.systems["protein"].simulations["sim01"]`. Scalar properties require
exactly one selected simulation. `experiment.info_legacy(subjects=...)`
retains the previous selector-dependent shape.

See [linked information and trajectory operations](docs/experiment-information-architecture.md)
for `strip`, `concatenate`, saved conditions, provenance and log methods.

### Analysis

All Experiment analysis methods additionally accept `source="auto"` and
`concatenations=None`. Discontinuous inputs have a frame axis without a
physical time column.


```python
experiment.rmsd(
    *, sele="@CA", ref_structure="self", ref_frame=1,
    name=None, subjects=None,
) -> AnalysisResults[pandas.DataFrame]

experiment.distance(
    *, sele_list=None, sele=None, point=None, references=None, reference=False,
    ref=False, refindex=False, name=None, geom=True, noimage=True,
    subjects=None,
) -> AnalysisResults[pandas.DataFrame]

experiment.dihedral(
    *, sele_list, name=None, range360=True,
    angle_type="degrees", subjects=None,
) -> AnalysisResults[pandas.DataFrame]
```

Named dihedral helpers have the common form:

```python
experiment.alpha(sele, *, name=None, range360=True,
                 angle_type="degrees", subjects=None)
```

The helpers are `alpha`, `beta`, `gamma`, `delta`, `epsilon`, `zeta`,
`nucleic_chi`, `c2p`, `h1p`, `phi`, `psi`, `omega`, `chi`, and `pchi`.

RMSD and daughter dihedrals use `sele`; generic dihedral uses four selections
in `sele_list`. Distance uses two selections in `sele_list`, or one `sele`
with `point=(x, y, z)`. Selections are native cpptraj expressions. Global atom
selections such as `@CA` are valid; numeric residue terms use the original PDB
identifier, for example `::A:43@CA` or daughter `::A:43`. A chainless numeric
term such as `:43` is accepted only when every mapped input residue is
chainless.

Analysis is validation-first across all selected simulations. Every topology,
trajectory, reference, sele, sampling interval, and output name must pass before
the first output is created. Each simulation DataFrame starts with `Frame`, `Time (ns)`,
and its numeric analysis column and has `dat_path` and `script_path` attributes.

## Boolean traces

Import the module explicitly:

```python
import prowaps.bools as B
```

```python
B.is_inrange(
    data,
    *,
    greater_than=None,
    less_than=None,
    ns_window=None,
    fraction=None,
    period=None,
    write=False,
)

B.is_stable(
    data,
    *,
    ns_window=None,
    slope_tolerance=0.010,
    drift_tolerance=0.20,
    noise_tolerance=0.50,
    min_points=10,
)

B.AND(*conditions)
B.OR(*conditions)
B.XOR(*conditions)
B.NOT(condition)
```

Accepted leaves are numeric sequences, one-dimensional numpy arrays, pandas
Series, and analysis DataFrames. Mappings recurse without changing keys.
`ns_window` needs a DataFrame because plain sequences do not carry physical
time. A window outside `[0, maximum Time (ns)]`, a window selecting no frames,
or a stability window with fewer than `min_points` raises before evaluation or
persistence.

Range headings are mathematical: `x<5`, `1<x`, or `1<x<5`. With a window,
fraction, and `write=True`, the persisted column still covers the complete
trace while the scalar fraction uses the window. `AND`, `OR`, and parity-based
`XOR` need at least two conditions and reject mismatched keys, lengths, or
Series indexes. `NOT` preserves the same shape.

## Low-level modules

- `prowaps.pdbtools`: PDB inspection and explicit preparation.
- `prowaps.MD`: topology construction, Amber input rendering, protocol
  registration, and raw execution.
- `prowaps.cpptraj`: raw RMSD, distance, and dihedral render/run/read functions.
- `prowaps.plot`: catalogue and plotting tools operating on persisted analyses.
- `prowaps.testing.FakeExecutor`: deterministic external-tool substitute for
  tests and examples.

## Plotting

`prowaps.experiment.plot_builder` browses an Experiment's RMSD, distance, and
dihedral analyses by simulation. In the legend placement ladder, press `y`
to place on a second Y axis. Land on an entry and press `p` to use a Cartesian
or Polar group. See the [plotting guide](docs/plotting.md)
for the notebook workflow.

RMSD, distance, generic dihedral, and named dihedral methods accept
`write_html`, `write_png`, `write_svg`, and `overwrite`. All default to
`False`. Experiment methods write one graph for the selected simulations to
`graphs/<analysis-kind>/<name>.<format>`, using the persisted time axis.
The raw `prowaps.cpptraj` functions require `graph_dir` when a format is
requested, use native frame numbers, and write `<name>.<format>` directly
into that directory. `out_dir` still controls the raw calculation files.
A skipped or failed export logs a warning and returns the successful analysis.

`prowaps.plot` exposes `PlotSpec`, `Variable`, `Pairing`, `SeriesPair`,
`build_figure`, `load_plotdata`, `open_for_edit`, and `plotly_code`.
Pass a Plotly figure to `plotly_code` to get runnable Python. Notebook builder
handles expose the same code as `handle.plotly_code` after generation.
