# prowaps

**PROtein design and analysis With AI, Physics, and Slick-ass graphs**

`prowaps` builds, runs, inspects, and analyses Amber molecular-dynamics
experiments through ordinary Python. Python loops, branches, functions, and
exceptions are the workflow language; `Experiment` owns the filesystem and
scientific operations.

## Install from a checkout

Use Python 3.10 or newer. From the repository root, install the editable
package and its plotting and notebook extras.

```bash
python -m pip install -e ".[plot,notebook]"
```

Select that Python environment as your Jupyter kernel and open the examples
from the repository root or from `examples/`.

| Notebook | What it covers |
| --- | --- |
| [1. Protocol building and topology prep](examples/example_01.ipynb) | Open the protocol builder, check PDBs, apply edits, and build topologies. |
| [2. Simulation running and analysis](examples/example_02.ipynb) | Inspect the bundled experiment, run measurements, and see how to launch or extend MD. |
| [3. Bools, stripping, concatenating, and plotting](examples/example_03.ipynb) | Evaluate conditions, select and trace frames, and build and export plots. |

The notebooks use temporary working directories. Install AmberTools with
`tleap` and `cpptraj` on PATH to run the topology and trajectory sections.
MD launches and extensions are disabled by default. Examples 2 and 3 also
use the bundled saved measurements when cpptraj is unavailable.
The bundled simulation uses the Top7 structure deposited by Kuhlman et al.
[PDB entry 1QYS](https://www.rcsb.org/structure/1QYS) and [wwPDB usage policy](https://www.wwpdb.org/about/usage-policies).

See the [repository structure guide](docs/repository-structure.md), the
[public API](API.md), and the [developer guide](README_dev.md).

## Windows and Linux support

All pure-Python features run on Windows and Linux. External tools are not
bundled: activate the environment that provides each executable before using
the related feature.

| Capability | Windows and Linux support | Requirement |
| --- | --- | --- |
| PDB preparation, experiment layout, Boolean logic, and plotting | Native | Python dependencies only |
| RMSD, distance, and dihedral analysis | Native | `cpptraj` available on `PATH` |
| System builds | Where supported by the local toolchain | `tleap` and `cpptraj` available on `PATH` |
| Molecular dynamics | Where supported by the selected local engine | The selected `engine`, such as `pmemd.cuda` or `sander`, available on `PATH` |

On Windows, confirm cpptraj discovery with `Get-Command cpptraj`. To run a
real cpptraj smoke test from a source checkout, point the test at an existing
Amber topology and trajectory, then run:

```powershell
$env:PROWAPS_CPPTRAJ_TOP = "C:\path\to\system.prmtop"
$env:PROWAPS_CPPTRAJ_TRAJ = "C:\path\to\prod.nc"
uv run pytest -m cpptraj
```

If an Amber executable is only available through Linux or WSL, run the whole
Python environment there so the executable and its input paths share one OS.

## A complete workflow

```python
from prowaps import Experiment
import prowaps.bools as B

e = Experiment("my_experiment")

instructions = e.pdb_check("./pdbs/protein.pdb")
prepared = e.prep_pdb4tleap("./pdbs/protein.pdb", instructions)
e.tleap(prepared)

created = e.runMD(
    preprod="RBsimple",
    production="default",
    repeats=3,
    duration_ns=2.0,
    engine="pmemd.cuda",
)

rmsd = e.rmsd(sele="@CA")
stable = B.is_stable(rmsd, ns_window=[1.0, 2.0])
in_band = B.is_inrange(rmsd, greater_than=1.0, less_than=3.0)
accepted = B.AND(stable, B.OR(in_band, B.NOT(in_band)))
```

Calls are synchronous. `runMD()` returns only after every newly
allocated simulation completes or one fails. Its return value records the
exact indices created, for example `{"protein": [1, 2, 3]}`. Calling it again
allocates the next available names (`sim04`, `sim05`, and so on).

`pdb_check()` always returns a dictionary, including for one file:
`{"protein": [[line_number, field, value], ...]}`. Directory preparation uses
these keys, not list position, and rejects missing or unknown names. By
default it keeps MODEL serial 1, prefers altLoc `A`, converts MSE to MET,
repairs non-unique residue identifiers automatically, removes water,
additives, salts (monatomic ions plus polyatomic salts), hydrogens, altLocs,
ANISOU, SIGATM, SIGUIJ, and CONECT, and retains metals. Pass an empty
`convert_res={}`, `remove_atoms=()`, or `remove_records=()` to disable that
class of edit.

The tleap solvent options are `solvent_ff`, `solvent_coords`, and
`solvent_geometry`. The default `("Oct", 10.0)` omits closeness so tleap uses
its 1.0 default. `solvent_coords="model-paired"` selects TIP3PBOX, OPCBOX,
OPC3BOX, TIP4PEWBOX, SPCBOX, FB3BOX, or FB4BOX for the corresponding standard
model. `ion_frcmod` deliberately overrides the ion parameters loaded by the
water script. Residue-library unit and frcmod files used by the input PDB are
loaded automatically before `loadpdb`.

## Subjects and result shapes

Methods that create simulations accept system subjects:

```python
e.runMD(subjects=None)                  # every System
e.runMD(subjects="protein")             # one System
e.runMD(subjects=["protein", "ligand"]) # ordered Systems
```

Analysis, extension, and information methods accept all Subject forms:

```python
subjects = None
subjects = "protein"
subjects = ["protein", "ligand"]
subjects = {"protein": [1, 3], "ligand": [2]}
```

Results collapse according to the selector:

```python
all_results = e.rmsd()                             # {system: {sim: frame}}
one_system = e.rmsd(subjects="protein")            # {sim: frame}
some_sims = e.rmsd(subjects={"protein": [1, 3]})   # {sim: frame}
frame = e.rmsd(subjects={"protein": [1]})          # DataFrame
```

Each table begins with `Frame`, `Time (ns)`, and the numeric analysis column.
RMSD, distance, generic dihedral, and the named dihedral helpers all use this
contract.

## Build layout

A successful version-5 System Build is self-contained:

```text
my_experiment/
  experiment.json
  experiment.log
  protein/
    build/
      protein_trdy.pdb
      system.prmtop
      system.inpcrd
      system.pdb
      system.tleap.in
      system.leap.log
    sim01/
      preprod_RBsimple_01_min.in
      ...
      prod.in
      prod.nc
      prod.rst7
    analysis/
      rmsd/
```

The prepared input keeps its filename. If that name is `system.pdb`, it is
stored as `input_system.pdb` so it cannot collide with the canonical solvated
structure. Builds happen in isolation and become visible only after all
artifacts and restored topology/PDB identifiers validate. If several input PDBs
are supplied, all are attempted; `BuildAggregateError` reports successes and
typed failures. Failed attempts remain in `build_failed`, `build_failed_02`,
and later quarantine directories. Retained tleap inputs and logs always refer
to the final `build/` or durable quarantine path, never a staging directory.

This is a clean layout break. Version-4 experiment roots are rejected and are
not migrated automatically.

## Simulation protocols and extension

Built-in preproduction presets are `RBsimple` and `RBrigour`; the built-in
production conditions name is `default`. Register custom definitions before
running:

```python
from prowaps import register_conditions, register_preprod

register_preprod("my_preprod", stages)
register_conditions("my_conditions", temp0=310.0, ntb=2)
e.runMD(preprod="my_preprod", production="my_conditions")
```

To build a protocol from a terminal or a notebook, run:

```python
from prowaps.MD import protocol_builder

protocol_builder("AMBER")
```

Use the arrow keys and Enter to create a new protocol or copy a preset. Review
the AMBER inputs and save the protocol by name, then select that name directly:

```python
e.runMD(preprod="MyPrep", production="MyProd", duration_ns=10)
```

Preproduction can have several steps. Production has one MD step and receives
its step count from `duration_ns` at run time.


Extend exact simulations and query their updated duration:

```python
target = {"protein": [1]}
e.extend(subjects=target, ns=2.0)
assert e.info(target).duration_ns == 4.0
```

`experiment.log` is a flushed JSON-lines lifecycle record. Reopening an
experiment replays the latest event per simulation. The possible statuses are
`completed`, `in-progress`, `failed_preprod`, and `failed_prod`. Scalar
properties such as `duration_ns` require exactly one selected simulation;
`info.simulations` is keyed by IDs such as `protein/sim01`. Use
`e.info_legacy()` for the old result shape. See the
[linked information guide](docs/experiment-information-architecture.md) and
[example 3](examples/example_03.ipynb) for saved conditions, stripping,
concatenation and frame provenance.

Analysis selections use native cpptraj syntax. `@CA` is a valid global atom
selection. Numeric residue identifiers are always interpreted in the original
PDB numbering: use `::A:43@CA` (including an insertion code where applicable,
for example `::A:43B`). A numeric selection without `::CHAIN` is valid only
for a chainless structure. Daughter dihedrals take one `sele` resolving to
exactly one residue; generic dihedral takes `sele_list`, and distance takes
either a two-entry `sele_list` or one `sele` with `point=`.

## Boolean traces

The canonical module is `prowaps.bools`:

```python
import prowaps.bools as B

per_frame = B.is_inrange(
    e.rmsd(sele="@CA"),
    greater_than=1.0,
    less_than=2.5,
    ns_window=[5.0, 10.0],
)

majority = B.is_inrange(
    e.rmsd(sele="@CA", subjects={"protein": [1]}),
    greater_than=1.0,
    less_than=2.5,
    ns_window=[5.0, 10.0],
    fraction=0.5,
)
```

Bounds are strict. `period=360` supports wrapped angular ranges. Supplying
`fraction` returns one boolean per leaf; otherwise numeric sequences become
lists and pandas inputs become frame-indexed Series. Nested result keys are
preserved.

`write=True` appends the mathematical condition heading (`x<5`,
`1<x`, or `1<x<5`) in the `.dat` files associated with Experiment analysis
tables and removes the obsolete `is_in_range` column. With `ns_window` and
`fraction`, the saved Boolean column covers the complete trace while the scalar
decision uses only the window. Invalid windows fail across all leaves before
any file is changed. Use `&`, `|`, `^` and `~` on saved
`BoolInfo` objects for persistent combinations. Pass
the result of an analysis call—never an uncalled method—to boolean functions.

`AND`, `OR`, parity-based `XOR`, and `NOT` compose arbitrary logic while
requiring identical nested keys and frame indexes. Raw `zip` and comprehensions avoid a
dependency but can silently truncate or discard frame identity. pandas `&`,
`|`, and `~` are excellent for one Series but require manual traversal of a
nested result tree.

## Interrupts and failures

An MD error stops the call immediately. On `KeyboardInterrupt`, the active
local subprocess group is terminated, the failed phase is logged, and the
interrupt is re-raised. A process killed without cleanup naturally retains its
last `in-progress` event.

See `examples/experiment_workflow.ipynb` for an unexecuted end-to-end notebook
and `API.md` for the compact public reference.
