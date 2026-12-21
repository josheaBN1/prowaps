# Experiment history and linked information

Use `e.info()` for a snapshot of the Experiment. Start from a simulation to see what was measured, or start from a calculation to find its inputs. The [third example notebook](../examples/example_03.ipynb) works on a temporary copy of experiment 03. Its saved-table section needs no Amber installation. Coordinate operations require `cpptraj` on PATH.

## Navigate one snapshot

```python
from prowaps import Experiment, bools as B

e = Experiment("my_experiment")
i = e.info()
sid = "1qys/sim01"
sim = i.systems["1qys"].simulations["sim01"]
assert sim is i.simulations[sid]
print(sim.duration_ns, sim.status, sim.source)
for analysis in sim.analyses.values():
    print(analysis.id, analysis.results[sid].dat_path)
```

The examples use a working copy with system `1qys`. Opening an Experiment appends an open event. Calling `info()` reads the history. Keep one snapshot for a consistent set of links. Refresh it after writing, extending or running another analysis. Paths and lazy properties such as `load()` read the files that currently exist.

The root mappings use persistent IDs. Iterating a mapping yields keys. System-local simulation keys are `sim01`, `sim02` and so on. Simulation numbers start at one. Selection restricts root collections, while links on each object still show the full calculation and its participants.

```python
one = e.info(subjects={"1qys": [1]})
assert one.single() is one.simulations["1qys/sim01"]
print(one.duration_ns, one.preprod, one.prod, one.status)
print(i.as_dict())   # compact summary with IDs
```

`single()` and the four scalar shortcuts require exactly one selected simulation. `e.systems` remains a list of names. `e.analyses`, `e.bools`, `e.strippings` and `e.concatenations` each read a fresh snapshot. In a loop, use one snapshot per iteration to avoid repeated replay.

## What each collection contains

| Collection | Records and links |
|---|---|
| `systems` | `SystemInfo` exposes the original PDB when known, build attempts, active build, simulations, original residue selectors and topology indices. `atoms` and `residues` read the current topology. |
| `builds` | `BuildInfo` stores the source, status, preparation events, config, library names, error, quarantine and topology. Inspect `config` for solvent, ion and force-field options. The solvent geometry describes the build request. |
| `simulations` | `SimulationInfo` includes the build, protocols, stage records, preproduction input paths, production path, duration, extensions, sources and linked calculations. `derived_analyses` and `derived_bools` follow contributing concatenations. |
| `sim.extensions` | `ExtensionInfo` describes completed extensions with start, duration, restart input, output path and one-based frame range calculated from the sampling interval. Failed attempts remain in the log. |
| `trajectories` | `TrajectoryInfo` identifies an ordered sequence of coordinate files, topology, sampling, time basis and frame count when known. Production counts come from MD input settings. Extraction checks actual file lengths with cpptraj. |
| `strippings` | `StripInfo.results[sid]` links input and output trajectories and exposes removed and retained atom indices. Each output has its own topology. |
| `analyses` | `AnalysisInfo` represents an invocation. `results` contains one `AnalysisResultInfo` per subject with paths, selection, columns, rows, trajectory, availability and linked conditions. |
| `bools` | `BoolInfo` exposes operation, parameters, `ns_window`, parent analysis or operands, subjects, domains and values. |
| `concatenations` | `ConcatenationInfo` links direct parents, children, contributing simulations, frame origins, output trajectory, analyses and conditions. |
| `plots` | `PlotInfo` exposes export records, associated results and written files where recorded. |

`TopologyInfo.residues` and `.atoms` are pandas tables. Each atom points to a topology residue index. Available chain, number and insertion fields come from topology flags. Always use the measured trajectory's topology when inspecting stripped indices.

### Builds and preparation

`e.tleap(source)` and `e.pdb2prmtop(source)` prefer an original PDB when a directory has both original and prepared siblings. Pass the prepared file directly to select it. Explicit preparation changes in `pdb2prmtop` are applied before building.

An ordinary failed build is quarantined. With `overwrite=True` and a supplied PDB source, a failed original attempt can run the preparation workflow and retry if the prepared text differs. This retry disables automatic residue conversion. `force=True` is the separate flag for replacing a validated build. A replaced build is retained in a hidden previous-build directory. A system with simulation directories rejects forced topology replacement. Use a separate system for a different parameterisation.

```python
for attempt in i.builds.values():
    print(attempt.id, attempt.system, attempt.status, attempt.ff)
    print(attempt.source, attempt.preparation, attempt.quarantine)
```

## Log and versioning

`experiment.json` holds layout version 5 settings. `experiment.log` is the JSON Lines history. The `message` field contains the readable entry. No separate text log is required.

```python
note = e.log.add("Checked the common 10–15 ns interval.")
print(e.log[note["number"]]["message"])
for event in e.log.records():
    if event.get("repeat_of"):
        print(event["message"], e.log[event["repeat_of"]]["timestamp"])
```

Line references are one-based. A command start reserves a sequential ID such as `rmsd01`, `strip01` or `concat01`. Nested calls carry a parent ID. Completed and failed commands record their outcomes. Repeated effective arguments and recorded inputs trigger a warning naming the earliest matching command, its outcome and line number. A repeat runs again. Existing analysis pairs are preserved by adding the new ID to a colliding name. The analysis `overwrite` option controls graph exports. A changed production chain gives later analyses a different input version.

Writers use `.prowaps.lock` and flush log events to disk. A truncated final record generates a replay warning and prevents further appends until repaired. Keep the log in its original order. Recorded trajectory versions use relative paths, file sizes and modification times. Copy files with timestamps preserved. These checks do not detect a replacement that retains both size and timestamp. Tables have a separate digest of the measurement columns so adding boolean columns leaves the original measurement valid.

The plotting catalogue reads logged input paths and measurements first and then searches for paired legacy scripts and data. The snapshot lists recognised old simulation tables with `legacy/` IDs. Their availability is `unverified`. They can be read as standalone tables. Run a fresh analysis to create a versioned link for coordinate extraction. Missing historical results cannot be reconstructed from log text alone.

## Analyses and saved conditions

```python
traces = e.rmsd(sele="@CA", subjects="1qys")
run_id = traces["sim01"].attrs["analysis_id"]
verdicts = B.is_stable(traces, ns_window=[10, 15])
stable = e.bools[traces["sim01"].attrs["bool_id"]]
print(verdicts, stable.id, stable.ns_window)

B.is_inrange(traces, less_than=1.5, ns_window=[10, 15], write=True)
low = e.bools[traces["sim01"].attrs["bool_id"]]
run = e.analyses[run_id]
print(run.bools.latest("is_stable").id)
display_table = run.results[sid].load()
```

Capture the ID immediately after each test. `run.load()` returns a mapping of subject IDs to reloaded tables. Each linked result can also be loaded individually. Boolean calls on linked tables register automatically. Standalone inputs keep the numerical behaviour without registration. Mixed runs, transformed measurements and duplicate subjects in a single linked evaluation are rejected.

`is_stable` returns one Python bool per trace. Its verdict covers exactly the interval passed as `ns_window`. The condition stores this interval. Concatenation follows the parent analysis to its saved `Time (ns)` and `Frame` columns and checks the evaluated frames against the stored domain. `None` covers all samples analysed at the time. Later extensions do not expand a past verdict.

| Test | Selection for `value=True` | Selection for `value=False` |
|---|---|---|
| Scalar True | All evaluated samples | None |
| Scalar False | None | All evaluated samples |
| Per-frame mask | True samples inside the window | False samples inside the window |

Both endpoints count. Outside-window samples are excluded in both cases. A fraction threshold on `is_inrange` yields a scalar verdict with the same selection rules. Without a fraction, DataFrame inputs produce a Series indexed by frame.

For the saved experiment 03 CA RMSD tables, 10–15 ns spans frames 500–750. With default stability thresholds only sim01 passes. The True selection contains 251 samples and the False selection contains 502. Intersecting stability with RMSD below 1.5 Å leaves 211 samples. These numbers describe the supplied traces.

`write=True` on `is_inrange` reloads the current TSV, merges a full-trace threshold column and replaces the file atomically. Repeated headings gain an ID suffix on linked results. The evaluated interval and any fraction verdict remain in `bools/<id>.json`. A full-trace column by itself does not specify that interval.

```python
both = stable & low
either = stable | low
different = stable ^ low
outside = ~low
print(both.operands, both.values)
```

Linked operators persist new `BoolInfo` objects. Binary operations require the same Experiment, subject set and compatible source versions. They use the intersection of evaluated frames even for OR. A scalar applies only to its evaluated frames. NOT keeps the original domain. Empty intersections fail. Use the existing `B.AND`, `B.OR`, `B.XOR` and `B.NOT` helpers for raw numerical values.

## Choose a trajectory

```python
strip = e.strip(subjects="1qys", sele=":WAT,Na+,Cl-")
pair = strip.results[sid]
print(pair.input.topology.atom_count, pair.output.topology.atom_count)
dry = e.rmsd(subjects={"1qys": [1]}, source=strip.id)
wet = e.rmsd(subjects={"1qys": [1]}, source="original")
```

The default `source="auto"` uses a matching stripped version when available. A new extension makes a previous strip incomplete for the current chain. Automatic selection warns and falls back to original coordinates. A specific strip ID can still address historical data. MD uses original restarts. Strips live under each simulation's `stripped/<id>/` directory.

## Concatenate and trace frames

```python
preview = e.concatenate(bools=stable, dry_run=True)
print(preview["count"], preview["parents"])
accepted = e.concatenate(bools=stable)
rejected = e.concatenate(bools=stable, value=False)
subset = e.concatenate(bools=[stable, low], combine="and")

first = e.concatenate(subjects={"1qys": [1, 2]}, frames=[500, 501, 502])
child = e.concatenate(concatenations=[first], frames=[4, 2, 2])
print(child.components)
print(child.frame(2))
```

| Argument | Behaviour |
|---|---|
| `subjects` | Standard simulation selector. Production and completed extensions form one one-based sequence. Preproduction is excluded. |
| `concatenations` | IDs or objects in input order, after any explicitly selected simulations. Each parent has its own output frame numbers. |
| `frames` | Shared ordered sequence or mapping such as `{"1qys/sim01":[2,1],"1qys/sim02":[5]}`. Repeated positions are retained. |
| `bools`, `combine`, `value` | One saved condition or a list. Combine with `"and"` or `"or"`, then select the requested polarity, default True. Conditions pin the original version. |
| `source` | `"auto"`, `"original"` or a strip ID. A condition can use the corresponding representation of its measured frames. |
| `ns_window`, `stride` | Filter by original time and keep every nth eligible item per source. Default stride 1. |
| `name`, `dry_run` | Optional descriptive name. Preview returns count, grouped components and direct parent IDs without publishing an output. |

Without explicit sources, the frame mapping or conditions supply subjects. Otherwise the default is all completed simulations. Inputs must be nonempty after filtering. Different systems are allowed when their topology sections match. Comparison ignores the title and version header and is deliberately strict about other sections. There is no implicit atom reordering or structural alignment.

Each `concatenations/concatNN/` contains the input script, NetCDF, matching topology and `frames.json`. Contiguous runs are packed in the manifest. `.frames` expands them in output order. `.frame(2)` returns the second output position. In the example that position comes from the first parent's second position, sim01 frame 501, local frame 1 of `ext1.nc`. Position 3 repeats it. `components` groups original simulation frames and loses interleaving. Use `frames` to reconstruct the exact sequence.

```python
table = child.rmsd(sele="@CA", write_html=True)
print(e.info().simulations[sid].concatenations)
print(e.concatenations[first.id].children)
```

Contiguous samples from one original version retain physical timestamps. Discontinuous or reordered results use a frame-only table and frame axis. Per-frame thresholds remain available. Stability and physical-window boolean tests require physical time. Use `child.distance(...)`, `child.dihedral(...)` or the Experiment analysis methods with `concatenations=[child.id]` for additional measurements.

### Low-level cpptraj calls

```python
from prowaps import cpptraj

path = cpptraj.concatenate(
    topology=sim.original.topology.path,
    trajectories={sim.prod_path: [500], sim.extensions[sid + "/ext01"].path: [1, 2]},
    out_dir="boundary_example",
    name="boundary",
)
```

Raw indices are local to each file and begin at one. The caller supplies a compatible topology. `cpptraj.strip(topology, trajectories, sele=..., out_dir=...)` returns the output topology and coordinate paths. Raw calls write scripts and validate output frame counts independently of Experiment history.

