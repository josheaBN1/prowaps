# prowaps developer guide

Version 5 deliberately uses native Python for workflow control. Keep the
public `Experiment` class flat and thin while placing implementation depth in
focused preparation, simulation, analysis, subject, information, and boolean
modules.

## Layer boundaries

1. `prowaps.core` owns paths, templates, command execution, and shared errors.
2. `prowaps.pdbtools`, `prowaps.MD`, and `prowaps.cpptraj` are reusable
   scientific primitives without Experiment-layout policy.
3. `prowaps.experiment` owns layout v5, Subject resolution, transactionality,
   lifecycle replay, and selector-driven result shaping.
4. `prowaps.bools` transforms sequences, pandas traces, and Analysis Result
   Trees without knowing about simulation execution.
5. plotting and catalogue code consume persisted analysis tables.

Do not add an alternate workflow DSL, lazy callable evaluation, expression
objects, compatibility adapters, or scattered legacy-layout branches. Python
already supplies sequencing, looping, branching, and composition.

The domain vocabulary and ownership rules live in `CONTEXT.md`.

## Version-5 invariants

- A System is discoverable only when its `build/` directory has exactly one
  prepared-source PDB plus all five canonical outputs.
- A build is created in a pending directory and atomically promoted after
  validation. A forced rebuild must leave the prior valid build intact if the
  replacement fails.
- Pending and previous-build paths must never survive in retained inputs or
  logs; records are rebased to `build/` or their durable failure quarantine.
- Every high-level build restores and validates topology residue metadata and
  PDB atom/residue identifiers before promotion.
- One frozen tleap configuration validates and renders the scientific options
  used by raw, Experiment, and composite builds. Transactional directory and
  artifact policy remains in `ExperimentBuild`.
- `pdb_check()` produces a keyed, line-indexed `PreparationPlan`; preparation
  validates source keys and line targets before writing.
- Multi-PDB builds attempt every input and retain typed failure quarantines.
- Simulation directories use `simNN`; repeat allocation is monotonic per
  System.
- A new simulation runs preproduction and production in that order before the
  next simulation starts.
- All execution is synchronous. The executor owns subprocess-group cleanup.
- `experiment.log` is the only simulation lifecycle store. Engine inputs and
  outputs remain the detailed scientific execution record.
- Analysis preflights every selected simulation before creating any output.
- Public analysis and information results are shaped by the selector: nested,
  simulation mapping, or direct leaf.
- One `SubjectResolver` owns validation, deterministic ordering, and shaping.
- Boolean code selects the third table column by position after explicitly
  validating `Frame` and `Time (ns)`; columns appended on the right do not
  change the analysed values.

## Lifecycle records

`ExperimentLog.record()` emits one JSON object per line and always supplies
the stable fields `timestamp`, `event`, `message`, `system`, `simulation`,
`phase`, `presets`, `status`, and `duration_ns`. It flushes and fsyncs each
record. Extra fields may capture the engine, resolved conditions, paths, or
failure type.

Write the start event before external work and a success or failure event
afterward. `ExperimentInfo` replays only recognized lifecycle statuses and
takes the latest event for each selected simulation. Do not create a second
status file.

## Extending scientific operations

For cpptraj-backed analysis:

1. implement a raw render/run/read function in `prowaps.cpptraj`;
2. add orchestration to `ExperimentAnalysis` for Subject selection, stable
   naming, time conversion, persistence, and event logging;
3. expose a thin typed method on `Experiment`;
4. preflight all selected inputs before execution and shape results through
   `SubjectResolver`;
5. extend catalogue/plot consumers and contract tests.

Raw functions must not learn Experiment directories or add presentation
columns. Orchestration must not duplicate Subject parsing.

For protocols, use `register_preprod()` and `register_conditions()` before an
MD call. Keep resolved production conditions in lifecycle events so extension
and reopen behavior is reproducible without another metadata file.

## Testing

Use `FakeExecutor` for complete build-to-analysis campaigns. It produces the
same artifact roles as external tools while keeping tests deterministic and
fast. Tests should cover exact return shapes, files, ordering, failure events,
reopen behavior, and validation boundaries—not private implementation steps.

Run:

```bash
uv sync --extra dev --extra plot --extra notebook
uv run pytest -q
uv run ruff check src tests --exclude '*.ipynb'
```

The default suite uses `FakeExecutor` and needs no Amber installation. An
opt-in cpptraj smoke test uses real local simulation inputs and is skipped
until `PROWAPS_CPPTRAJ_TOP` and `PROWAPS_CPPTRAJ_TRAJ` are set:

```bash
uv run pytest -m cpptraj
```

Validate and run the three [example notebooks](README.md#install-from-a-checkout) in fresh Jupyter kernels. Use real AmberTools for the live sections and keep MD disabled. Check that the saved notebooks have empty outputs and execution counts, and that execution leaves the fixture files unchanged.
