# Analyse a trajectory

Use `Experiment.rmsd`, `Experiment.distance`, or `Experiment.dihedral`
when your data belongs to an Experiment. Use the matching `prowaps.cpptraj`
function when you have topology and trajectory files from another source.
Both routes need `cpptraj` on PATH.

Choose the atoms with `sele` or `sele_list`. Inside an Experiment, a residue
selection like `::A:10` addresses the original PDB chain and residue
number. Standalone cpptraj calls use cpptraj's native selection syntax.

```python
table = e.distance(
    subjects={"1qys": [1]},
    sele_list=["::A:10@CA", "::A:20@CA"],
)
```

A single simulation returns a DataFrame. A system name returns a mapping
from simulation names to DataFrames. Omitting `subjects` returns the
mappings for all systems. An Experiment saves each result and its input
script under the system's `analysis/<kind>/` directory. Use `e.info()`
to find the recorded input trajectory and saved output for a calculation.

For examples of both entry points, see the [structure guide](repository-structure.md).
For linked conditions and coordinate sources, see [Experiment history](experiment-information-architecture.md).
