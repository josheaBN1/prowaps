# Repository structure

Start with the [examples](../README.md#install-from-a-checkout) for a complete
workflow or the [API reference](../API.md) for signatures and argument details.

| Package | When to use it |
| --- | --- |
| `prowaps.pdbtools` | Check and prepare PDB files using explicit paths and a preparation plan. |
| `prowaps.MD` | Open the protocol builder, load AMBER protocols, or build a topology from an explicit PDB. |
| `prowaps.cpptraj` | Measure or manipulate trajectories with an explicit topology, input files, and output location. |
| `prowaps.experiment` | Organise builds and simulations, select subjects, record work, and reopen linked results. The main entry point is `prowaps.Experiment`. |
| `prowaps.bools` | Evaluate standalone numeric traces or conditions linked to Experiment results. |
| `prowaps.plot` | Read saved tables, assemble plots, and reopen exported plot archives. |

## Work directly with files

Use standalone functions for files from any workflow. With a topology and
trajectory on disk, calculate C-alpha RMSD against the trajectory's first
frame. The returned table has cpptraj's native frame and value columns.

```python
from prowaps import cpptraj

table = cpptraj.rmsd(
    "system.prmtop",
    "prod.nc",
    sele="@CA",
    ref_structure="self",
    ref_frame=1,
    name="ca-rmsd",
    out_dir="measurements",
)
```

## Work with an Experiment

When the same data already belongs to an Experiment, select the simulation.
The method finds the topology, reads the trajectory and its extensions,
records the calculation, and includes `Time (ns)` in the saved table.

```python
from prowaps import Experiment, bools

e = Experiment("my_experiment")
table = e.rmsd(sele="@CA", subjects={"1qys": [1]})
stable = bools.is_stable(table, ns_window=[1, 2])
condition = e.bools[table.attrs["bool_id"]]
```

Use the same `bools.is_stable` function on an independent time-series
DataFrame to get a verdict. When the table is linked to an Experiment, the
function also records the evaluated frames so you can use the condition for
later coordinate extraction.

[Experiment history and linked information](experiment-information-architecture.md)
