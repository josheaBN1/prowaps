# Build an AMBER protocol

Open the editor in a notebook or a terminal.

```python
from prowaps.MD import protocol_builder

builder = protocol_builder("AMBER")
```

In a notebook, open the builder and click inside it before using the arrow
keys and Enter. In a terminal, run the call in an interactive session.
Choose **Preproduction** for a sequence of minimization and MD steps or
**Production** for a single MD step. Choose a new protocol to start from
suggested values or select a saved protocol to review or edit. Save changes
to a built-in protocol under a new name.

| Settings | Where to look |
| --- | --- |
| Step and integration | Choose minimization or MD. Review `maxcyc` and `ncyc` for minimization, or `dt` and `nstlim` for MD. The duration preview uses `nstlim × dt`. |
| Solvent and pressure | Choose explicit or implicit solvent. The builder shows `igb` settings for implicit solvent and pressure settings for compatible periodic runs. |
| Starting velocities and temperature | Check the restart and velocity settings. Thermostat and temperature fields depend on your selections. |
| Restraints and output | Review the atom mask and restraint weight if restraints are enabled. `ntpr` controls reporting and `ntwx` controls coordinate sampling. Production requires a positive `ntwx`. |
| Advanced fields | Use the help shown with the field for its units, accepted inputs, and any prerequisites. Check executable support for the method you choose. |

Review the native AMBER input preview, then select **Save protocol**.
The saved directory contains the step inputs and `amber.json`. Use its name
as `preprod` or `production` in `Experiment.runMD`. Python users can also
register a protocol explicitly as shown in the [API reference](../API.md#simulation).

Follow [Example 1](../examples/example_01.ipynb) to open the builder and
[Example 2](../examples/example_02.ipynb) to see how a simulation uses protocols.
