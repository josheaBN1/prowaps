# Plot analysis results

Install the `plot` extra and open the plot builder with a saved Experiment.
Use `backend="terminal"` for a terminal session or `backend="html"` with
`handle.press(...)` to drive the builder from a notebook without a localhost
connection.

```python
from prowaps import plot_builder

handle = plot_builder(e)
```

## Add and arrange traces

Pick a system, trajectory, and analysis. Use **Show all .ncs** to reveal
preproduction and extension trajectories. To plot a loose cpptraj table,
supply its sampling interval and choose the value column.

Set the legend label and stride before placing a trace. Move toward a panel
edge to create another subplot. Drop a trace on an existing legend entry
to form a group or between entries to give it its own row. Group
representations include graded traces, a mean overlay, and a min/max/mean
band.

Compatible units share a Y axis by default. Press `y` during placement or
use **Y axis** in Editing to split them. With an incompatible unit the
builder opens the second axis. Editing also lets you change colours and
group membership, reorder entries, and remove the selected entry with `x`.

## Pair measurements

Press `p` during legend placement and choose a representation. Enter picks
up or drops a value in the assignment screen. The pair needs matching time
samples after striding. Cartesian groups can use a third variable for colour
or Z. Polar groups use an angle as azimuth and, in 3D, a second angle as
inclination. Complete any unfinished pair before exporting.

## Save and reopen

From the source browser press `d` for Editing, then `g` and enter a filename.
After generation, use `handle.figure` and `handle.written`. HTML holds the
interactive figure, TSV holds the plotted values, and `.plotdata` holds the
editable archive. Use `load_plotdata` to replay it or `open_for_edit` to
change its specification. PNG and SVG require a working image exporter.

To save a plot with an analysis call, pass `write_html=True`. An Experiment
writes under `graphs/<analysis-kind>/` and uses time when available. A raw
cpptraj call uses frames and accepts `graph_dir`. Use `overwrite=True` to
replace a previous graph.

[Notebook examples](../examples/example_03.ipynb) cover loose tables,
grouped traces, dual axes, paired plots, and export from Python.
