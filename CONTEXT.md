# prowaps domain model

## Experiment

An **Experiment** is the directory-rooted scientific workflow exposed to users.
It owns Systems, lifecycle logging, and the flat Python interface for Build,
Simulation, Analysis, selection, and information queries.

## System

A **System** is one successfully validated molecular model derived from one
prepared PDB source. A System exists publicly only after its Build has been
promoted into the layout.

## Simulation

A **Simulation** is one numbered repeat (`simNN`) within a System. Its lifecycle
is preproduction, production, and zero or more extensions. The latest structured
event in `experiment.log` is its status record.

## Subject

A **Subject** selects Systems or Simulations. A System name selects every
matching Simulation; a mapping of System names to positive indices selects exact
Simulations. `None` selects the complete valid scope.

## Build

A **Build** converts one prepared PDB source into the canonical topology,
coordinates, solvated PDB, tleap input, and tleap log. It is constructed in an
isolated pending directory and becomes a System only after validation and atomic
promotion.

## Analysis Result

An **Analysis Result** is shaped by its Subject selector. `None` and System
lists produce `{system: {simulation: value}}`; a System string or one-System
mapping with multiple simulations produces `{simulation: value}`; an exact
one-Simulation mapping produces the value itself; multi-System mappings remain
nested. The shared Subject resolver owns this operation for analyses and
information.

## Boolean Trace

A **Boolean Trace** is a scalar or frame-indexed boolean result derived from a
numeric sequence or Analysis Result. Composition preserves System,
Simulation, and frame identity.
