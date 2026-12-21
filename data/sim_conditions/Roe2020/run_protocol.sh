#!/bin/sh
# Roe & Brooks (2020) J. Chem. Phys. 153, 054123 -- reference driver for the
# 10-step preparation protocol, corrected to match the paper exactly.
#
# This replaces the old min0.sh/meqfir.sh/minser.sh/prodrun.sh set. That
# split used a loop (minser.sh) assuming every step 3-9 was an MD run with
# -ref pointing at the immediately preceding step's restart file. Neither
# holds any more: steps 3-5 are minimizations (mixed in with MD steps 6-9),
# and the paper specifies steps 1-4 must all restraint-reference the
# ORIGINAL initial structure (not a rolling chain), while steps 6-8 must all
# reference step 5's output specifically. An explicit, ungeneralized script
# is easier to verify correct than a clever loop that no longer fits the
# step-type mix.
#
# This is reference/documentation for the manual workflow -- prowaps's own
# Python code (Project.prep(protocol="roe2020")) drives the equivalent
# sequence itself via simulate/prelude.py, not this script.
#
# roe2020_10_md.in contains a real $nstlim placeholder (string.Template
# syntax, like every other prowaps template) -- it is not directly readable
# by pmemd as-is. Render it first (fill in $nstlim with a concrete step
# count) before the step 10 invocation below; the paper recommends at least
# 1 ns (nstlim=500000 at dt=0.002).
#
# Usage: run_protocol.sh <prmtop> <initial_rst7> <out_dir>

set -e
PRMTOP="$1"
INITIAL="$2"
OUT="${3:-.}"
PMEMD="${PMEMDHOME:+$PMEMDHOME/bin/}pmemd.cuda"
TPL="../../../src/prowaps/templates"   # relative to this file's repo checkout

cd "$OUT"

# Step 1: minimization, -c and -ref both the initial structure.
$PMEMD -O -i "$TPL/roe2020_01_min.in" -c "$INITIAL" -ref "$INITIAL" -p "$PRMTOP" -r 01.rst -o 01.out

# Step 2: NVT MD, fresh velocities. -c rolls forward (01.rst); -ref stays the
# initial structure, per the paper.
$PMEMD -O -i "$TPL/roe2020_02_md.in" -c 01.rst -ref "$INITIAL" -p "$PRMTOP" -r 02.rst -o 02.out

# Steps 3-4: minimization, -c rolls forward, -ref stays the initial structure.
$PMEMD -O -i "$TPL/roe2020_03_min.in" -c 02.rst -ref "$INITIAL" -p "$PRMTOP" -r 03.rst -o 03.out
$PMEMD -O -i "$TPL/roe2020_04_min.in" -c 03.rst -ref "$INITIAL" -p "$PRMTOP" -r 04.rst -o 04.out

# Step 5: final unrestrained minimization. No -ref (no restraints).
$PMEMD -O -i "$TPL/roe2020_05_min.in" -c 04.rst -p "$PRMTOP" -r 05.rst -o 05.out

# Step 6: first NPT MD, fresh velocities (05.rst has none -- it's a
# minimization output). -ref is 05.rst and stays 05.rst through step 8.
$PMEMD -O -i "$TPL/roe2020_06_md.in" -c 05.rst -ref 05.rst -p "$PRMTOP" -r 06.rst -o 06.out -x 06.nc

# Steps 7-8: continue velocities (-c rolls forward), restraint reference
# stays 05.rst (NOT 06.rst/07.rst).
$PMEMD -O -i "$TPL/roe2020_07_md.in" -c 06.rst -ref 05.rst -p "$PRMTOP" -r 07.rst -o 07.out -x 07.nc
$PMEMD -O -i "$TPL/roe2020_08_md.in" -c 07.rst -ref 05.rst -p "$PRMTOP" -r 08.rst -o 08.out -x 08.nc

# Step 9: unrestrained, 2 fs. No -ref.
$PMEMD -O -i "$TPL/roe2020_09_md.in" -c 08.rst -p "$PRMTOP" -r 09.rst -o 09.out -x 09.nc

# Step 10: density stabilization. No -ref. Run in 1 ns (or longer) increments
# by re-invoking with -c 10.rst until the density has plateaued (see the
# paper's density plateau criteria) -- not automated here.
$PMEMD -O -i "$TPL/roe2020_10_md.in" -c 09.rst -p "$PRMTOP" -r 10.rst -o 10.out -x 10.nc
