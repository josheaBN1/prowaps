"""Time conversion, in exactly one place.

The old code carried both ``frame_to_ns=50`` (frames per ns) and
``frames_per_ns=0.02`` (which is actually *ns per frame*). They are reciprocals
expressed under confusable names, and mixing them up silently rescales every
time axis by 2500x. That is a scientific-correctness bug, not a style nit.

``timestep_ps`` (what actually goes into the mdin's ``dt=``) is the true
foundation quantity. ``ns_per_frame`` -- the one quantity everything on the
analysis side is expressed in -- is *derived* from ``timestep_ps`` and
``ntwx`` via :func:`compute_ns_per_frame`, never asserted independently.
Two independent constants that happen to agree today is exactly how the old
frame_to_ns/frames_per_ns bug happened: nothing stops them drifting apart the
moment someone changes ``ntwx`` without also updating the other one.
"""

from __future__ import annotations

import numpy as np

#: The timestep actually written into every mdin's ``dt=`` field (ps).
DEFAULT_TIMESTEP_PS = 0.002

#: Default trajectory write frequency (steps between saved frames).
DEFAULT_NTWX = 10000


def compute_ns_per_frame(timestep_ps: float = DEFAULT_TIMESTEP_PS, ntwx: int = DEFAULT_NTWX) -> float:
    """ns of simulation time represented by one written frame.

    The single place the ``timestep_ps`` / ``ntwx`` -> ``ns_per_frame``
    relationship is computed; callers should derive from this rather than
    hand-picking a matching ``ns_per_frame`` constant.
    """
    return timestep_ps * ntwx / 1000.0


#: Default write frequency: 2 fs timestep, ntwx=10000 -> 20 ps/frame.
DEFAULT_NS_PER_FRAME = compute_ns_per_frame()


def frames_to_ns(frames, ns_per_frame: float = DEFAULT_NS_PER_FRAME):
    """Convert a frame index (scalar or array-like) to nanoseconds."""
    return np.asarray(frames, dtype=float) * ns_per_frame


def ns_to_frames(ns: float, ns_per_frame: float = DEFAULT_NS_PER_FRAME) -> int:
    """Convert nanoseconds to a whole number of frames (rounded)."""
    return int(round(ns / ns_per_frame))


def ns_to_steps(ns: float, timestep_ps: float = DEFAULT_TIMESTEP_PS) -> int:
    """Convert a simulation duration in ns to an Amber ``nstlim``."""
    return int(round(ns * 1000.0 / timestep_ps))
