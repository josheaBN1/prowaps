"""Display striding, and what "match stride" has to mean to be correct.

Compute functions deliberately have no stride parameter (AGENT_BRIEF
invariant 15): cpptraj's `rms` has no frame-range input of its own, and a
pandas filter applied after the full trace was already written to disk would
mean the file and the returned data disagreed. Thinning a trace for *display*
is this layer's job, on the full DataFrame the compute layer already returns.

**The matching quantity is physical time, not row count.** Two trajectories
written at different ``ntwx`` -- or a stripped or offset-concatenated one --
have different ``ns_per_frame``, so "every 5th row" means different things in
each. ``stride_ns = frames x ns_per_frame`` is what has to agree: every 5th
frame at 0.02 ns/frame and every 2nd at 0.05 ns/frame are both a 0.1 ns
stride and are correctly matched.

Where an exact match is impossible the answer is a refusal or a stated
approximation, never a silent one. In particular nothing here interpolates:
if the new trace is natively coarser than the axis it is joining, matching
would mean inventing samples, so it blocks and offers to coarsen the axis
instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal, Sequence

from .model import Series

Severity = Literal["exact", "info", "warn", "block"]

#: Beyond this relative error, an inexact match needs explicit confirmation
#: rather than a note -- 0.5% of a 100 ns axis is half a nanosecond of drift
#: between two traces that are being read as aligned.
CONFIRM_ABOVE_PCT = 0.5

#: How far a coarsening may go before it stops being worth offering.
MAX_HARMONISE_FACTOR = 100


@dataclass(frozen=True)
class StrideOption:
    """One way out of a stride that cannot be matched exactly."""

    label: str
    frames: int | None = None
    achieved_ns: float | None = None
    harmonise_axis_to_ns: float | None = None


@dataclass(frozen=True)
class StrideMatch:
    """The verdict on "make this new series match what is already here"."""

    severity: Severity
    reason: str
    frames: int | None = None
    achieved_ns: float | None = None
    target_ns: float | None = None
    error_pct: float = 0.0
    alternatives: tuple[StrideOption, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.severity != "block"

    @property
    def needs_confirmation(self) -> bool:
        return self.severity == "warn" and self.error_pct > CONFIRM_ABOVE_PCT


def stride_ns(series: Series) -> float:
    return series.stride.ns


def axis_stride_targets(existing: Sequence[Series]) -> list[float]:
    """The distinct physical strides already on an axis, coarsest last."""
    return sorted({round(stride_ns(s), 12) for s in existing})


def _lcm_ns(a: float, b: float) -> float:
    """Coarsest interval both sampling rates land on exactly."""
    fa = Fraction(a).limit_denominator(10**6)
    fb = Fraction(b).limit_denominator(10**6)
    lcm = Fraction(math.lcm(fa.numerator, fb.numerator), math.gcd(fa.denominator, fb.denominator))
    return float(lcm)


def match_stride(existing: Sequence[Series], ns_per_frame: float) -> StrideMatch:
    """Resolve "match stride?" for a series about to join ``existing``.

    :param existing: The series already on the target axis.
    :param ns_per_frame: The new series' native sampling rate.
    """
    if ns_per_frame <= 0:
        return StrideMatch("block", f"ns_per_frame must be positive, got {ns_per_frame!r}")

    targets = axis_stride_targets(existing)
    if not targets:
        return StrideMatch("block", "nothing on this axis to match yet; choose a stride")

    if len(targets) > 1:
        # Picking one silently would align the newcomer to whichever series
        # happened to be added first, which is not a decision this code can
        # make on the user's behalf.
        coarsest = max(targets)
        return StrideMatch(
            "block",
            f"this axis already holds {len(targets)} different strides "
            f"({', '.join(f'{t:g} ns' for t in targets)}); pick which to match",
            alternatives=tuple(
                [
                    StrideOption(
                        label=f"match {t:g} ns ({_users(existing, t)})",
                        frames=_frames_for(t, ns_per_frame),
                        achieved_ns=t,
                    )
                    for t in targets
                ]
                + [StrideOption(label=f"harmonise the whole axis to {coarsest:g} ns",
                                harmonise_axis_to_ns=coarsest)]
            ),
        )

    target = targets[0]
    k = target / ns_per_frame

    if k < 1 and not math.isclose(k, 1.0, rel_tol=1e-9):
        # The newcomer is natively coarser than the axis. Matching downward
        # would mean fabricating samples between the ones that exist.
        return StrideMatch(
            "block",
            f"this series is sampled every {ns_per_frame:g} ns, coarser than the axis' "
            f"{target:g} ns. Matching would require inventing data.",
            target_ns=target,
            alternatives=(
                StrideOption(label=f"keep every frame ({ns_per_frame:g} ns, coarser than the axis)",
                             frames=1, achieved_ns=ns_per_frame),
                StrideOption(label=f"coarsen the whole axis to {ns_per_frame:g} ns",
                             harmonise_axis_to_ns=ns_per_frame),
            ),
        )

    nearest = max(1, round(k))
    if math.isclose(k, nearest, rel_tol=1e-9, abs_tol=1e-12):
        natives = {round(s.source.ns_per_frame, 12) for s in existing}
        if natives != {round(ns_per_frame, 12)}:
            other = sorted(natives)[0]
            return StrideMatch(
                "info",
                f"matched at {target:g} ns: every {nearest} frame(s) x {ns_per_frame:g} ns here, "
                f"every {_frames_for(target, other)} x {other:g} ns on the axis",
                frames=nearest, achieved_ns=target, target_ns=target,
            )
        return StrideMatch("exact", f"matched at {target:g} ns (every {nearest} frame(s))",
                           frames=nearest, achieved_ns=target, target_ns=target)

    achieved = nearest * ns_per_frame
    error = abs(achieved - target) / target * 100.0
    alternatives = [
        StrideOption(label=f"use every {nearest} frame(s) -> {achieved:g} ns ({error:.2f}% off)",
                     frames=nearest, achieved_ns=achieved),
    ]
    harmonised = _lcm_ns(target, ns_per_frame)
    if harmonised <= MAX_HARMONISE_FACTOR * max(target, ns_per_frame):
        alternatives.append(
            StrideOption(label=f"coarsen everything to {harmonised:g} ns (exact for both)",
                         harmonise_axis_to_ns=harmonised)
        )
    return StrideMatch(
        "warn",
        f"{target:g} ns is not a whole number of this series' {ns_per_frame:g} ns frames "
        f"(x{k:.4f}); the closest is {achieved:g} ns, {error:.2f}% off",
        frames=nearest, achieved_ns=achieved, target_ns=target, error_pct=error,
        alternatives=tuple(alternatives),
    )


def _frames_for(target_ns: float, ns_per_frame: float) -> int:
    return max(1, round(target_ns / ns_per_frame))


def _users(existing: Sequence[Series], target: float) -> str:
    names = [s.label for s in existing if math.isclose(stride_ns(s), target, rel_tol=1e-9)]
    return ", ".join(names[:3]) + ("..." if len(names) > 3 else "")


# ----------------------------------------------------------------------
# Advisory checks that are not about stride but are asked at the same moment
# ----------------------------------------------------------------------
#: A new trace covering less of the axis than this is probably not meant to
#: be read against the others at face value.
MIN_COVERAGE = 0.25

#: Below this many points a "line" is really a scatter of a few samples.
MIN_POINTS = 20


def addition_warnings(new: Series, existing: Sequence[Series]) -> list[str]:
    """Non-blocking things worth saying as a series joins an axis."""
    out: list[str] = []
    if len(new.x) < MIN_POINTS:
        out.append(f"only {len(new.x)} point(s) after striding")
    if not existing or not len(new.x):
        return out

    spans = [s.span_ns for s in existing if len(s.x)]
    if not spans:
        return out
    lo, hi = min(s[0] for s in spans), max(s[1] for s in spans)
    n0, n1 = new.span_ns

    if n1 < lo or n0 > hi:
        out.append(
            f"covers {n0:g}-{n1:g} ns, which does not overlap the axis' {lo:g}-{hi:g} ns at all"
        )
    elif (hi - lo) > 0 and (min(n1, hi) - max(n0, lo)) / (hi - lo) < MIN_COVERAGE:
        out.append(
            f"covers {n0:g}-{n1:g} ns, under {MIN_COVERAGE:.0%} of the axis' {lo:g}-{hi:g} ns"
        )

    units = {s.y_label for s in existing if s.y_label} | ({new.y_label} if new.y_label else set())
    if len(units) > 1:
        out.append(f"mixes different quantities on one y-axis: {sorted(units)}")
    return out
