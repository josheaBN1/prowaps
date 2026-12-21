"""Cartesian and Polar groups over explicitly paired series."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..core import PlotError

if TYPE_CHECKING:
    from .model import Series, Variable

Mode = Literal["cartesian_colour", "cartesian_3d", "polar_colour", "polar_3d"]
MODE_LABELS: dict[Mode, str] = {
    "cartesian_colour": "Cartesian 2D + Colour",
    "cartesian_3d": "Cartesian 3D",
    "polar_colour": "Polar 2D + Colour",
    "polar_3d": "Polar 3D",
}
SLOTS = {
    "cartesian_colour": ("X", "Y", "Colour"),
    "cartesian_3d": ("X", "Y", "Z"),
    "polar_colour": ("r", "θ", "Colour"),
    "polar_3d": ("r", "θ", "ζ"),
}
GEOMETRY = {
    "cartesian_colour": "xy", "cartesian_3d": "scene",
    "polar_colour": "polar", "polar_3d": "scene",
}


@dataclass(frozen=True)
class SeriesPair:
    first: str | None
    second: str | None
    confirmed: bool = False

    def __post_init__(self) -> None:
        if not self.first and not self.second:
            raise PlotError("A pair must contain at least one source.")

    @property
    def members(self) -> tuple[str, ...]:
        return tuple(sid for sid in (self.first, self.second) if sid is not None)


@dataclass(frozen=True)
class Pairing:
    mode: Mode
    mapping: tuple[int, int, int]
    pairs: tuple[SeriesPair, ...]

    def __post_init__(self) -> None:
        if self.mode not in MODE_LABELS:
            raise PlotError(f"Unknown pair representation {self.mode!r}.")
        if sorted(self.mapping) != [0, 1, 2]:
            raise PlotError("Assign each source variable to exactly one slot.")
        if not self.pairs:
            raise PlotError("A Cartesian or Polar group needs at least one pair.")

    @property
    def members(self) -> list[str]:
        return [sid for pair in self.pairs for sid in pair.members]

    def complete_pair(self) -> SeriesPair | None:
        return next((p for p in self.pairs if p.first and p.second), None)


def available_modes(first: Series, second: Series) -> list[Mode]:
    modes: list[Mode] = ["cartesian_colour", "cartesian_3d"]
    if first.y_axis.angular or second.y_axis.angular:
        modes.append("polar_colour")
    if (first.y_axis.angular and second.y_axis.angular
            and first.y_axis.unit == second.y_axis.unit
            and not first.x_axis.angular and first.x_axis.unit):
        modes.append("polar_3d")
    return modes


def default_mapping(mode: Mode, first: Series, second: Series) -> tuple[int, int, int]:
    if mode == "polar_3d":
        return 0, 1, 2
    if mode == "polar_colour":
        if first.y_axis.angular and second.y_axis.angular:
            return 0, 1, 2
        return (2, 1, 0) if first.y_axis.angular else (1, 2, 0)
    return 1, 2, 0


def provenance(series: Series) -> tuple | None:
    source = series.source
    if source.experiment_root is None or not source.system or not source.simulation:
        return None
    return source.experiment_root, source.system, source.simulation


def cross_simulation(first: Series, second: Series) -> bool:
    left, right = provenance(first), provenance(second)
    return left is not None and right is not None and left != right


def variables(first: Series, second: Series) -> tuple[Variable, Variable, Variable]:
    return first.x_axis, first.y_axis, second.y_axis


def signature(config: Pairing, first: Series, second: Series) -> tuple:
    source_variables = variables(first, second)
    return config.mode, tuple(
        (source_variables[i].quantity, source_variables[i].axis_key) for i in config.mapping
    )


def check_pair(config: Pairing, pair: SeriesPair, first: Series, second: Series) -> None:
    if first.id == second.id or first.source.key == second.source.key:
        raise PlotError("A pair requires two different series.")
    if cross_simulation(first, second) and not pair.confirmed:
        raise PlotError("Confirm pairing these analyses from different simulations.")
    if first.x_axis.axis_key != second.x_axis.axis_key:
        raise PlotError("Pair X units differ. Select series with the same X unit.")
    if (len(first.x) != len(second.x) or not len(first.x)
            or not np.allclose(first.x, second.x, rtol=1e-12, atol=1e-12)
            or not np.all(np.diff(first.x) > 0)):
        raise PlotError("Pair X grids differ or are not increasing. Adjust stride or select matching series.")
    if config.mode not in available_modes(first, second):
        raise PlotError(f"{MODE_LABELS[config.mode]} is unavailable for these quantities and units.")
    if not np.isfinite(first.y).all() or not np.isfinite(second.y).all():
        raise PlotError("Paired series require finite Y values.")
    if config.mode.startswith("polar"):
        r, theta, third = config.mapping
        axes = variables(first, second)
        values = first.x, first.y, second.y
        if axes[r].angular or np.any(values[r] < 0):
            raise PlotError("Polar radius requires a nonnegative linear variable.")
        if not axes[theta].angular or (config.mode == "polar_3d" and not axes[third].angular):
            raise PlotError("Polar angle slots require angular variables.")


def labels_for(config: Pairing, first: Series, second: Series) -> tuple[str, ...]:
    axes = variables(first, second)
    labels = [v.label for v in axes]
    if labels[1] == labels[2]:
        labels[1:] = [f"{s.label} ({s.y_axis.unit})" for s in (first, second)]
    return tuple(labels[i] for i in config.mapping)


def mapped_values(
    config: Pairing, first: Series, second: Series, *, mean: bool = False,
) -> tuple[tuple[np.ndarray, ...], tuple[Variable, ...]]:
    axes = variables(first, second)
    values = (first.x, first.y, second.y)
    if mean:
        averages = []
        for array, axis in zip(values, axes):
            if axis.angular:
                radians = np.deg2rad(array) if axis.unit == "degrees" else array
                vector = _time_mean(first.x, np.exp(1j * radians))
                angle = np.angle(vector) if abs(vector) > 1e-12 else np.nan
                if np.min(array) >= 0:
                    angle %= 2 * np.pi
                    if np.isclose(angle, 2 * np.pi, rtol=0, atol=1e-12):
                        angle = 0.0
                average = np.rad2deg(angle) if axis.unit == "degrees" else angle
            else:
                average = _time_mean(first.x, array)
            averages.append(np.array([average]))
        values = tuple(averages)
    return tuple(values[i] for i in config.mapping), tuple(axes[i] for i in config.mapping)


def _time_mean(time: np.ndarray, values: np.ndarray):
    if len(time) == 1:
        return values[0]
    return np.sum(np.diff(time) * (values[:-1] + values[1:]) / 2) / (time[-1] - time[0])
