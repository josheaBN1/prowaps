"""Boolean operations for numeric traces and shaped Experiment results."""

from __future__ import annotations

from .experiment.conditions import registered
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd

_LEGACY_WRITE_COLUMN = "is_in_range"


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _map_leaves(data: Any, operation: Callable[[Any], Any]) -> Any:
    if isinstance(data, Mapping):
        return {key: _map_leaves(value, operation) for key, value in data.items()}
    return operation(data)


def _iter_leaves(data: Any, path: tuple[object, ...] = ()):
    if isinstance(data, Mapping):
        for key, value in data.items():
            yield from _iter_leaves(value, (*path, key))
        return
    yield path, data


def _leaf_name(path: tuple[object, ...]) -> str:
    return "/".join(str(item) for item in path) if path else "input"


def _numeric_data(
    data: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, pd.DataFrame | None]:
    if isinstance(data, pd.DataFrame):
        columns = list(data.columns)
        if data.attrs.get("frame_only"):
            values,frames,_,_=_numeric_data(pd.Series(data.iloc[:,1].to_numpy(),index=data.Frame))
            return values,frames,None,data
        if len(columns) < 3:
            raise ValueError("analysis DataFrames need Frame, Time (ns), and a numeric data column")
        if columns[0] != "Frame" or columns[1] != "Time (ns)":
            raise ValueError(
                "analysis DataFrame columns must start with 'Frame', 'Time (ns)', "
                "and the numeric analysis column"
            )
        try:
            frames = pd.to_numeric(data[columns[0]], errors="raise").to_numpy(dtype=float)
            times = pd.to_numeric(data[columns[1]], errors="raise").to_numpy(dtype=float)
            values = pd.to_numeric(data[columns[2]], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Frame, Time (ns), and the third analysis column must be numeric"
            ) from error
        source = data
    elif isinstance(data, pd.Series):
        try:
            values = pd.to_numeric(data, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("analysis Series values must be numeric") from error
        frames = data.index.to_numpy(copy=True)
        times = None
        source = None
    elif isinstance(data, np.ndarray) or _is_sequence(data):
        try:
            values = np.asarray(data, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("numeric sequence values must be numeric") from error
        if values.ndim != 1:
            raise ValueError("numeric input must be one-dimensional")
        frames = np.arange(len(values))
        times = None
        source = None
    else:
        raise TypeError(
            "expected a numeric sequence, pandas Series/DataFrame, or nested mappings"
        )
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("numeric input must be one-dimensional and finite")
    if times is not None and (not np.isfinite(times).all() or not np.isfinite(frames).all()):
        raise ValueError("Frame and Time (ns) must contain finite numeric values")
    if values.size == 0:
        raise ValueError("numeric input must contain at least one value")
    if times is not None and times.size > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("Time (ns) must be strictly increasing")
    return values, frames, times, source


def _window_selection(
    times: np.ndarray | None,
    ns_window: Sequence[float] | None,
) -> np.ndarray | None:
    if ns_window is None:
        return None
    if times is None:
        raise ValueError("ns_window requires an analysis DataFrame with Time (ns)")
    if isinstance(ns_window, (str, bytes)) or len(ns_window) != 2:
        raise ValueError("ns_window must contain exactly [start, end]")
    try:
        start, end = (float(value) for value in ns_window)
    except (TypeError, ValueError) as error:
        raise ValueError("ns_window endpoints must be finite numbers") from error
    if not math.isfinite(start) or not math.isfinite(end) or start < 0 or start > end:
        raise ValueError("ns_window endpoints must be finite, non-negative, and ordered")
    maximum = float(times.max())
    if end > maximum + 1e-10:
        raise ValueError(
            f"ns_window [{start:g}, {end:g}] is outside the available simulation "
            f"range [0, {maximum:g}] ns"
        )
    selected = (times >= start - 1e-10) & (times <= end + 1e-10)
    if not selected.any():
        raise ValueError(
            f"ns_window [{start:g}, {end:g}] contains no sampled frames within "
            f"[0, {maximum:g}] ns"
        )
    return selected


def _write_path(frame: pd.DataFrame) -> Path:
    candidate = frame.attrs.get("dat_path")
    if candidate is None:
        raise ValueError("write=True requires a DataFrame returned by an Experiment analysis")
    path = Path(candidate).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"analysis data file does not exist: {path}")
    if not os.access(path, os.W_OK) or not os.access(path.parent, os.W_OK):
        raise PermissionError(f"analysis data file is not writable: {path}")
    return path


def _persist(frame: pd.DataFrame, values: np.ndarray, heading: str) -> None:
    path = _write_path(frame)
    updated = frame.copy()
    if "analysis_id" in frame.attrs:
        from .experiment.log import current
        updated=pd.read_csv(path,sep="\t")
        if heading in updated:
            heading+=f" [{current.get().id}]"
        frame.attrs["bool_column"]=heading
    if _LEGACY_WRITE_COLUMN in updated.columns:
        updated = updated.drop(columns=[_LEGACY_WRITE_COLUMN])
    updated[heading] = values.astype(bool)
    with NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".pending",
        delete=False,
    ) as handle:
        pending = Path(handle.name)
    try:
        updated.to_csv(pending, sep="\t", index=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    if _LEGACY_WRITE_COLUMN in frame.columns:
        frame.drop(columns=[_LEGACY_WRITE_COLUMN], inplace=True)
    frame[heading] = values.astype(bool)


def _range_heading(lower: float | None, upper: float | None) -> str:
    if lower is None:
        assert upper is not None
        return f"x<{upper:g}"
    if upper is None:
        return f"{lower:g}<x"
    return f"{lower:g}<x<{upper:g}"


def _preflight(
    data: Any,
    *,
    ns_window: Sequence[float] | None,
    write: bool = False,
    min_points: int | None = None,
) -> None:
    errors: list[str] = []
    root_type_error: TypeError | None = None
    leaf_count = 0
    for path, leaf in _iter_leaves(data):
        leaf_count += 1
        try:
            values, _frames, times, frame = _numeric_data(leaf)
            selected = _window_selection(times, ns_window)
            active_size = values.size if selected is None else int(selected.sum())
            if min_points is not None and active_size < min_points:
                raise ValueError(
                    f"stability analysis needs at least {min_points} sampled points; "
                    f"the selected trace has {active_size}"
                )
            if write:
                if frame is None:
                    raise ValueError("write=True is supported only for analysis DataFrames")
                _write_path(frame)
        except (OSError, TypeError, ValueError) as error:
            errors.append(f"{_leaf_name(path)}: {error}")
            if not path and isinstance(error, TypeError):
                root_type_error = error
    if leaf_count == 0:
        raise ValueError("invalid analysis input(s): input contains no numeric traces")
    if errors:
        if len(errors) == 1 and root_type_error is not None:
            raise root_type_error
        raise ValueError("invalid analysis input(s): " + "; ".join(errors))


@registered
def is_inrange(
    data: Any,
    *,
    greater_than: float | None = None,
    less_than: float | None = None,
    ns_window: Sequence[float] | None = None,
    fraction: float | None = None,
    period: float | None = None,
    write: bool = False,
) -> Any:
    """Apply strict numeric bounds while preserving input shape and frame identity."""
    if not isinstance(write, bool):
        raise TypeError("write must be a bool")
    if greater_than is None and less_than is None:
        raise ValueError("supply greater_than and/or less_than")
    for name, value in (("greater_than", greater_than), ("less_than", less_than)):
        if value is not None and not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if period is not None and (not math.isfinite(float(period)) or float(period) <= 0):
        raise ValueError("period must be a positive finite number")
    if (
        period is None
        and greater_than is not None
        and less_than is not None
        and float(greater_than) >= float(less_than)
    ):
        raise ValueError("greater_than must be less than less_than unless period is supplied")
    if fraction is not None and (
        not math.isfinite(float(fraction)) or not 0 <= float(fraction) <= 1
    ):
        raise ValueError("fraction must be within [0, 1]")

    lower = None if greater_than is None else float(greater_than)
    upper = None if less_than is None else float(less_than)
    periodicity = None if period is None else float(period)
    heading = _range_heading(lower, upper)
    _preflight(data, ns_window=ns_window, write=write)

    def evaluate(leaf: Any) -> Any:
        values, frames, times, frame = _numeric_data(leaf)
        compared = values if periodicity is None else np.mod(values, periodicity)
        lower_value = lower if periodicity is None or lower is None else lower % periodicity
        upper_value = upper if periodicity is None or upper is None else upper % periodicity
        if (
            periodicity is not None
            and lower_value is not None
            and upper_value is not None
            and lower_value >= upper_value
        ):
            matches = (compared > lower_value) | (compared < upper_value)
        else:
            matches = np.ones(values.size, dtype=bool)
            if lower_value is not None:
                matches &= compared > lower_value
            if upper_value is not None:
                matches &= compared < upper_value
        if write:
            assert frame is not None
            _persist(frame, matches, heading)

        selected = _window_selection(times, ns_window)
        active = matches if selected is None else matches[selected]
        active_frames = frames if selected is None else frames[selected]
        if fraction is not None:
            return bool(active.mean() + 1e-12 >= float(fraction))
        if frame is not None or isinstance(leaf, pd.Series):
            return pd.Series(
                active,
                index=pd.Index(active_frames, name="Frame"),
                name=heading,
            )
        return active.tolist()

    return _map_leaves(data, evaluate)


@registered
def is_stable(
    data: Any,
    *,
    ns_window: Sequence[float] | None = None,
    slope_tolerance: float = 0.010,
    drift_tolerance: float = 0.20,
    noise_tolerance: float = 0.50,
    min_points: int = 10,
) -> Any:
    """Return one stability boolean per numeric trace."""
    tolerances = {
        "slope_tolerance": slope_tolerance,
        "drift_tolerance": drift_tolerance,
        "noise_tolerance": noise_tolerance,
    }
    for name, value in tolerances.items():
        if not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if isinstance(min_points, bool) or not isinstance(min_points, int) or min_points < 3:
        raise ValueError("min_points must be an integer of at least 3")
    _preflight(data, ns_window=ns_window, min_points=min_points)

    def evaluate(leaf: Any) -> bool:
        values, frames, times, _ = _numeric_data(leaf)
        selected = _window_selection(times, ns_window)
        x = times if times is not None else np.asarray(frames, dtype=float)
        if selected is not None:
            x, values = x[selected], values[selected]
        slope, intercept = np.polyfit(x, values, deg=1)
        residuals = values - (slope * x + intercept)
        noise = float(np.std(residuals, ddof=2))
        span = float(x.max() - x.min()) if x.size > 1 else 0.0
        drift = abs(float(slope)) * span
        return bool(
            abs(float(slope)) <= float(slope_tolerance)
            and drift <= float(drift_tolerance)
            and noise <= float(noise_tolerance)
        )

    return _map_leaves(data, evaluate)


def _mapping_conditions(
    conditions: tuple[Any, ...],
    combine: Callable[[tuple[Any, ...]], Any],
) -> Any:
    mappings = [condition for condition in conditions if isinstance(condition, Mapping)]
    if not mappings:
        return combine(conditions)
    keys = tuple(mappings[0])
    expected = set(keys)
    if any(set(mapping) != expected for mapping in mappings[1:]):
        raise ValueError("boolean result mappings must have identical keys")
    return {
        key: _mapping_conditions(
            tuple(
                condition[key] if isinstance(condition, Mapping) else condition
                for condition in conditions
            ),
            combine,
        )
        for key in keys
    }


def _bool_array(condition: Any, *, length: int | None = None) -> np.ndarray:
    array = np.asarray(condition)
    if array.ndim != 1 or array.dtype.kind != "b":
        raise TypeError("frame-wise conditions must be one-dimensional booleans")
    if length is not None and len(array) != length:
        raise ValueError("frame-wise boolean values must have identical lengths")
    return array


def _combine_leaves(
    conditions: tuple[Any, ...],
    operation: Callable[[np.ndarray, np.ndarray], np.ndarray],
    symbol: str,
) -> Any:
    if all(isinstance(condition, (bool, np.bool_)) for condition in conditions):
        scalar_result = bool(conditions[0])
        for condition in conditions[1:]:
            scalar_result = bool(
                operation(np.asarray(scalar_result), np.asarray(bool(condition)))
            )
        return scalar_result

    series = [condition for condition in conditions if isinstance(condition, pd.Series)]
    if series:
        reference = series[0].index
        if any(not item.index.equals(reference) for item in series[1:]):
            raise ValueError("frame-wise boolean Series must have identical Frame indexes")
        arrays: list[np.ndarray] = []
        for condition in conditions:
            if isinstance(condition, pd.Series):
                arrays.append(_bool_array(condition.to_numpy(), length=len(reference)))
            elif isinstance(condition, (bool, np.bool_)):
                arrays.append(np.full(len(reference), bool(condition), dtype=bool))
            else:
                arrays.append(_bool_array(condition, length=len(reference)))
        series_result = arrays[0]
        for array in arrays[1:]:
            series_result = operation(series_result, array)
        names = [str(item.name) for item in series if item.name]
        return pd.Series(
            series_result,
            index=reference.copy(),
            name=f"({f' {symbol} '.join(names)})" if names else None,
        )

    arrays = [_bool_array(condition) for condition in conditions]
    if len({len(array) for array in arrays}) != 1:
        raise ValueError("frame-wise boolean values must have identical lengths")
    array_result = arrays[0]
    for array in arrays[1:]:
        array_result = operation(array_result, array)
    return array_result.tolist()


def AND(*conditions: Any) -> Any:
    if len(conditions) < 2:
        raise ValueError("AND needs at least two conditions")
    return _mapping_conditions(
        conditions,
        lambda leaves: _combine_leaves(leaves, np.logical_and, "&"),
    )


def OR(*conditions: Any) -> Any:
    if len(conditions) < 2:
        raise ValueError("OR needs at least two conditions")
    return _mapping_conditions(
        conditions,
        lambda leaves: _combine_leaves(leaves, np.logical_or, "|"),
    )


def XOR(*conditions: Any) -> Any:
    if len(conditions) < 2:
        raise ValueError("XOR needs at least two conditions")
    return _mapping_conditions(
        conditions,
        lambda leaves: _combine_leaves(leaves, np.logical_xor, "^"),
    )


def NOT(condition: Any) -> Any:
    if isinstance(condition, Mapping):
        return {key: NOT(value) for key, value in condition.items()}
    if isinstance(condition, pd.Series):
        values = _bool_array(condition.to_numpy())
        return pd.Series(
            np.logical_not(values),
            index=condition.index.copy(),
            name=f"~({condition.name})",
        )
    if isinstance(condition, (bool, np.bool_)):
        return not bool(condition)
    return np.logical_not(_bool_array(condition)).tolist()


__all__ = ["AND", "NOT", "OR", "XOR", "is_inrange", "is_stable"]
