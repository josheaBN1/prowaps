from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import prowaps.bools as B


def trace(values, *, times=None) -> pd.DataFrame:
    values = list(values)
    if times is None:
        times = np.arange(len(values), dtype=float)
    return pd.DataFrame(
        {
            "Frame": np.arange(1, len(values) + 1),
            "Time (ns)": times,
            "RMSD (A)": values,
        }
    )


def test_sequences_and_pandas_keep_their_documented_shapes():
    assert B.is_inrange([1.0, 2.0, 3.0], greater_than=1.0) == [False, True, True]

    series = pd.Series([1.0, 2.0, 3.0], index=pd.Index([4, 5, 6], name="Frame"))
    result = B.is_inrange(series, less_than=3.0)
    assert isinstance(result, pd.Series)
    assert result.index.equals(series.index)
    assert result.tolist() == [True, True, False]

    frame = trace([1.0, 2.0, 3.0])
    result = B.is_inrange(frame, greater_than=1.0, less_than=3.0)
    assert result.name == "1<x<3"
    assert isinstance(result, pd.Series)
    assert result.index.tolist() == [1, 2, 3]
    assert result.tolist() == [False, True, False]


def test_nested_results_preserve_system_and_simulation_keys():
    data = {
        "one": {"sim01": trace([1.0, 2.0])},
        "two": {"sim03": trace([3.0, 4.0])},
    }
    result = B.is_inrange(data, greater_than=2.0)
    assert list(result) == ["one", "two"]
    assert list(result["one"]) == ["sim01"]
    assert result["one"]["sim01"].tolist() == [False, False]
    assert result["two"]["sim03"].tolist() == [True, True]


def test_strict_linear_and_wrapped_periodic_ranges():
    values = [350.0, 355.0, 0.0, 5.0, 10.0, 180.0]
    assert B.is_inrange(
        values,
        greater_than=350.0,
        less_than=10.0,
        period=360.0,
    ) == [False, True, True, True, False, False]
    with pytest.raises(ValueError, match="greater_than must be less"):
        B.is_inrange(values, greater_than=10.0, less_than=5.0)


def test_window_fraction_and_out_of_range_window_errors():
    frame = trace([0.0, 2.0, 2.0, 0.0], times=[0.0, 1.0, 2.0, 3.0])
    selected = B.is_inrange(frame, greater_than=1.0, ns_window=[1.0, 2.0])
    assert selected.index.tolist() == [2, 3]
    assert selected.tolist() == [True, True]
    assert B.is_inrange(
        frame,
        greater_than=1.0,
        ns_window=[1.0, 3.0],
        fraction=2 / 3,
    )
    with pytest.raises(ValueError, match=r"outside.*\[0, 3\]"):
        B.is_inrange(
            frame,
            greater_than=1.0,
            ns_window=[1.0, 4.0],
            fraction=0.1,
        )


def test_stability_for_sequences_frames_nested_results_and_incomplete_windows():
    stable = [2.0, 2.01, 1.99, 2.0, 2.01, 1.99, 2.0, 2.01, 1.99, 2.0]
    drifting = list(np.linspace(0.0, 4.5, 10))
    assert B.is_stable(stable)
    assert not B.is_stable(drifting)

    data = {
        "protein": {
            "sim01": trace(stable, times=np.linspace(0.0, 9.0, 10)),
            "sim02": trace(drifting, times=np.linspace(0.0, 9.0, 10)),
        }
    }
    result = B.is_stable(data, ns_window=[0.0, 9.0])
    assert result == {"protein": {"sim01": True, "sim02": False}}
    with pytest.raises(ValueError, match=r"outside.*\[0, 9\]"):
        B.is_stable(data["protein"]["sim01"], ns_window=[0.0, 10.0])
    with pytest.raises(ValueError, match="at least 10"):
        B.is_stable(data["protein"]["sim01"], ns_window=[0.0, 3.0])


def test_dataframe_schema_is_explicit_and_appended_columns_are_ignored():
    frame = trace([1.0, 2.0, 3.0])
    frame["appended"] = [100.0, 100.0, 100.0]
    assert B.is_inrange(frame, less_than=4.0).all()

    with pytest.raises(ValueError, match="must start"):
        B.is_inrange(frame[["Time (ns)", "Frame", "RMSD (A)"]], less_than=4.0)
    with pytest.raises(ValueError, match="numeric"):
        B.is_inrange(
            pd.DataFrame(
                {"Frame": [1], "Time (ns)": [0.0], "RMSD (A)": ["bad"]}
            ),
            less_than=4.0,
        )


def test_write_uses_mathematical_headings_and_removes_legacy_column(tmp_path):
    path = tmp_path / "analysis.dat"
    frame = trace([1.0, 2.0, 3.0])
    frame.to_csv(path, sep="\t", index=False)
    frame.attrs["dat_path"] = path

    frame["is_in_range"] = [False, False, False]
    B.is_inrange(frame, greater_than=1.0, write=True)
    written = pd.read_csv(path, sep="\t")
    assert list(written) == ["Frame", "Time (ns)", "RMSD (A)", "1<x"]
    assert written["1<x"].tolist() == [False, True, True]

    B.is_inrange(frame, less_than=3.0, write=True)
    replaced = pd.read_csv(path, sep="\t")
    assert list(replaced) == ["Frame", "Time (ns)", "RMSD (A)", "1<x", "x<3"]
    assert replaced["x<3"].tolist() == [True, True, False]

    B.is_inrange(frame, greater_than=1.0, write=True)
    repeated = pd.read_csv(path, sep="\t")
    assert list(repeated).count("1<x") == 1

    with pytest.raises(ValueError, match="returned by an Experiment analysis"):
        B.is_inrange(trace([1.0]), greater_than=0.0, write=True)


def test_windowed_fraction_persists_the_complete_trace(tmp_path):
    path = tmp_path / "analysis.dat"
    frame = trace([0.0, 2.0, 2.0, 0.0], times=[0.0, 1.0, 2.0, 3.0])
    frame.to_csv(path, sep="\t", index=False)
    frame.attrs["dat_path"] = path

    assert B.is_inrange(
        frame,
        greater_than=1,
        ns_window=[1, 2],
        fraction=1,
        write=True,
    )
    persisted = pd.read_csv(path, sep="\t")
    assert persisted["1<x"].tolist() == [False, True, True, False]


def test_nested_preflight_prevents_every_write_when_one_window_is_invalid(tmp_path):
    first_path = tmp_path / "first.dat"
    second_path = tmp_path / "second.dat"
    first = trace([1.0, 2.0, 3.0, 4.0], times=[0.0, 1.0, 2.0, 3.0])
    second = trace([1.0, 2.0], times=[0.0, 1.0])
    first.to_csv(first_path, sep="\t", index=False)
    second.to_csv(second_path, sep="\t", index=False)
    first.attrs["dat_path"] = first_path
    second.attrs["dat_path"] = second_path
    before = first_path.read_bytes()

    with pytest.raises(ValueError, match=r"two/sim02.*\[0, 1\]"):
        B.is_inrange(
            {"one": {"sim01": first}, "two": {"sim02": second}},
            greater_than=0,
            ns_window=[0, 2],
            write=True,
        )
    assert first_path.read_bytes() == before


def test_arbitrary_boolean_composition_and_mismatch_rejection():
    index = pd.Index([1, 2, 3], name="Frame")
    a = {"protein": {"sim01": pd.Series([True, False, True], index=index)}}
    b = {"protein": {"sim01": pd.Series([False, True, True], index=index)}}
    c = {"protein": {"sim01": pd.Series([False, False, True], index=index)}}

    combined = B.AND(B.OR(a, b), B.NOT(c))
    assert combined["protein"]["sim01"].tolist() == [True, True, False]

    with pytest.raises(ValueError, match="identical keys"):
        B.AND(a, {"other": {"sim01": True}})
    with pytest.raises(ValueError, match="identical keys"):
        B.OR(a, {"protein": {"sim02": True}})
    mismatched = pd.Series([True, False, True], index=[2, 3, 4])
    with pytest.raises(ValueError, match="identical Frame indexes"):
        B.AND(a, {"protein": {"sim01": mismatched}})

    assert B.XOR(True, True, True) is True
    assert B.XOR(True, True, False) is False
    for removed in ("is_in_range", "all_of", "any_of", "not_"):
        assert not hasattr(B, removed)


@pytest.mark.parametrize("unsupported", [lambda: None, object()])
def test_uncalled_methods_and_other_objects_are_not_accepted(unsupported):
    with pytest.raises(TypeError):
        B.is_inrange(unsupported, greater_than=0.0)


def test_empty_inputs_are_not_scientific_verdicts():
    with pytest.raises(ValueError, match="at least one value"):
        B.is_inrange([], greater_than=0)
    with pytest.raises(ValueError, match="no numeric traces"):
        B.is_stable({})
