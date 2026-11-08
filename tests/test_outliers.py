"""Unit tests for duplicates and outliers in core/preprocessing.py."""

import numpy as np
import pandas as pd
import pytest

from core.preprocessing import (
    compute_outlier_bounds,
    handle_outliers,
    outlier_mask,
    outlier_report,
    remove_duplicates,
)


# ---------------- duplicates ----------------
def make_dup() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 1, 2, 3, 3], "b": ["x", "x", "y", "z", "w"]})


def test_remove_duplicates_keeps_first_and_original_index():
    out = remove_duplicates(make_dup())

    assert out.index.tolist() == [0, 2, 3, 4]


def test_remove_duplicates_on_a_subset():
    out = remove_duplicates(make_dup(), subset=["a"])

    assert out.index.tolist() == [0, 2, 3]


def test_remove_duplicates_without_duplicates_returns_equal_copy():
    df = pd.DataFrame({"a": [1, 2, 3]})

    pd.testing.assert_frame_equal(remove_duplicates(df), df)


def test_remove_duplicates_does_not_modify_original():
    df = make_dup()
    remove_duplicates(df)

    assert len(df) == 5


def test_remove_duplicates_unknown_column_raises():
    with pytest.raises(ValueError, match="Unknown column"):
        remove_duplicates(make_dup(), subset=["nope"])


def test_remove_duplicates_empty_subset_raises():
    with pytest.raises(ValueError, match="empty"):
        remove_duplicates(make_dup(), subset=[])


# ---------------- bounds ----------------
def make_num() -> pd.DataFrame:
    return pd.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0, 5.0, 100.0], "y": [1, 2, 3, 4, 5, 6]}
    )


def test_iqr_bounds_values():
    assert compute_outlier_bounds(make_num(), ["x"]) == {"x": (-1.5, 8.5)}


def test_iqr_custom_threshold_widens_bounds():
    low, high = compute_outlier_bounds(make_num(), ["x"], threshold=3)["x"]

    assert (low, high) == (-5.25, 12.25)


def test_zscore_bounds_match_mean_and_std():
    values = [10.0] * 10 + [11.0] * 9 + [100.0]
    df = pd.DataFrame({"x": values})

    low, high = compute_outlier_bounds(df, ["x"], method="zscore")["x"]
    series = pd.Series(values)

    assert np.isclose(low, series.mean() - 3 * series.std(ddof=0))
    assert np.isclose(high, series.mean() + 3 * series.std(ddof=0))
    assert outlier_mask(df, {"x": (low, high)})["x"].tolist() == [False] * 19 + [True]


def test_missing_values_are_ignored():
    df = pd.DataFrame({"x": [1.0, 2.0, None, 3.0, 4.0, 5.0, 100.0]})
    bounds = compute_outlier_bounds(df, ["x"])
    mask = outlier_mask(df, bounds)

    assert not mask["x"].iloc[2]  # a missing value is never an outlier
    assert mask["x"].sum() == 1


def test_constant_column_has_no_outliers():
    df = pd.DataFrame({"x": [7.0, 7.0, 7.0]})
    bounds = compute_outlier_bounds(df, ["x"])

    assert bounds == {"x": (7.0, 7.0)}
    assert outlier_mask(df, bounds)["x"].sum() == 0


def test_bounds_errors():
    df = make_num()

    with pytest.raises(ValueError, match="Unknown column"):
        compute_outlier_bounds(df, ["nope"])
    with pytest.raises(ValueError, match="Unknown method"):
        compute_outlier_bounds(df, ["x"], method="magic")
    with pytest.raises(ValueError, match="positive"):
        compute_outlier_bounds(df, ["x"], threshold=0)
    with pytest.raises(ValueError, match="not numeric"):
        compute_outlier_bounds(pd.DataFrame({"t": ["a", "b"]}), ["t"])
    with pytest.raises(ValueError, match="not numeric"):
        compute_outlier_bounds(pd.DataFrame({"b": [True, False]}), ["b"])
    with pytest.raises(ValueError, match="no values"):
        compute_outlier_bounds(pd.DataFrame({"x": [np.nan, np.nan]}), ["x"])


# ---------------- report ----------------
def test_outlier_report():
    df = make_num()
    report = outlier_report(df, compute_outlier_bounds(df, ["x", "y"]))

    assert report["column"].tolist() == ["x", "y"]
    assert report["n_outliers"].tolist() == [1, 0]
    assert report["pct_outliers"].tolist() == [16.67, 0.0]
    assert report.loc[0, "upper"] == 8.5


# ---------------- handle ----------------
def test_remove_drops_rows_and_keeps_index():
    df = make_num()
    out = handle_outliers(df, compute_outlier_bounds(df, ["x"]), action="remove")

    assert out.index.tolist() == [0, 1, 2, 3, 4]


def test_clip_caps_values_and_keeps_other_columns():
    df = make_num()
    out = handle_outliers(df, compute_outlier_bounds(df, ["x"]), action="clip")

    assert out["x"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 8.5]
    assert out["y"].tolist() == df["y"].tolist()
    assert len(out) == len(df)


def test_original_is_not_modified():
    df = make_num()
    handle_outliers(df, compute_outlier_bounds(df, ["x"]), action="clip")

    assert df["x"].max() == 100.0


def test_unknown_action_raises():
    with pytest.raises(ValueError, match="Unknown action"):
        handle_outliers(make_num(), {}, action="magic")


def test_empty_bounds_return_a_copy():
    df = make_num()

    pd.testing.assert_frame_equal(handle_outliers(df, {}), df)


def test_bounds_with_unknown_column_raise():
    for action in ("remove", "clip"):
        with pytest.raises(ValueError, match="Unknown column"):
            handle_outliers(make_num(), {"nope": (0.0, 1.0)}, action=action)


def test_bounds_learned_on_train_are_applied_to_test():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]})
    test = pd.DataFrame({"x": [5.0, 100.0]})

    bounds = compute_outlier_bounds(train, ["x"])
    out = handle_outliers(test, bounds, action="clip")

    assert bounds["x"] == (-3.0, 13.0)
    assert out["x"].tolist() == [5.0, 13.0]