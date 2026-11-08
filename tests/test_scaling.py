"""Unit tests for the scaling functions in core/preprocessing.py."""

import numpy as np
import pandas as pd
import pytest

from core.preprocessing import apply_scalers, fit_scalers, scale_columns


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0],
            "salaire": [1000, 2000, 3000, 5000],
            "ville": ["a", "b", "a", "b"],
        },
        index=[5, 6, 7, 8],
    )


def test_standard_mean_zero_std_one():
    out = scale_columns(make_df(), {"age": "standard"})

    assert np.isclose(out["age"].mean(), 0.0)
    assert np.isclose(out["age"].std(ddof=0), 1.0)


def test_minmax_between_zero_and_one():
    out = scale_columns(make_df(), {"salaire": "minmax"})

    assert out["salaire"].min() == 0.0
    assert out["salaire"].max() == 1.0
    assert out.loc[6, "salaire"] == 0.25


def test_two_methods_and_other_columns_untouched():
    out = scale_columns(make_df(), {"age": "standard", "salaire": "minmax"})

    assert out["ville"].tolist() == ["a", "b", "a", "b"]
    assert out.index.tolist() == [5, 6, 7, 8]
    assert out["salaire"].max() == 1.0
    assert np.isclose(out["age"].mean(), 0.0)


def test_original_is_not_modified():
    df = make_df()
    scale_columns(df, {"age": "standard"})

    assert df["age"].tolist() == [20.0, 30.0, 40.0, 50.0]


def test_empty_config_returns_a_copy():
    df = make_df()

    pd.testing.assert_frame_equal(scale_columns(df, {}), df)


def test_non_numeric_column_raises():
    with pytest.raises(ValueError, match="not numeric"):
        scale_columns(make_df(), {"ville": "standard"})


def test_boolean_column_raises():
    df = pd.DataFrame({"ok": [True, False]})

    with pytest.raises(ValueError, match="not numeric"):
        scale_columns(df, {"ok": "minmax"})


def test_missing_values_raise():
    df = make_df()
    df.loc[5, "age"] = None

    with pytest.raises(ValueError, match="missing values"):
        scale_columns(df, {"age": "standard"})


def test_unknown_column_raises():
    with pytest.raises(ValueError, match="Unknown column"):
        scale_columns(make_df(), {"nope": "standard"})


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="Unknown scaling method"):
        scale_columns(make_df(), {"age": "robust"})


def test_constant_column_does_not_crash():
    df = pd.DataFrame({"c": [7.0, 7.0, 7.0]})

    assert scale_columns(df, {"c": "standard"})["c"].tolist() == [0.0, 0.0, 0.0]
    assert scale_columns(df, {"c": "minmax"})["c"].tolist() == [0.0, 0.0, 0.0]


def test_scalers_learned_on_train_are_applied_to_test():
    train = pd.DataFrame({"x": [0.0, 10.0]})
    test = pd.DataFrame({"x": [20.0]})

    scalers = fit_scalers(train, {"x": "minmax"})

    assert apply_scalers(test, scalers).loc[0, "x"] == 2.0