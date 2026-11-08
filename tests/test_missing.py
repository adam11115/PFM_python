"""Unit tests for the missing-value functions in core/preprocessing.py."""

import pandas as pd
import pytest

from core.preprocessing import (
    available_strategies,
    compute_fill_values,
    handle_missing,
)


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20.0, 30.0, None, 40.0],
            "ville": ["Tanger", None, "Tanger", "Rabat"],
            "score": [1.0, None, None, 4.0],
        }
    )


def test_available_strategies_numeric():
    assert available_strategies(make_df(), "age") == [
        "drop_rows",
        "mean",
        "median",
        "mode",
    ]


def test_available_strategies_text():
    assert available_strategies(make_df(), "ville") == ["drop_rows", "mode"]


def test_available_strategies_unknown_column():
    with pytest.raises(ValueError):
        available_strategies(make_df(), "nope")


def test_mean_median_mode():
    df = make_df()

    out = handle_missing(df, {"age": "mean", "ville": "mode"})
    assert out.loc[2, "age"] == 30.0
    assert out.loc[1, "ville"] == "Tanger"
    assert out["age"].isna().sum() == 0
    assert out["ville"].isna().sum() == 0

    out_median = handle_missing(df, {"age": "median"})
    assert out_median.loc[2, "age"] == 30.0


def test_drop_rows():
    out = handle_missing(make_df(), {"score": "drop_rows"})

    assert len(out) == 2
    assert out["score"].isna().sum() == 0


def test_original_is_not_modified():
    df = make_df()
    handle_missing(df, {"age": "mean"})

    assert df["age"].isna().sum() == 1


def test_mean_on_text_column_raises():
    with pytest.raises(ValueError, match="non-numeric"):
        handle_missing(make_df(), {"ville": "mean"})


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="Unknown strategy"):
        handle_missing(make_df(), {"age": "magic"})


def test_all_missing_column_raises():
    df = pd.DataFrame({"a": [None, None], "b": [1, 2]})

    with pytest.raises(ValueError):
        handle_missing(df, {"a": "mode"})


def test_fill_values_learned_on_train_are_applied_to_test():
    train = pd.DataFrame({"age": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"age": [None, 1000.0]})

    fill = compute_fill_values(train, {"age": "mean"})
    out = handle_missing(test, {"age": "mean"}, fill_values=fill)

    assert fill == {"age": 20.0}
    assert out.loc[0, "age"] == 20.0