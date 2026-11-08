"""Unit tests for core/preprocessing.py."""

import pandas as pd

from core.preprocessing import split_columns, summarize


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nom": ["Sara", "Ali", "Ali", None],
            "age": [23, 31, 31, None],
            "ok": [True, False, False, True],
        }
    )


def test_summarize_basic_counts():
    result = summarize(make_df())

    assert result["n_rows"] == 4
    assert result["n_cols"] == 3
    assert result["n_duplicates"] == 1
    assert result["total_missing"] == 2


def test_summarize_missing_per_column():
    columns = summarize(make_df())["columns"].set_index("column")

    assert columns.loc["age", "n_missing"] == 1
    assert columns.loc["age", "pct_missing"] == 25.0
    assert columns.loc["ok", "n_missing"] == 0


def test_summarize_column_types():
    result = summarize(make_df())

    assert result["numeric_columns"] == ["age"]
    assert result["categorical_columns"] == ["nom", "ok"]


def test_summarize_numeric_stats():
    stats = summarize(make_df())["numeric_stats"]

    assert stats.loc["max", "age"] == 31


def test_summarize_without_numeric_columns():
    df = pd.DataFrame({"a": ["x", "y"], "b": ["u", "v"]})

    assert summarize(df)["numeric_stats"] is None


def test_split_columns_excludes_target():
    numeric, categorical = split_columns(make_df(), target="age")

    assert numeric == []
    assert categorical == ["nom", "ok"]


def test_split_columns_without_target():
    numeric, categorical = split_columns(make_df())

    assert numeric == ["age"]
    assert categorical == ["nom", "ok"]