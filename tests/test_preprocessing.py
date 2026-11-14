"""Unit tests for core/preprocessing.py."""

import pandas as pd
import pytest

from core.preprocessing import split_columns, summarize
from core.preprocessing import split_dataset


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


#Tests pour US12 target/feature selection and split

def test_split_dataset_shapes():
    """Check the 80/20 split and the dimensions of the returned data."""
    df = pd.DataFrame({
        "age": range(100),
        "salary": range(1000, 1100),
        "purchased": [0, 1] * 50,
    })

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        target="purchased",
        features=["age", "salary"],
        test_size=0.2,
    )

    assert X_train.shape == (80, 2)
    assert X_test.shape == (20, 2)
    assert len(y_train) == 80
    assert len(y_test) == 20

    assert list(X_train.columns) == ["age", "salary"]
    assert "purchased" not in X_train.columns


def test_split_dataset_stratification():
    """Check that stratification preserves class proportions."""
    df = pd.DataFrame({
        "feature": range(100),
        "target": [0] * 80 + [1] * 20,
    })

    X_train, X_test, y_train, y_test = split_dataset(
        df,
        target="target",
        features=["feature"],
        test_size=0.2,
        stratify=True,
    )

    assert y_train.value_counts(normalize=True)[0] == pytest.approx(0.8)
    assert y_test.value_counts(normalize=True)[0] == pytest.approx(0.8)


def test_split_dataset_unknown_target():
    df = pd.DataFrame({"age": [20, 30, 40]})

    with pytest.raises(ValueError, match="Unknown target"):
        split_dataset(df, "unknown", ["age"])


def test_split_dataset_empty_features():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "target": [0, 1, 0],
    })

    with pytest.raises(ValueError, match="at least one feature"):
        split_dataset(df, "target", [])


def test_split_dataset_target_in_features():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "target": [0, 1, 0],
    })

    with pytest.raises(ValueError, match="cannot also be a feature"):
        split_dataset(df, "target", ["age", "target"])


def test_split_dataset_unknown_feature():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "target": [0, 1, 0],
    })

    with pytest.raises(ValueError, match="Unknown features"):
        split_dataset(df, "target", ["unknown"])


def test_split_dataset_empty_dataframe():
    df = pd.DataFrame(columns=["age", "target"])

    with pytest.raises(ValueError, match="dataset is empty"):
        split_dataset(df, "target", ["age"])
