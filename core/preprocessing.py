"""Data preparation: overview of a dataset and column handling.

This module contains no user-interface code. The Streamlit pages call these
functions and display the result.
"""

from __future__ import annotations

import pandas as pd


def split_columns(
    df: pd.DataFrame, target: str | None = None
) -> tuple[list[str], list[str]]:
    """Split the columns into numeric and categorical ones.

    Args:
        df: the dataset.
        target: optional name of the target column. It is excluded from
            both lists because it is not an input feature.

    Returns:
        A tuple ``(numeric_columns, categorical_columns)``.
        Text, category and boolean columns are counted as categorical.
    """
    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in df.columns if column not in numeric]

    if target is not None:
        numeric = [column for column in numeric if column != target]
        categorical = [column for column in categorical if column != target]
    return numeric, categorical


def summarize(df: pd.DataFrame) -> dict:
    """Build an overview of a dataset (US5).

    Args:
        df: the dataset.

    Returns:
        A dictionary with the keys ``n_rows``, ``n_cols``, ``n_duplicates``,
        ``total_missing``, ``columns`` (a DataFrame with one row per column:
        dtype, missing count, missing percentage, unique values),
        ``numeric_columns``, ``categorical_columns`` and ``numeric_stats``
        (the result of ``describe()``, or None if there is no numeric column).
    """
    numeric, categorical = split_columns(df)
    missing = df.isna().sum()
    n_rows = len(df)

    columns = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
            "n_missing": missing.values,
            "pct_missing": (missing.values / n_rows * 100).round(2)
            if n_rows
            else 0.0,
            "n_unique": [df[column].nunique() for column in df.columns],
        }
    )

    return {
        "n_rows": n_rows,
        "n_cols": df.shape[1],
        "n_duplicates": int(df.duplicated().sum()),
        "total_missing": int(missing.sum()),
        "columns": columns,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "numeric_stats": df[numeric].describe() if numeric else None,
    }