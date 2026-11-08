"""Data preparation: overview of a dataset and column handling.

This module contains no user-interface code. The Streamlit pages call these
functions and display the result.
"""

from __future__ import annotations

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)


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

STRATEGIES = ("drop_rows", "mean", "median", "mode")


def available_strategies(df: pd.DataFrame, column: str) -> list[str]:
    """Return the missing-value strategies allowed for a column.

    Mean and median only make sense for numeric columns. Boolean, text and
    category columns can only use ``drop_rows`` or ``mode``.

    Raises:
        ValueError: if the column does not exist.
    """
    if column not in df.columns:
        raise ValueError(f"Unknown column '{column}'.")
    if is_numeric_dtype(df[column]) and not is_bool_dtype(df[column]):
        return list(STRATEGIES)
    return ["drop_rows", "mode"]


def _validate_config(df: pd.DataFrame, config: dict[str, str]) -> None:
    """Check that every column and strategy of ``config`` is valid."""
    for column, strategy in config.items():
        if column not in df.columns:
            raise ValueError(f"Unknown column '{column}'.")
        if strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}' for column '{column}'. "
                f"Choose from: {', '.join(STRATEGIES)}."
            )
        if strategy not in available_strategies(df, column):
            raise ValueError(
                f"Strategy '{strategy}' cannot be used on "
                f"non-numeric column '{column}'."
            )


def compute_fill_values(df: pd.DataFrame, config: dict[str, str]) -> dict:
    """Learn the replacement value of each column from ``df``.

    For training, call this on the TRAIN set only, so that no information
    from the test set leaks into the preprocessing.

    Args:
        df: the data to learn from.
        config: ``{column: strategy}``. ``drop_rows`` needs no value.

    Returns:
        ``{column: value}`` for the columns using mean, median or mode.

    Raises:
        ValueError: if the config is invalid or a column has no values.
    """
    _validate_config(df, config)
    fill_values = {}
    for column, strategy in config.items():
        if strategy == "drop_rows":
            continue
        series = df[column]
        if strategy == "mean":
            value = series.mean()
        elif strategy == "median":
            value = series.median()
        else:  # mode
            modes = series.mode()
            value = modes.iloc[0] if len(modes) else None
        if value is None or pd.isna(value):
            raise ValueError(
                f"Cannot compute the {strategy} of column '{column}': "
                "the column has no values."
            )
        fill_values[column] = value
    return fill_values


def handle_missing(
    df: pd.DataFrame,
    config: dict[str, str],
    fill_values: dict | None = None,
) -> pd.DataFrame:
    """Handle missing values column by column (US8).

    Args:
        df: the dataset. It is never modified: a copy is returned.
        config: ``{column: strategy}`` with a strategy among ``drop_rows``,
            ``mean``, ``median`` and ``mode``.
        fill_values: optional values learned earlier with
            :func:`compute_fill_values` (for example on the train set). If
            None, they are computed from ``df`` itself.

    Returns:
        A new DataFrame without missing values in the configured columns.

    Raises:
        ValueError: if the config is invalid.

    Note:
        ``drop_rows`` removes whole rows and learns nothing, so it can be
        applied before the train/test split.
    """
    _validate_config(df, config)
    result = df.copy()

    drop_columns = [c for c, s in config.items() if s == "drop_rows"]
    if drop_columns:
        result = result.dropna(subset=drop_columns)

    if fill_values is None:
        fill_values = compute_fill_values(result, config)
    for column, value in fill_values.items():
        result[column] = result[column].fillna(value)
    return result

MAX_ONEHOT_CATEGORIES = 50


def _validate_encoding_config(
    df: pd.DataFrame, config: dict
) -> tuple[list[str], dict[str, list]]:
    """Check an encoding config and return ``(onehot_columns, ordinal_orders)``.

    Raises:
        ValueError: for an unknown column or encoding type, a column used by
            two encodings, missing values, too many one-hot categories, or an
            ordinal order with duplicates or missing values.
    """
    unknown_keys = set(config) - {"onehot", "ordinal"}
    if unknown_keys:
        raise ValueError(
            f"Unknown encoding type(s): {sorted(unknown_keys)}. "
            "Use 'onehot' and/or 'ordinal'."
        )
    onehot = list(config.get("onehot", []))
    ordinal = dict(config.get("ordinal", {}))

    both = set(onehot) & set(ordinal)
    if both:
        raise ValueError(f"Column(s) {sorted(both)} cannot use two encodings.")

    for column in onehot + list(ordinal):
        if column not in df.columns:
            raise ValueError(f"Unknown column '{column}'.")
        if df[column].isna().any():
            raise ValueError(
                f"Column '{column}' has missing values: handle them before encoding."
            )

    for column in onehot:
        n_unique = df[column].nunique()
        if n_unique > MAX_ONEHOT_CATEGORIES:
            raise ValueError(
                f"Column '{column}' has {n_unique} distinct values: one-hot "
                f"encoding is limited to {MAX_ONEHOT_CATEGORIES}."
            )

    for column, order in ordinal.items():
        if len(set(order)) != len(order):
            raise ValueError(f"The order of column '{column}' has duplicates.")
        unseen = set(df[column].unique()) - set(order)
        if unseen:
            raise ValueError(
                f"Column '{column}' contains values missing from its order: "
                f"{sorted(map(str, unseen))}."
            )
    return onehot, ordinal


def fit_encoders(df: pd.DataFrame, config: dict) -> dict:
    """Learn the categories of each column to encode (US10).

    For training, call this on the TRAIN set only.

    Args:
        df: the data to learn from.
        config: ``{"onehot": [columns], "ordinal": {column: ordered_values}}``.

    Returns:
        A dictionary holding the fitted encoders, to give to
        :func:`apply_encoders`.

    Raises:
        ValueError: if the config is invalid (see ``_validate_encoding_config``).
    """
    onehot, ordinal = _validate_encoding_config(df, config)
    encoders = {
        "onehot_columns": onehot,
        "ordinal_columns": list(ordinal),
        "onehot": None,
        "ordinal": None,
    }
    if onehot:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=int)
        encoders["onehot"] = encoder.fit(df[onehot])
    if ordinal:
        encoder = OrdinalEncoder(
            categories=[ordinal[column] for column in ordinal],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=int,
        )
        encoders["ordinal"] = encoder.fit(df[list(ordinal)])
    return encoders


def apply_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply encoders learned with :func:`fit_encoders`.

    One-hot columns are replaced by one 0/1 column per category (named
    ``column_category``). Ordinal columns keep their name and receive
    integers. A category never seen during fitting gives zeros in every
    one-hot column and ``-1`` in an ordinal column.

    Args:
        df: the data to encode. It is never modified: a copy is returned.
        encoders: the result of :func:`fit_encoders`.

    Raises:
        ValueError: if a column is missing or contains missing values.
    """
    result = df.copy()
    for kind in ("onehot", "ordinal"):
        for column in encoders[f"{kind}_columns"]:
            if column not in df.columns:
                raise ValueError(f"Unknown column '{column}'.")
            if df[column].isna().any():
                raise ValueError(
                    f"Column '{column}' has missing values: "
                    "handle them before encoding."
                )

    if encoders["onehot"] is not None:
        columns = encoders["onehot_columns"]
        values = encoders["onehot"].transform(df[columns])
        new = pd.DataFrame(
            values,
            columns=encoders["onehot"].get_feature_names_out(columns),
            index=df.index,
        )
        result = pd.concat([result.drop(columns=columns), new], axis=1)

    if encoders["ordinal"] is not None:
        columns = encoders["ordinal_columns"]
        result[columns] = encoders["ordinal"].transform(df[columns])
    return result


def encode_columns(
    df: pd.DataFrame, config: dict, encoders: dict | None = None
) -> pd.DataFrame:
    """Encode categorical columns in one call.

    Args:
        df: the dataset (never modified).
        config: see :func:`fit_encoders`.
        encoders: optional encoders learned earlier (for example on the train
            set). If None, they are learned from ``df`` itself.

    Returns:
        A new, encoded DataFrame.
    """
    if encoders is None:
        encoders = fit_encoders(df, config)
    return apply_encoders(df, encoders)

SCALING_METHODS = ("standard", "minmax")


def _validate_scaling_config(df: pd.DataFrame, config: dict[str, str]) -> None:
    """Check that every column and method of ``config`` is valid.

    Raises:
        ValueError: for an unknown column or method, a non-numeric (or
            boolean) column, or a column with missing values.
    """
    for column, method in config.items():
        if column not in df.columns:
            raise ValueError(f"Unknown column '{column}'.")
        if method not in SCALING_METHODS:
            raise ValueError(
                f"Unknown scaling method '{method}' for column '{column}'. "
                f"Choose from: {', '.join(SCALING_METHODS)}."
            )
        if not is_numeric_dtype(df[column]) or is_bool_dtype(df[column]):
            raise ValueError(
                f"Column '{column}' is not numeric: it cannot be scaled."
            )
        if df[column].isna().any():
            raise ValueError(
                f"Column '{column}' has missing values: handle them before scaling."
            )


def fit_scalers(df: pd.DataFrame, config: dict[str, str]) -> dict:
    """Learn the scaling statistics of each column (US11).

    For training, call this on the TRAIN set only.

    Args:
        df: the data to learn from.
        config: ``{column: method}`` with a method among ``standard``
            (mean 0, standard deviation 1) and ``minmax`` (range 0 to 1).

    Returns:
        A dictionary holding the fitted scalers, to give to
        :func:`apply_scalers`.

    Raises:
        ValueError: if the config is invalid (see ``_validate_scaling_config``).
    """
    _validate_scaling_config(df, config)
    scalers = {"columns": {}, "standard": None, "minmax": None}
    classes = {"standard": StandardScaler, "minmax": MinMaxScaler}
    for method in SCALING_METHODS:
        columns = [c for c, m in config.items() if m == method]
        scalers["columns"][method] = columns
        if columns:
            scalers[method] = classes[method]().fit(df[columns])
    return scalers


def apply_scalers(df: pd.DataFrame, scalers: dict) -> pd.DataFrame:
    """Apply scalers learned with :func:`fit_scalers`.

    Args:
        df: the data to scale. It is never modified: a copy is returned.
        scalers: the result of :func:`fit_scalers`.

    Returns:
        A new DataFrame where the configured columns are scaled.

    Note:
        With ``minmax``, a value outside the range seen during fitting gives
        a result below 0 or above 1. This is expected.

    Raises:
        ValueError: if a column is missing or contains missing values.
    """
    result = df.copy()
    for method in SCALING_METHODS:
        columns = scalers["columns"][method]
        if not columns:
            continue
        for column in columns:
            if column not in df.columns:
                raise ValueError(f"Unknown column '{column}'.")
            if df[column].isna().any():
                raise ValueError(
                    f"Column '{column}' has missing values: "
                    "handle them before scaling."
                )
        result[columns] = scalers[method].transform(df[columns])
    return result


def scale_columns(
    df: pd.DataFrame, config: dict[str, str], scalers: dict | None = None
) -> pd.DataFrame:
    """Scale numeric columns in one call.

    Args:
        df: the dataset (never modified).
        config: see :func:`fit_scalers`.
        scalers: optional scalers learned earlier (for example on the train
            set). If None, they are learned from ``df`` itself.

    Returns:
        A new DataFrame with the scaled columns.
    """
    if scalers is None:
        scalers = fit_scalers(df, config)
    return apply_scalers(df, scalers)


TASKS = ("regression", "classification", "clustering")
MAX_NUMERIC_CLASSES = 10
MAX_TEXT_CLASSES = 50


def detect_task(
    df: pd.DataFrame,
    target: str | None = None,
    max_classes: int = MAX_NUMERIC_CLASSES,
) -> str:
    """Suggest the kind of machine learning task for a target column.

    The result is only a suggestion: the interface should let the user
    correct it.

    Rules:
        - no target: ``"clustering"``;
        - text or boolean target: ``"classification"``;
        - numeric target made of integers (or integer-valued decimals) with
          at most ``max_classes`` distinct values: ``"classification"``;
        - any other numeric target: ``"regression"``.

    Args:
        df: the dataset.
        target: name of the target column, or None when there is none.
        max_classes: largest number of distinct integer values still
            treated as classes.

    Returns:
        One of ``"regression"``, ``"classification"``, ``"clustering"``.

    Raises:
        ValueError: if the column does not exist, has no values or a single
            value, or is a text column with too many distinct values (it
            looks like an identifier).

    Note:
        Missing values in the target are ignored for the decision.
    """
    if target is None:
        return "clustering"
    if target not in df.columns:
        raise ValueError(f"Unknown column '{target}'.")

    series = df[target].dropna()
    if series.empty:
        raise ValueError(f"Column '{target}' has no values.")
    n_unique = series.nunique()
    if n_unique < 2:
        raise ValueError(
            f"Column '{target}' has a single value: there is nothing to predict."
        )

    if is_bool_dtype(series) or not is_numeric_dtype(series):
        if n_unique > MAX_TEXT_CLASSES:
            raise ValueError(
                f"Column '{target}' has {n_unique} distinct values: it looks "
                "like an identifier, not a target to predict."
            )
        return "classification"

    is_integer_valued = bool((series % 1 == 0).all())
    if is_integer_valued and n_unique <= max_classes:
        return "classification"
    return "regression"