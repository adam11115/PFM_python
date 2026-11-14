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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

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



_IMPUTER_STRATEGIES = {"mean": "mean", "median": "median", "mode": "most_frequent"}


def _is_numeric_feature(series: pd.Series) -> bool:
    """Return True for numeric columns (booleans are not counted)."""
    return is_numeric_dtype(series) and not is_bool_dtype(series)


def _validate_preprocessor_config(
    X: pd.DataFrame,
    missing: dict[str, str],
    onehot: list[str],
    ordinal: dict[str, list],
    scaling: dict[str, str],
) -> None:
    """Check the configs given to :func:`build_preprocessor`.

    Only column names and dtypes are read, never the values.

    Raises:
        ValueError: for an unknown column, strategy or method, ``drop_rows``,
            a numeric strategy on a text column, a column using two
            encodings, an order with duplicates, scaling of a one-hot or text
            column, or a text column left without encoding.
    """
    columns = set(X.columns)

    for name, used in (
        ("missing", missing),
        ("encoding (one-hot)", onehot),
        ("encoding (ordinal)", ordinal),
        ("scaling", scaling),
    ):
        for column in used:
            if column not in columns:
                raise ValueError(f"Unknown column '{column}' in {name} config.")

    for column, strategy in missing.items():
        if strategy == "drop_rows":
            raise ValueError(
                f"Column '{column}': 'drop_rows' removes rows, which a "
                "preprocessor cannot do. Apply handle_missing with drop_rows "
                "BEFORE the train/test split."
            )
        if strategy not in _IMPUTER_STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}' for column '{column}'. "
                f"Choose from: {', '.join(_IMPUTER_STRATEGIES)}."
            )
        if strategy in ("mean", "median") and not _is_numeric_feature(X[column]):
            raise ValueError(
                f"Strategy '{strategy}' cannot be used on non-numeric "
                f"column '{column}'."
            )

    both = set(onehot) & set(ordinal)
    if both:
        raise ValueError(f"Column(s) {sorted(both)} cannot use two encodings.")
    for column, order in ordinal.items():
        if len(set(order)) != len(order):
            raise ValueError(f"The order of column '{column}' has duplicates.")

    for column, method in scaling.items():
        if method not in SCALING_METHODS:
            raise ValueError(
                f"Unknown scaling method '{method}' for column '{column}'. "
                f"Choose from: {', '.join(SCALING_METHODS)}."
            )
        if column in onehot:
            raise ValueError(
                f"Column '{column}' is one-hot encoded: its 0/1 columns "
                "should not be scaled."
            )
        if column not in ordinal and not _is_numeric_feature(X[column]):
            raise ValueError(
                f"Column '{column}' is not numeric: it cannot be scaled."
            )

    for column in X.columns:
        is_text = not _is_numeric_feature(X[column]) and not is_bool_dtype(X[column])
        if is_text and column not in onehot and column not in ordinal:
            raise ValueError(
                f"Column '{column}' is not numeric: choose an encoding "
                "(one-hot or ordinal) or remove it from the features."
            )


def build_preprocessor(
    X: pd.DataFrame,
    missing: dict[str, str] | None = None,
    encoding: dict | None = None,
    scaling: dict[str, str] | None = None,
) -> ColumnTransformer:
    """Build a scikit-learn preprocessor from the user's choices.

    The result can be used in a ``Pipeline`` with a model, in
    ``cross_val_score`` or in ``GridSearchCV``. Everything is learned from
    the data given to ``fit`` only, so there is no data leakage.

    For each column, the steps are applied in this order: missing values,
    encoding, scaling. Columns not mentioned are kept as they are. The output
    is a DataFrame with clean column names (``city_Rabat``, ``age``...), in
    the order in which the columns first appear in ``X``.

    Args:
        X: the input columns (WITHOUT the target). Only column names and
            dtypes are read, never the values.
        missing: ``{column: strategy}`` with ``mean``, ``median`` or ``mode``.
            ``drop_rows`` is refused: apply :func:`handle_missing` with it
            before the train/test split.
        encoding: ``{"onehot": [columns], "ordinal": {column: ordered_values}}``.
        scaling: ``{column: method}`` with ``standard`` or ``minmax``. An
            ordinal column can be scaled; a one-hot column cannot.

    Returns:
        An unfitted ``ColumnTransformer``.

    Raises:
        ValueError: if a config is invalid (see ``_validate_preprocessor_config``).

    Note:
        A category never seen during ``fit`` gives zeros in every one-hot
        column and ``-1`` in an ordinal column.
    """
    missing = dict(missing or {})
    encoding = dict(encoding or {})
    scaling = dict(scaling or {})

    unknown_keys = set(encoding) - {"onehot", "ordinal"}
    if unknown_keys:
        raise ValueError(
            f"Unknown encoding type(s): {sorted(unknown_keys)}. "
            "Use 'onehot' and/or 'ordinal'."
        )
    onehot = list(encoding.get("onehot", []))
    ordinal = {c: list(o) for c, o in dict(encoding.get("ordinal", {})).items()}

    _validate_preprocessor_config(X, missing, onehot, ordinal, scaling)

    # Columns that need exactly the same steps are processed together.
    groups: dict[tuple, list[str]] = {}
    for column in X.columns:
        impute = missing.get(column)
        if column in onehot:
            encode = ("onehot",)
        elif column in ordinal:
            encode = ("ordinal", tuple(ordinal[column]))
        else:
            encode = None
        scale = scaling.get(column)
        if impute is None and encode is None and scale is None:
            continue
        groups.setdefault((impute, encode, scale), []).append(column)

    scaler_classes = {"standard": StandardScaler, "minmax": MinMaxScaler}
    transformers = []
    for index, ((impute, encode, scale), columns) in enumerate(groups.items()):
        steps = []
        if impute is not None:
            steps.append(
                ("impute", SimpleImputer(strategy=_IMPUTER_STRATEGIES[impute]))
            )
        if encode is not None and encode[0] == "onehot":
            steps.append(
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore", sparse_output=False, dtype=int
                    ),
                )
            )
        elif encode is not None:
            steps.append(
                (
                    "encode",
                    OrdinalEncoder(
                        categories=[list(encode[1])] * len(columns),
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        dtype=int,
                    ),
                )
            )
        if scale is not None:
            steps.append(("scale", scaler_classes[scale]()))
        transformers.append((f"group{index}", Pipeline(steps), columns))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")

OUTLIER_METHODS = ("iqr", "zscore")
OUTLIER_ACTIONS = ("remove", "clip")
DEFAULT_OUTLIER_THRESHOLDS = {"iqr": 1.5, "zscore": 3.0}


def remove_duplicates(
    df: pd.DataFrame, subset: list[str] | None = None
) -> pd.DataFrame:
    """Remove duplicated rows, keeping the first one (US9).

    Args:
        df: the dataset. It is never modified: a new DataFrame is returned.
        subset: optional columns to compare. By default, all the columns.

    Returns:
        A DataFrame without duplicates. The original index is kept.

    Raises:
        ValueError: if ``subset`` is empty or contains an unknown column.

    Note:
        Do this BEFORE the train/test split.
    """
    if subset is not None:
        subset = list(subset)
        if not subset:
            raise ValueError("The list of columns to compare is empty.")
        for column in subset:
            if column not in df.columns:
                raise ValueError(f"Unknown column '{column}'.")
    return df.drop_duplicates(subset=subset, keep="first")


def compute_outlier_bounds(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "iqr",
    threshold: float | None = None,
) -> dict[str, tuple[float, float]]:
    """Learn the limits beyond which a value is an outlier (US9).

    For training with ``clip``, call this on the TRAIN set only.

    Args:
        df: the data to learn from.
        columns: the numeric columns to check.
        method: ``"iqr"`` (``[Q1 - k*IQR, Q3 + k*IQR]``) or ``"zscore"``
            (``[mean - k*std, mean + k*std]``).
        threshold: the factor ``k``. Default: 1.5 for ``iqr``, 3 for
            ``zscore``.

    Returns:
        ``{column: (lower_limit, upper_limit)}``. Missing values are ignored.

    Raises:
        ValueError: for an unknown method or column, a threshold that is not
            positive, or a column that is not numeric or has no values.
    """
    if method not in OUTLIER_METHODS:
        raise ValueError(
            f"Unknown method '{method}'. Choose from: {', '.join(OUTLIER_METHODS)}."
        )
    if threshold is None:
        threshold = DEFAULT_OUTLIER_THRESHOLDS[method]
    if threshold <= 0:
        raise ValueError("The threshold must be positive.")

    bounds = {}
    for column in columns:
        if column not in df.columns:
            raise ValueError(f"Unknown column '{column}'.")
        series = df[column]
        if not is_numeric_dtype(series) or is_bool_dtype(series):
            raise ValueError(
                f"Column '{column}' is not numeric: outliers cannot be computed."
            )
        values = series.dropna()
        if values.empty:
            raise ValueError(f"Column '{column}' has no values.")

        if method == "iqr":
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            spread = q3 - q1
            low, high = q1 - threshold * spread, q3 + threshold * spread
        else:  # zscore
            mean, std = values.mean(), values.std(ddof=0)
            low, high = mean - threshold * std, mean + threshold * std
        bounds[column] = (float(low), float(high))
    return bounds


def outlier_mask(
    df: pd.DataFrame, bounds: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """Flag the outliers: True where a value is outside its limits.

    Missing values are never flagged.

    Raises:
        ValueError: if a column of ``bounds`` is not in ``df``.
    """
    mask = pd.DataFrame(index=df.index)
    for column, (low, high) in bounds.items():
        if column not in df.columns:
            raise ValueError(f"Unknown column '{column}'.")
        mask[column] = (df[column] < low) | (df[column] > high)
    return mask


def outlier_report(
    df: pd.DataFrame, bounds: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """Count the outliers of each column, ready to display.

    Returns:
        A DataFrame with one row per column and the columns ``column``,
        ``lower``, ``upper``, ``n_outliers`` and ``pct_outliers``.
    """
    counts = outlier_mask(df, bounds).sum()
    n_rows = len(df)
    return pd.DataFrame(
        {
            "column": list(bounds),
            "lower": [low for low, _ in bounds.values()],
            "upper": [high for _, high in bounds.values()],
            "n_outliers": [int(counts[c]) for c in bounds],
            "pct_outliers": [
                round(counts[c] / n_rows * 100, 2) if n_rows else 0.0
                for c in bounds
            ],
        }
    )


def handle_outliers(
    df: pd.DataFrame,
    bounds: dict[str, tuple[float, float]],
    action: str = "remove",
) -> pd.DataFrame:
    """Remove or cap the outliers (US9).

    Args:
        df: the dataset. It is never modified: a copy is returned.
        bounds: the limits learned with :func:`compute_outlier_bounds`.
        action: ``"remove"`` drops every row having an outlier in one of the
            columns; ``"clip"`` replaces each outlier by the nearest limit and
            keeps all the rows.

    Returns:
        A new DataFrame. With ``remove``, the original index is kept.

    Raises:
        ValueError: for an unknown action or a column missing from ``df``.

    Note:
        ``remove`` deletes rows, so do it BEFORE the train/test split. For
        training, prefer ``clip`` with limits learned on the train set.
    """
    if action not in OUTLIER_ACTIONS:
        raise ValueError(
            f"Unknown action '{action}'. Choose from: {', '.join(OUTLIER_ACTIONS)}."
        )
    result = df.copy()
    if not bounds:
        return result

    if action == "remove":
        outlier_rows = outlier_mask(df, bounds).any(axis=1)
        return result[~outlier_rows]

    for column, (low, high) in bounds.items():
        if column not in df.columns:
            raise ValueError(f"Unknown column '{column}'.")
        result[column] = result[column].clip(lower=low, upper=high)
    return result




#US12 target/feature selection and split

def split_dataset(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate a dataset into training and testing sets.

    Returns:
        X_train, X_test, y_train, y_test
    """
    if df.empty:
        raise ValueError("The dataset is empty.")

    if target not in df.columns:
        raise ValueError(f"Unknown target column: {target}")

    if not features:
        raise ValueError("Select at least one feature.")

    if target in features:
        raise ValueError("The target cannot also be a feature.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate features are not allowed.")

    unknown_features = [col for col in features if col not in df.columns]
    if unknown_features:
        raise ValueError(f"Unknown features: {unknown_features}")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    X = df[features].copy()
    y = df[target].copy()

    if y.isna().any():
        raise ValueError("The target contains missing values. Handle them first.")

    stratify_values = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )
    return X_train, X_test, y_train, y_test
