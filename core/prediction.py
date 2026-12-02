"""Predict on new data with a saved model (US37).

This module contains no user-interface code. It takes the result of
``core.model_io.load_model`` (a dictionary with the fitted ``Pipeline`` and
its metadata) and a table of NEW rows, and returns the table with the
predictions added.

The pipeline already contains the preprocessing learned on the training data
(imputers, encoders, scalers), so the new rows are prepared exactly like the
training rows: nothing is learned from the new data.

Typical use::

    bundle = load_model(uploaded_file)
    out = predict_new(bundle, new_data)
    out["result"]          # the new data + a "prediction" column
"""

from __future__ import annotations

import pandas as pd


def _unique_name(name: str, existing) -> str:
    """Return ``name``, or ``name_2``, ``name_3``... if it is already used."""
    if name not in existing:
        return name
    number = 2
    while f"{name}_{number}" in existing:
        number += 1
    return f"{name}_{number}"


def _check_bundle(bundle) -> None:
    """Raise ValueError unless ``bundle`` looks like the result of load_model."""
    if not (isinstance(bundle, dict) and {"model", "metadata"} <= bundle.keys()):
        raise ValueError("Give the result of load_model: a model and its metadata.")
    if not hasattr(bundle["model"], "predict"):
        raise ValueError("This model cannot make predictions.")


def expected_features(bundle: dict) -> list[str] | None:
    """Return the column names the model needs, or None if they are unknown.

    They are known when the model was fitted on a table with column names.
    """
    _check_bundle(bundle)
    features = bundle["metadata"].get("features")
    return list(features) if features else None


def predict_new(bundle: dict, df: pd.DataFrame, column_name: str = "prediction") -> dict:
    """Predict the new rows of ``df`` with a loaded model.

    Args:
        bundle: the result of ``core.model_io.load_model``.
        df: the new data. It must contain every column the model was trained
            on; other columns are kept in the result but not used. The target
            column is NOT needed.
        column_name: name of the prediction column. If it is already taken,
            ``_2``, ``_3``... is added.

    Returns:
        A dictionary with:

        - ``result``: a copy of ``df`` (same index) with the prediction column
          and, for a classifier that gives probabilities, one
          ``probability_<class>`` column per class;
        - ``prediction_column``: the name given to the prediction column;
        - ``used_features``: the columns the model used;
        - ``ignored_columns``: the columns of ``df`` the model did not need.

    Raises:
        ValueError: if ``bundle`` is not a loaded model, ``df`` is empty, a
            needed column is missing, or the values cannot be used by the
            model (for example text in a numeric column).
    """
    _check_bundle(bundle)
    model = bundle["model"]
    if len(df) == 0:
        raise ValueError("The new dataset is empty.")

    features = expected_features(bundle)
    if features is None:  # fitted without column names: pass plain values
        X, used, ignored = df.to_numpy(), list(df.columns), []
    else:
        missing = [column for column in features if column not in df.columns]
        if missing:
            raise ValueError(
                f"The new data lack {len(missing)} column(s) the model needs: {missing}."
            )
        X = df[features]  # also puts the columns in the training order
        used = features
        ignored = [column for column in df.columns if column not in features]

    try:
        predicted = model.predict(X)
        probabilities = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    except (ValueError, TypeError) as error:
        raise ValueError(f"The model could not predict with these data: {error}") from error

    result = df.copy()
    prediction_column = _unique_name(column_name, result.columns)
    result[prediction_column] = predicted
    classes = getattr(model, "classes_", None)
    if probabilities is not None and classes is not None:
        for label, values in zip(classes, probabilities.T):
            result[_unique_name(f"probability_{label}", result.columns)] = values

    return {
        "result": result,
        "prediction_column": prediction_column,
        "used_features": used,
        "ignored_columns": ignored,
    }