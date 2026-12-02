"""Save and load trained models (US35).

This module contains no user-interface code. A saved file holds the whole
trained ``Pipeline`` (preprocessing AND model), so it can predict on new data
without any retraining (US37), together with a few facts about it.

WARNING: a ``.joblib`` file is a pickle file. Loading one can run arbitrary
code, so only load files that you created or that come from someone you trust.

Typical use::

    info = save_model(pipe, "knn.joblib", {"task": "classification"})
    data = model_to_bytes(pipe)             # for a download button
    loaded = load_model("knn.joblib")       # {"model": ..., "metadata": ...}
"""

from __future__ import annotations

import io
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

FORMAT_VERSION = 1
MODEL_EXTENSION = ".joblib"


def _check_extension(name: str) -> None:
    """Raise ValueError unless ``name`` ends with ``.joblib``."""
    if Path(name).suffix.lower() != MODEL_EXTENSION:
        raise ValueError(
            f"Model files must end with {MODEL_EXTENSION}, got '{Path(name).name}'."
        )


def build_metadata(model, metadata: dict | None = None) -> dict:
    """Describe a fitted model: automatic facts plus the caller's own entries.

    Automatic entries: ``features`` (the column names the model was fitted on,
    or None), ``created`` (UTC date and time), ``sklearn_version`` and
    ``pandas_version``. Entries given in ``metadata`` (for example ``task``,
    ``algorithm``, ``target``, ``metrics``) are added, and win on a clash.

    Raises:
        ValueError: if ``metadata`` is not a dictionary, or the model is not a
            fitted scikit-learn model.
    """
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("metadata must be a dictionary.")
    try:
        check_is_fitted(model)
    except NotFittedError:
        raise ValueError("The model is not fitted: train it before saving it.") from None
    except TypeError:
        raise ValueError("Only scikit-learn models can be saved.") from None

    features = getattr(model, "feature_names_in_", None)
    automatic = {
        "features": list(features) if features is not None else None,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
    }
    return {**automatic, **(metadata or {})}


def save_model(model, destination, metadata: dict | None = None) -> dict:
    """Save a fitted model and its metadata to a ``.joblib`` file.

    Args:
        model: a fitted scikit-learn model, usually a ``Pipeline``.
        destination: a path ending with ``.joblib``, or a writable binary
            file object.
        metadata: extra entries to store (see :func:`build_metadata`).

    Returns:
        The metadata that was stored.

    Raises:
        ValueError: for a path that does not end with ``.joblib``, a model that
            is not fitted, or invalid metadata.
    """
    if isinstance(destination, (str, os.PathLike)):
        _check_extension(str(destination))
    info = build_metadata(model, metadata)
    bundle = {"format_version": FORMAT_VERSION, "model": model, "metadata": info}
    joblib.dump(bundle, destination)
    return info


def model_to_bytes(model, metadata: dict | None = None) -> bytes:
    """Return the content of the model file as bytes (for a download button)."""
    buffer = io.BytesIO()
    save_model(model, buffer, metadata)
    return buffer.getvalue()


def _metadata_of_bare_model(model) -> dict:
    """Build the little metadata we can know about a model saved without any.

    Only the expected columns can be known (when the model was fitted on a
    table with column names): there is no task, algorithm or library version.

    Raises:
        ValueError: if the object is not a fitted scikit-learn model.
    """
    try:
        check_is_fitted(model)
    except NotFittedError:
        raise ValueError("The model in this file is not fitted.") from None
    except TypeError:
        raise ValueError("This file was not saved by this application.") from None
    features = getattr(model, "feature_names_in_", None)
    return {"features": list(features) if features is not None else None}


def load_model(source) -> dict:
    """Load a model saved with :func:`save_model`.

    A bare fitted model, saved with ``joblib.dump`` and no metadata (as the
    Export page does), is accepted too: its metadata then only holds the
    expected columns.

    Only load files you created or trust (see the warning at the top).

    Args:
        source: a path, or a binary file object (for example a Streamlit
            uploaded file). A name, when there is one, must end with
            ``.joblib``.

    Returns:
        ``{"model": the fitted model, "metadata": a dictionary}``.

    Raises:
        ValueError: if the name does not end with ``.joblib``, the file is
            missing, unreadable or not saved by this application, or was saved
            by a newer version of the application.
    """
    name = getattr(source, "name", None)
    if name is None and isinstance(source, (str, os.PathLike)):
        name = str(source)
    if name is not None:
        _check_extension(name)

    try:
        bundle = joblib.load(source)
    except FileNotFoundError:
        raise ValueError(f"File not found: '{name}'.") from None
    except Exception as error:  # corrupted file, incompatible library versions...
        raise ValueError(
            f"The file could not be read as a model ({type(error).__name__}: {error})."
        ) from error

    if (
        isinstance(bundle, dict)
        and {"format_version", "model", "metadata"} <= bundle.keys()
        and isinstance(bundle["format_version"], int)
    ):
        if bundle["format_version"] > FORMAT_VERSION:
            raise ValueError(
                "This model was saved by a newer version of the application."
            )
        return {"model": bundle["model"], "metadata": bundle["metadata"]}

    if hasattr(bundle, "predict"):  # a bare model, for example from the Export page
        return {"model": bundle, "metadata": _metadata_of_bare_model(bundle)}
    raise ValueError("This file was not saved by this application.")


def compatibility_warnings(metadata: dict) -> list[str]:
    """List the differences between the saving and the current environment.

    A model saved with another version of scikit-learn or pandas can give
    different results, or fail to load. An empty list means no difference.
    """
    checks = (
        ("scikit-learn", "sklearn_version", sklearn.__version__),
        ("pandas", "pandas_version", pd.__version__),
    )
    messages = []
    for label, key, current in checks:
        saved = metadata.get(key)
        if saved and saved != current:
            messages.append(
                f"Saved with {label} {saved}, but {label} {current} is installed: "
                "results may differ or loading may fail."
            )
    return messages