"""Clustering (US22): K-Means and the elbow method.

This module contains no user-interface code. It follows the conventions of
core/models.py: hyperparameters described as data (the UI builds its form
from them), and preprocessing wrapped in a ``Pipeline``.

There is no target column and no train/test split in clustering: the
algorithm looks for groups in the data it is given.

Typical use::

    pipe = build_kmeans_pipeline(X, {"n_clusters": 3})
    result = fit_clusters(pipe, X)
    curve = elbow_curve(X, range(1, 9))
"""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from core.models import RANDOM_STATE, default_preprocessor
# Above this number of rows, the silhouette is computed on a random sample
# (it compares every row with every other row, so it is slow on big data).
MAX_SILHOUETTE_ROWS = 5000

# Same format as HYPERPARAMS in core/models.py.
KMEANS_HYPERPARAMS = {
    "n_clusters": {
        "type": "int", "min": 2, "max": 20, "default": 3,
        "help": "Number of groups (K) to find.",
    },
    "init": {
        "type": "choice", "options": ["k-means++", "random"],
        "default": "k-means++",
        "help": "How the first centers are placed. 'k-means++' spreads them out.",
    },
    "n_init": {
        "type": "int", "min": 1, "max": 50, "default": 10,
        "help": "Number of random starts. The best result is kept.",
    },
    "max_iter": {
        "type": "int", "min": 50, "max": 1000, "default": 300,
        "help": "Maximum number of iterations for one start.",
    },
}

KMEANS_DESCRIPTION = (
    "Groups the rows into K clusters: each row joins the closest center, "
    "then each center moves to the mean of its group, until nothing changes."
)


def default_kmeans_params() -> dict:
    """Return ``{hyperparameter: default value}`` for K-Means."""
    return {name: spec["default"] for name, spec in KMEANS_HYPERPARAMS.items()}


def _prepare_params(params: dict | None) -> dict:
    """Validate user values and fill the defaults.

    Raises:
        ValueError: for an unknown hyperparameter, an integer that is not a
            whole number or is out of range, or a choice not in the options.
    """
    params = dict(params or {})
    unknown = set(params) - set(KMEANS_HYPERPARAMS)
    if unknown:
        raise ValueError(f"Unknown hyperparameter(s) for K-Means: {sorted(unknown)}.")

    clean = {}
    for name, spec in KMEANS_HYPERPARAMS.items():
        value = params.get(name, spec["default"])
        if spec["type"] == "int":
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"'{name}' must be an integer.") from None
            if not spec["min"] <= value <= spec["max"]:
                raise ValueError(
                    f"'{name}' must be between {spec['min']} and {spec['max']}."
                )
        elif value not in spec["options"]:
            raise ValueError(
                f"'{name}' must be one of {spec['options']}, got {value!r}."
            )
        clean[name] = value
    return clean


def _check_rows(X: pd.DataFrame, n_clusters: int) -> None:
    """Raise ValueError if ``X`` is empty or has fewer rows than clusters."""
    if len(X) == 0:
        raise ValueError("The dataset is empty.")
    if n_clusters > len(X):
        raise ValueError(
            f"Cannot make {n_clusters} clusters from only {len(X)} rows."
        )


def build_kmeans_pipeline(
    X: pd.DataFrame, params: dict | None = None, preprocessor=None
) -> Pipeline:
    """Build an unfitted ``Pipeline`` ``[prep -> K-Means]``.

    Args:
        X: the data to cluster (only column names and dtypes are read here).
        params: hyperparameters (missing ones use the defaults).
        preprocessor: optional unfitted preprocessor, for example the result
            of ``core.preprocessing.build_preprocessor``. If None, the default
            one of ``core.models`` is used, with scaling: K-Means measures
            distances, so every column must be on the same scale.

    Raises:
        ValueError: for invalid hyperparameters or when ``X`` has no column.
    """
    clean = _prepare_params(params)
    if preprocessor is None:
        preprocessor = default_preprocessor(X, scale=True)
    model = KMeans(**clean, random_state=RANDOM_STATE)
    return Pipeline([("prep", preprocessor), ("model", model)])


def fit_clusters(pipeline: Pipeline, X: pd.DataFrame) -> dict:
    """Fit the pipeline on ``X`` and describe the clusters found.

    Returns:
        A dictionary with:

        - ``labels``: a Series giving the cluster number of each row (same
          index as ``X``);
        - ``sizes``: a Series with the number of rows in each cluster;
        - ``centers``: a DataFrame, one row per cluster, in the PREPARED
          space (after imputation, encoding and scaling);
        - ``inertia``: the sum of squared distances to the closest center.

        The pipeline is fitted in place.

    Raises:
        ValueError: if ``X`` is empty or has fewer rows than clusters.
    """
    model = pipeline.named_steps["model"]
    _check_rows(X, model.n_clusters)

    labels = pd.Series(pipeline.fit_predict(X), index=X.index, name="cluster")
    features = pipeline[:-1].get_feature_names_out()
    return {
        "labels": labels,
        "sizes": labels.value_counts().sort_index(),
        "centers": pd.DataFrame(model.cluster_centers_, columns=features),
        "inertia": float(model.inertia_),
    }


def elbow_curve(
    X: pd.DataFrame,
    k_values=range(1, 11),
    params: dict | None = None,
    preprocessor=None,
    with_silhouette: bool = False,
) -> pd.DataFrame:
    """Compute the inertia for several numbers of clusters (elbow method).

    The inertia always decreases when K grows. The "elbow" is the K after
    which it stops decreasing quickly: a good number of clusters.

    Args:
        X: the data to cluster.
        k_values: the values of K to try (each between 1 and the row count).
        params: other hyperparameters (``n_clusters`` is ignored).
        preprocessor: optional unfitted preprocessor (see
            :func:`build_kmeans_pipeline`).
        with_silhouette: if True, also compute the silhouette of each K (US27).
            It is NaN for K = 1, where it is not defined.

    Returns:
        A DataFrame with the columns ``k`` and ``inertia`` (and ``silhouette``
        when asked), one row per K.

    Raises:
        ValueError: if ``X`` is empty, ``k_values`` is empty, or a K is not a
            whole number between 1 and the row count.
    """
    ks = list(k_values)
    if not ks:
        raise ValueError("Give at least one value of K.")
    if len(X) == 0:
        raise ValueError("The dataset is empty.")
    for k in ks:
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= len(X):
            raise ValueError(
                f"K must be a whole number between 1 and {len(X)}, got {k!r}."
            )

    clean = _prepare_params(params)
    clean.pop("n_clusters")
    if preprocessor is None:
        preprocessor = default_preprocessor(X, scale=True)
    prepared = preprocessor.fit_transform(X)  # prepared once, reused for each K

    rows = []
    for k in ks:
        model = KMeans(n_clusters=k, **clean, random_state=RANDOM_STATE).fit(prepared)
        row = {"k": k, "inertia": float(model.inertia_)}
        if with_silhouette:
            try:
                row["silhouette"] = _silhouette(prepared, model.labels_)
            except ValueError:  # K = 1, or as many clusters as rows
                row["silhouette"] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)

def _silhouette(prepared, labels) -> float:
    """Return the mean silhouette of a clustering, between -1 and 1.

    For each row, ``a`` is its mean distance to the rows of its own cluster
    and ``b`` its mean distance to the rows of the closest other cluster; its
    silhouette is ``(b - a) / max(a, b)``. Close to 1: well placed. Near 0:
    on the border between two clusters. Negative: probably in the wrong one.

    Above ``MAX_SILHOUETTE_ROWS`` rows, a random sample is used.

    Raises:
        ValueError: if there are fewer than 2 clusters, or as many clusters
            as rows.
    """
    n_rows = len(labels)
    n_clusters = len(set(labels))
    if n_clusters < 2 or n_clusters > n_rows - 1:
        raise ValueError(
            "The silhouette needs at least 2 clusters and fewer clusters than rows."
        )
    sample_size = MAX_SILHOUETTE_ROWS if n_rows > MAX_SILHOUETTE_ROWS else None
    return float(
        silhouette_score(
            prepared, labels, sample_size=sample_size, random_state=RANDOM_STATE
        )
    )


def evaluate_clustering(pipeline: Pipeline, X: pd.DataFrame) -> dict:
    """Score a FITTED K-Means pipeline on the data it was fitted on (US27).

    Returns:
        ``{"Silhouette": ..., "Inertia": ...}``.

        - Silhouette: between -1 and 1, higher is better (clusters are
          compact and well separated).
        - Inertia: sum of squared distances to the closest center, lower is
          better. It only makes sense to compare it for the same K.

    Raises:
        ValueError: if the pipeline is not fitted, or the clustering has
            fewer than 2 clusters (the silhouette is not defined).
    """
    model = pipeline.named_steps["model"]
    prepared = pipeline[:-1].transform(X)
    labels = model.predict(prepared)
    return {
        "Silhouette": _silhouette(prepared, labels),
        "Inertia": float(-model.score(prepared)),
    }