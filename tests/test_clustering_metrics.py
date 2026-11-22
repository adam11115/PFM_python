"""Unit tests for the clustering metrics of core/clustering.py (US27)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError

from core import clustering
from core.clustering import (
    build_kmeans_pipeline,
    elbow_curve,
    evaluate_clustering,
    fit_clusters,
)


@pytest.fixture(scope="module")
def iris():
    X, _ = load_iris(return_X_y=True, as_frame=True)
    return X


def two_far_blobs():
    rng = np.random.default_rng(0)
    low = rng.normal(0, 0.1, size=(30, 2))
    high = rng.normal(10, 0.1, size=(30, 2))
    return pd.DataFrame(np.vstack([low, high]), columns=["a", "b"])


def test_metrics_of_iris_are_in_the_expected_range(iris):
    pipe = build_kmeans_pipeline(iris, {"n_clusters": 3})
    result = fit_clusters(pipe, iris)
    metrics = evaluate_clustering(pipe, iris)

    assert set(metrics) == {"Silhouette", "Inertia"}
    assert 0.3 < metrics["Silhouette"] < 0.6
    assert np.isclose(metrics["Inertia"], result["inertia"])


def test_well_separated_groups_have_a_silhouette_close_to_one():
    X = two_far_blobs()
    pipe = build_kmeans_pipeline(X, {"n_clusters": 2})
    fit_clusters(pipe, X)

    assert evaluate_clustering(pipe, X)["Silhouette"] > 0.9


def test_elbow_curve_can_include_the_silhouette(iris):
    curve = elbow_curve(iris, range(1, 7), with_silhouette=True)

    assert list(curve.columns) == ["k", "inertia", "silhouette"]
    assert np.isnan(curve.loc[0, "silhouette"])  # K = 1: not defined
    assert curve["silhouette"].iloc[1:].between(-1, 1).all()


def test_silhouette_prefers_two_groups_on_iris(iris):
    curve = elbow_curve(iris, range(2, 7), with_silhouette=True)

    assert curve.loc[curve["silhouette"].idxmax(), "k"] == 2


def test_silhouette_of_the_elbow_matches_evaluate_clustering(iris):
    pipe = build_kmeans_pipeline(iris, {"n_clusters": 3})
    fit_clusters(pipe, iris)
    curve = elbow_curve(iris, [3], with_silhouette=True)

    assert np.isclose(
        curve.loc[0, "silhouette"], evaluate_clustering(pipe, iris)["Silhouette"]
    )


def test_silhouette_is_nan_when_k_equals_the_number_of_rows():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 10.0]})
    curve = elbow_curve(X, [2, 5], with_silhouette=True)

    assert not np.isnan(curve.loc[0, "silhouette"])
    assert np.isnan(curve.loc[1, "silhouette"])


def test_big_data_uses_a_reproducible_sample(iris, monkeypatch):
    monkeypatch.setattr(clustering, "MAX_SILHOUETTE_ROWS", 50)
    pipe = build_kmeans_pipeline(iris, {"n_clusters": 3})
    fit_clusters(pipe, iris)

    first = evaluate_clustering(pipe, iris)["Silhouette"]
    second = evaluate_clustering(pipe, iris)["Silhouette"]

    assert -1 <= first <= 1
    assert first == second


def test_one_cluster_has_no_silhouette():
    with pytest.raises(ValueError, match="at least 2 clusters"):
        clustering._silhouette(np.zeros((5, 2)), np.zeros(5, dtype=int))


def test_unfitted_pipeline_raises(iris):
    pipe = build_kmeans_pipeline(iris)

    with pytest.raises(NotFittedError):
        evaluate_clustering(pipe, iris)