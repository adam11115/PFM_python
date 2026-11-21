"""Unit tests for core/clustering.py (bundled iris dataset: no download)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score

from core.clustering import (
    KMEANS_HYPERPARAMS,
    build_kmeans_pipeline,
    default_kmeans_params,
    elbow_curve,
    fit_clusters,
)
from core.preprocessing import build_preprocessor


@pytest.fixture(scope="module")
def iris():
    X, y = load_iris(return_X_y=True, as_frame=True)
    return X, y


def test_kmeans_finds_three_groups_in_iris(iris):
    X, _ = iris
    pipe = build_kmeans_pipeline(X, {"n_clusters": 3})
    result = fit_clusters(pipe, X)

    assert len(result["labels"]) == 150
    assert set(result["labels"]) == {0, 1, 2}
    assert result["sizes"].sum() == 150
    assert result["centers"].shape == (3, 4)
    assert result["inertia"] > 0


def test_labels_keep_the_index_of_the_data(iris):
    X, _ = iris
    X = X.set_index(X.index + 1000)
    result = fit_clusters(build_kmeans_pipeline(X), X)

    assert result["labels"].index.equals(X.index)


def test_clusters_match_the_real_species(iris):
    X, y = iris
    result = fit_clusters(build_kmeans_pipeline(X, {"n_clusters": 3}), X)

    assert adjusted_rand_score(y, result["labels"]) > 0.5


def test_result_is_reproducible(iris):
    X, _ = iris
    first = fit_clusters(build_kmeans_pipeline(X), X)
    second = fit_clusters(build_kmeans_pipeline(X), X)

    assert first["labels"].equals(second["labels"])


def test_default_params_are_valid_and_complete():
    defaults = default_kmeans_params()

    assert defaults.keys() == KMEANS_HYPERPARAMS.keys()
    build_kmeans_pipeline(pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), defaults)


def test_missing_values_and_text_columns_are_handled():
    X = pd.DataFrame(
        {
            "age": [22, 35, None, 41, 29, 53, 31, 47],
            "city": ["A", "B", "A", None, "B", "A", "B", "A"],
        }
    )
    result = fit_clusters(build_kmeans_pipeline(X, {"n_clusters": 2}), X)

    assert len(result["labels"]) == 8


def test_custom_preprocessor_is_used(iris):
    X, _ = iris
    prep = build_preprocessor(X, scaling={c: "standard" for c in X.columns})
    pipe = build_kmeans_pipeline(X, preprocessor=prep)

    assert pipe.named_steps["prep"] is prep
    assert fit_clusters(pipe, X)["centers"].shape == (3, 4)


def test_elbow_curve_decreases(iris):
    X, _ = iris
    curve = elbow_curve(X, range(1, 7))

    assert list(curve.columns) == ["k", "inertia"]
    assert curve["k"].tolist() == [1, 2, 3, 4, 5, 6]
    assert curve["inertia"].is_monotonic_decreasing


def test_elbow_with_one_cluster_equals_the_total_spread(iris):
    X, _ = iris
    curve = elbow_curve(X, [1])
    scaled = (X - X.mean()) / X.std(ddof=0)

    assert np.isclose(curve.loc[0, "inertia"], (scaled**2).to_numpy().sum())


@pytest.mark.parametrize(
    "params",
    [
        {"n_clusters": 1},
        {"n_clusters": 21},
        {"n_clusters": "abc"},
        {"init": "banana"},
        {"n_init": 0},
        {"unknown": 1},
    ],
)
def test_invalid_hyperparameters_raise_value_error(iris, params):
    X, _ = iris

    with pytest.raises(ValueError):
        build_kmeans_pipeline(X, params)


def test_more_clusters_than_rows_raises():
    X = pd.DataFrame({"a": [1.0, 2.0]})
    pipe = build_kmeans_pipeline(X, {"n_clusters": 3})

    with pytest.raises(ValueError, match="only 2 rows"):
        fit_clusters(pipe, X)


def test_empty_data_raises():
    X = pd.DataFrame({"a": []})

    with pytest.raises(ValueError, match="empty"):
        fit_clusters(build_kmeans_pipeline(X), X)
    with pytest.raises(ValueError, match="empty"):
        elbow_curve(X)


@pytest.mark.parametrize("k_values", [[], [0], [3.5], [151], ["a"], [True]])
def test_elbow_invalid_k_values_raise(iris, k_values):
    X, _ = iris

    with pytest.raises(ValueError):
        elbow_curve(X, k_values)