"""Unit tests for core/prediction.py (US37)."""

import io

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.clustering import build_kmeans_pipeline, fit_clusters
from core.model_io import load_model, model_to_bytes
from core.models import default_preprocessor
from core.prediction import expected_features, predict_new


def make_bundle(model, X):
    return {"model": model, "metadata": {"features": list(X.columns)}}


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True, as_frame=True)


@pytest.fixture(scope="module")
def iris_bundle(iris):
    X, y = iris
    model = Pipeline(
        [
            ("prep", default_preprocessor(X, scale=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    return make_bundle(model.fit(X, y), X)


def test_predictions_match_the_model_and_keep_the_index(iris, iris_bundle):
    X, _ = iris
    new = X.iloc[[0, 70, 120]]
    out = predict_new(iris_bundle, new)
    result = out["result"]

    assert result.index.tolist() == [0, 70, 120]
    assert list(result.columns[: len(X.columns)]) == list(X.columns)
    assert result["prediction"].tolist() == iris_bundle["model"].predict(new).tolist()
    assert out["prediction_column"] == "prediction"
    assert out["used_features"] == list(X.columns)
    assert out["ignored_columns"] == []


def test_probabilities_are_added_for_each_class(iris, iris_bundle):
    X, _ = iris
    result = predict_new(iris_bundle, X.iloc[:5])["result"]
    probabilities = result[["probability_0", "probability_1", "probability_2"]]

    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_no_probabilities_when_the_model_gives_none(iris):
    X, y = iris
    model = Pipeline([("prep", default_preprocessor(X, True)), ("m", SVC())]).fit(X, y)
    result = predict_new(make_bundle(model, X), X.iloc[:3])["result"]

    assert [c for c in result.columns if c.startswith("probability")] == []


def test_extra_columns_are_kept_but_not_used(iris, iris_bundle):
    X, _ = iris
    new = X.iloc[:3].copy()
    new["note"] = ["a", "b", "c"]
    out = predict_new(iris_bundle, new)

    assert out["ignored_columns"] == ["note"]
    assert "note" in out["result"].columns


def test_the_column_order_does_not_matter(iris, iris_bundle):
    X, _ = iris
    shuffled = X.iloc[:10][list(reversed(X.columns))]

    first = predict_new(iris_bundle, X.iloc[:10])["result"]["prediction"]
    second = predict_new(iris_bundle, shuffled)["result"]["prediction"]

    assert first.tolist() == second.tolist()


def test_missing_columns_are_reported_by_name(iris, iris_bundle):
    X, _ = iris
    new = X.iloc[:3].drop(columns=["petal width (cm)", "sepal width (cm)"])

    with pytest.raises(ValueError, match="2 column") as error:
        predict_new(iris_bundle, new)
    assert "petal width (cm)" in str(error.value)


def test_an_empty_table_is_refused(iris, iris_bundle):
    X, _ = iris

    with pytest.raises(ValueError, match="empty"):
        predict_new(iris_bundle, X.iloc[:0])


def test_something_that_is_not_a_loaded_model_is_refused(iris):
    X, _ = iris

    with pytest.raises(ValueError, match="load_model"):
        predict_new({"hello": 1}, X)
    with pytest.raises(ValueError, match="cannot make predictions"):
        predict_new({"model": "text", "metadata": {}}, X)


def test_an_existing_prediction_column_is_not_overwritten(iris, iris_bundle):
    X, _ = iris
    new = X.iloc[:3].copy()
    new["prediction"] = ["old", "old", "old"]
    out = predict_new(iris_bundle, new)

    assert out["prediction_column"] == "prediction_2"
    assert out["result"]["prediction"].tolist() == ["old", "old", "old"]


def test_text_in_a_numeric_column_gives_a_clear_error(iris, iris_bundle):
    X, _ = iris
    new = X.iloc[:3].astype(object)
    new["sepal length (cm)"] = ["abc", "def", "ghi"]

    with pytest.raises(ValueError, match="could not predict"):
        predict_new(iris_bundle, new)


def test_missing_values_and_unseen_categories_are_handled():
    train = pd.DataFrame(
        {
            "age": [22, 35, 29, 41, 29, 53, 31, 47, 38, 26],
            "city": ["A", "B", "A", "B", "B", "A", "B", "A", "B", "A"],
        }
    )
    y = [0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
    model = Pipeline(
        [("prep", default_preprocessor(train, True)), ("m", LogisticRegression())]
    ).fit(train, y)
    new = pd.DataFrame({"age": [None, 30.0], "city": ["Z", None]})
    out = predict_new(make_bundle(model, train), new)

    assert len(out["result"]) == 2


def test_a_clustering_model_gives_cluster_numbers(iris):
    X, _ = iris
    pipe = build_kmeans_pipeline(X, {"n_clusters": 3})
    fit_clusters(pipe, X)
    result = predict_new(make_bundle(pipe, X), X.iloc[:5])["result"]

    assert set(result["prediction"]) <= {0, 1, 2}
    assert [c for c in result.columns if c.startswith("probability")] == []


def test_a_regression_model_gives_numbers():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    model = Pipeline(
        [("prep", default_preprocessor(X, True)), ("m", LinearRegression())]
    ).fit(X, y)
    result = predict_new(make_bundle(model, X), X.iloc[:4])["result"]

    assert result["prediction"].dtype.kind == "f"
    assert len(result) == 4


def test_a_model_fitted_without_column_names_still_works():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 1.0, 4.0, 3.0]})
    model = Pipeline([("s", StandardScaler()), ("m", LinearRegression())])
    model.fit(X.to_numpy(), [1.0, 2.0, 3.0, 4.0])
    bundle = {"model": model, "metadata": {"features": None}}
    out = predict_new(bundle, X)

    assert expected_features(bundle) is None
    assert out["used_features"] == ["a", "b"]
    assert len(out["result"]) == 4


def test_a_model_saved_and_reloaded_predicts_the_same(iris, iris_bundle):
    X, _ = iris
    loaded = load_model(io.BytesIO(model_to_bytes(iris_bundle["model"])))
    expected = predict_new(iris_bundle, X.iloc[:20])["result"]["prediction"]
    actual = predict_new(loaded, X.iloc[:20])["result"]["prediction"]

    assert expected.tolist() == actual.tolist()
    assert expected_features(loaded) == list(X.columns)

def test_a_model_exported_from_the_export_page_can_predict(iris, iris_bundle):
    from core.results_export import model_bytes

    X, _ = iris
    loaded = load_model(io.BytesIO(model_bytes(iris_bundle["model"])))
    expected = predict_new(iris_bundle, X.iloc[:20])["result"]["prediction"]
    actual = predict_new(loaded, X.iloc[:20])["result"]["prediction"]

    assert expected.tolist() == actual.tolist()