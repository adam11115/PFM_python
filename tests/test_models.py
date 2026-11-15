"""Unit tests for core/models.py (bundled sklearn datasets only: no download)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris
from sklearn.model_selection import train_test_split

from core.models import (
    MODELS,
    build_estimator,
    build_pipeline,
    default_params,
    get_hyperparams,
    list_algorithms,
    needs_scaling,
    train_and_evaluate,
)
from core.preprocessing import build_preprocessor

warnings.filterwarnings("ignore")  # convergence warnings are not errors here

FAST = {"Neural Network": {"max_iter": 300}, "Random Forest": {"n_estimators": 20}}


@pytest.fixture(scope="module")
def iris():
    X, y = load_iris(return_X_y=True, as_frame=True)
    return train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)


@pytest.fixture(scope="module")
def diabetes():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    return train_test_split(X, y, test_size=0.2, random_state=0)


@pytest.mark.parametrize("name", list(MODELS["classification"]))
def test_every_classifier_trains_on_iris(name, iris):
    X_train, X_test, y_train, y_test = iris
    pipe = build_pipeline("classification", name, FAST.get(name), X=X_train)
    res = train_and_evaluate(pipe, X_train, y_train, X_test, y_test, "classification")
    assert res["test"]["Accuracy"] > 0.8
    assert len(pipe.predict(X_test)) == len(X_test)


@pytest.mark.parametrize("name", list(MODELS["regression"]))
def test_every_regressor_trains_on_diabetes(name, diabetes):
    X_train, X_test, y_train, y_test = diabetes
    pipe = build_pipeline("regression", name, FAST.get(name), X=X_train)
    res = train_and_evaluate(pipe, X_train, y_train, X_test, y_test, "regression")
    assert set(res["test"]) == {"MAE", "MSE", "RMSE", "R2"}
    assert np.isfinite(res["test"]["R2"])


def test_polynomial_learns_a_curve():
    X = pd.DataFrame({"x": np.linspace(-3, 3, 60)})
    y = X["x"] ** 2
    linear = build_pipeline("regression", "Linear Regression", X=X)
    poly = build_pipeline("regression", "Polynomial Regression", {"degree": 2}, X=X)
    r2_linear = train_and_evaluate(linear, X, y, X, y, "regression")["test"]["R2"]
    r2_poly = train_and_evaluate(poly, X, y, X, y, "regression")["test"]["R2"]
    assert r2_linear < 0.2
    assert r2_poly > 0.99
    assert "poly" in poly.named_steps


def test_missing_values_and_text_columns_are_handled():
    df = pd.DataFrame({
        "age": [22, 35, None, 41, 29, 53, 31, 47, 38, 26],
        "city": ["A", "B", "A", None, "B", "A", "B", "A", "B", "A"],
        "y": [0, 1, 0, 1, 0, 1, 0, 1, 1, 0],
    })
    X, y = df[["age", "city"]], df["y"]
    for name in ("Decision Tree", "KNN", "Logistic Regression"):
        pipe = build_pipeline("classification", name, X=X)
        pipe.fit(X, y)
        assert len(pipe.predict(X)) == len(X)


def test_unseen_category_at_predict_time_does_not_crash():
    X = pd.DataFrame({"city": ["A", "B", "A", "B"], "v": [1.0, 2.0, 3.0, 4.0]})
    pipe = build_pipeline("classification", "Decision Tree", X=X).fit(X, [0, 1, 0, 1])
    pipe.predict(pd.DataFrame({"city": ["Z"], "v": [2.5]}))


def test_scaling_flags():
    for name in ("KNN", "SVM", "SVR", "Logistic Regression", "Neural Network"):
        assert needs_scaling(name)
    for name in ("Decision Tree", "Random Forest", "Naive Bayes", "Linear Regression"):
        assert not needs_scaling(name)


def test_hyperparameters_are_converted_and_applied(iris):
    X_train = iris[0]
    pipe = build_pipeline(
        "classification", "Neural Network",
        {"hidden_layer_sizes": "20, 10", "max_iter": 300}, X=X_train,
    )
    assert pipe.named_steps["model"].hidden_layer_sizes == (20, 10)
    knn = build_estimator("classification", "KNN", {"n_neighbors": 9})
    assert knn.n_neighbors == 9


def test_defaults_are_valid_for_every_algorithm():
    for task in MODELS:
        for name in list_algorithms(task):
            assert default_params(name).keys() == get_hyperparams(name).keys()
            build_estimator(task, name, default_params(name))


def test_custom_preprocessor_is_used(iris):
    X_train, X_test, y_train, y_test = iris
    prep = build_preprocessor(X_train, scaling={c: "standard" for c in X_train.columns})
    pipe = build_pipeline("classification", "KNN", preprocessor=prep)
    res = train_and_evaluate(pipe, X_train, y_train, X_test, y_test, "classification")
    assert pipe.named_steps["prep"] is prep
    assert res["test"]["Accuracy"] > 0.8


@pytest.mark.parametrize(
    "task, name, params",
    [
        ("classification", "Nope", None),
        ("regression", "SVM", None),            # SVM is classification only
        ("clustering", "K-Means", None),
        ("classification", "KNN", {"n_neighbors": 0}),
        ("classification", "KNN", {"n_neighbors": "abc"}),
        ("classification", "KNN", {"metric": "banana"}),
        ("classification", "KNN", {"unknown": 1}),
        ("classification", "Neural Network", {"hidden_layer_sizes": "a,b"}),
    ],
)
def test_invalid_inputs_raise_value_error(task, name, params):
    with pytest.raises(ValueError):
        build_estimator(task, name, params)


def test_pipeline_needs_x_or_preprocessor():
    with pytest.raises(ValueError):
        build_pipeline("classification", "KNN")