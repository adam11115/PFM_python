"""Unit tests for core/classification_plots.py (US31)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.classification_plots import (
    get_class_scores,
    plot_confusion_heatmap,
    plot_decision_boundary,
    plot_roc_curve,
    plot_roc_from_scores,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def iris():
    data = load_iris(as_frame=True)
    return data.data, data.target


def legend_texts(fig):
    return [text.get_text() for text in fig.axes[0].get_legend().get_texts()]


# ------------------------------------------------------ confusion matrix
def test_confusion_heatmap_returns_figure_with_counts():
    fig = plot_confusion_heatmap([0, 0, 1, 1], [0, 1, 1, 1])

    assert isinstance(fig, Figure)
    values = np.asarray(fig.axes[0].collections[0].get_array()).reshape(2, 2)
    assert values.tolist() == [[1, 1], [0, 2]]


def test_confusion_heatmap_normalized_rows_add_up_to_one():
    fig = plot_confusion_heatmap([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], normalize=True)

    values = np.asarray(fig.axes[0].collections[0].get_array()).reshape(2, 2)
    assert values.sum(axis=1) == pytest.approx([1.0, 1.0])


def test_confusion_heatmap_uses_given_label_order():
    fig = plot_confusion_heatmap(["a", "b"], ["a", "a"], labels=["b", "a"])

    names = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
    assert names == ["b", "a"]


def test_confusion_heatmap_handles_a_class_never_in_y_true():
    fig = plot_confusion_heatmap([0, 0], [0, 1], normalize=True)

    assert isinstance(fig, Figure)


def test_confusion_heatmap_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        plot_confusion_heatmap([0, 1], [0])


def test_confusion_heatmap_empty_raises():
    with pytest.raises(ValueError, match="At least one"):
        plot_confusion_heatmap([], [])


def test_confusion_heatmap_missing_values_raise():
    with pytest.raises(ValueError, match="missing"):
        plot_confusion_heatmap([0, np.nan], [0, 1])


# ------------------------------------------------------------- ROC curve
def test_roc_from_scores_perfect_classifier_has_auc_one():
    fig = plot_roc_from_scores([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [0, 1])

    assert "Positive class: 1 (AUC = 1.00)" in legend_texts(fig)
    assert "Chance" in legend_texts(fig)


def test_roc_curve_binary_model(iris):
    X, y = iris
    mask = y < 2
    model = LogisticRegression(max_iter=500).fit(X[mask], y[mask])

    fig = plot_roc_curve(model, X[mask], y[mask])

    assert isinstance(fig, Figure)
    assert len(fig.axes[0].lines) == 2  # one curve + chance line


def test_roc_curve_multiclass_draws_one_curve_per_class(iris):
    X, y = iris
    model = LogisticRegression(max_iter=500).fit(X, y)

    fig = plot_roc_curve(model, X, y)

    assert len(fig.axes[0].lines) == 4  # 3 classes + chance line


def test_roc_curve_works_with_decision_function_only(iris):
    X, y = iris
    model = SVC().fit(X, y)  # probability=False: no predict_proba

    fig = plot_roc_curve(model, X, y)

    assert len(fig.axes[0].lines) == 4


def test_roc_curve_works_with_a_pipeline(iris):
    X, y = iris
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=500))])
    pipe.fit(X, y)

    assert isinstance(plot_roc_curve(pipe, X, y), Figure)


def test_get_class_scores_binary_returns_one_dimensional_scores(iris):
    X, y = iris
    mask = y < 2
    model = LogisticRegression(max_iter=500).fit(X[mask], y[mask])

    scores, classes = get_class_scores(model, X[mask])

    assert scores.ndim == 1
    assert classes.tolist() == [0, 1]


def test_get_class_scores_model_without_scores_raises():
    class NoScores:
        classes_ = np.array([0, 1])

        def predict(self, X):
            return np.zeros(len(X))

    with pytest.raises(ValueError, match="cannot output scores"):
        get_class_scores(NoScores(), [[1], [2]])


def test_get_class_scores_unfitted_model_raises():
    with pytest.raises(ValueError, match="fitted"):
        get_class_scores(LogisticRegression(), [[1], [2]])


def test_roc_needs_both_positive_and_negative_samples():
    with pytest.raises(ValueError, match="positive and"):
        plot_roc_from_scores([1, 1, 1], [0.2, 0.5, 0.9], [0, 1])


def test_roc_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        plot_roc_from_scores([0, 1], [0.1, np.nan], [0, 1])


def test_roc_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        plot_roc_from_scores([0, 1, 1], [0.1, 0.9], [0, 1])


def test_roc_wrong_number_of_score_columns_raises():
    scores = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])

    with pytest.raises(ValueError, match="one column per class"):
        plot_roc_from_scores([0, 1], scores, [0, 1, 2, 3])


# ------------------------------------------------------ decision boundary
def two_features(iris):
    X, y = iris
    return X[["sepal length (cm)", "petal length (cm)"]], y


def test_decision_boundary_returns_figure_with_axis_names(iris):
    X, y = two_features(iris)

    fig = plot_decision_boundary(LogisticRegression(max_iter=500), X, y, resolution=30)

    assert isinstance(fig, Figure)
    assert fig.axes[0].get_xlabel() == "sepal length (cm)"
    assert fig.axes[0].get_ylabel() == "petal length (cm)"


def test_decision_boundary_does_not_modify_the_given_estimator(iris):
    X, y = two_features(iris)
    estimator = LogisticRegression(max_iter=500)

    plot_decision_boundary(estimator, X, y, resolution=30)

    assert not hasattr(estimator, "coef_")


def test_decision_boundary_works_with_a_pipeline_and_text_labels(iris):
    X, y = two_features(iris)
    names = y.map({0: "setosa", 1: "versicolor", 2: "virginica"})
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=500))])

    fig = plot_decision_boundary(pipe, X, names, resolution=30)

    assert "Class setosa" in legend_texts(fig)


def test_decision_boundary_accepts_a_numpy_array(iris):
    X, y = two_features(iris)

    fig = plot_decision_boundary(
        LogisticRegression(max_iter=500), X.to_numpy(), y.to_numpy(), resolution=30
    )

    assert fig.axes[0].get_xlabel() == "Feature 1"


def test_decision_boundary_needs_exactly_two_features(iris):
    X, y = iris

    with pytest.raises(ValueError, match="exactly two"):
        plot_decision_boundary(LogisticRegression(), X, y)


def test_decision_boundary_rejects_text_features():
    X = pd.DataFrame({"a": ["x", "y", "z"], "b": [1, 2, 3]})

    with pytest.raises(TypeError, match="numerical"):
        plot_decision_boundary(LogisticRegression(), X, [0, 1, 0])


def test_decision_boundary_rejects_missing_values():
    X = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [1, 2, 3]})

    with pytest.raises(ValueError, match="finite"):
        plot_decision_boundary(LogisticRegression(), X, [0, 1, 0])


def test_decision_boundary_needs_two_classes():
    X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    with pytest.raises(ValueError, match="two classes"):
        plot_decision_boundary(LogisticRegression(), X, [1, 1, 1])


def test_decision_boundary_length_mismatch_raises():
    X = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    with pytest.raises(ValueError, match="one label per row"):
        plot_decision_boundary(LogisticRegression(), X, [0, 1])


def test_decision_boundary_bad_resolution_raises(iris):
    X, y = two_features(iris)

    with pytest.raises(ValueError, match="resolution"):
        plot_decision_boundary(LogisticRegression(), X, y, resolution=5)