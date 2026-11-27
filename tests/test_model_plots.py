"""Unit tests for core/model_plots.py (bundled sklearn data only)."""

import warnings

import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.datasets import load_iris

from core.model_plots import (
    MODEL_PLOTS,
    available_model_plots,
    feature_importance_table,
    get_feature_names,
    plot_decision_tree,
    plot_feature_importance,
    plot_loss_curve,
)
from core.models import build_pipeline

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True, as_frame=True)


def fitted(name, iris, params=None):
    X, y = iris
    return build_pipeline("classification", name, params, X=X).fit(X, y)


def test_decision_tree_plot_returns_a_figure(iris):
    figure = plot_decision_tree(fitted("Decision Tree", iris))
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 1


def test_decision_tree_plot_works_for_regression():
    X = pd.DataFrame({"x": range(30)})
    pipe = build_pipeline("regression", "Decision Tree", X=X).fit(X, X["x"] * 2)
    assert isinstance(plot_decision_tree(pipe), Figure)


def test_feature_importance_table_is_sorted_and_sums_to_one(iris):
    table = feature_importance_table(
        fitted("Random Forest", iris, {"n_estimators": 20})
    )
    assert list(table.columns) == ["feature", "importance"]
    assert len(table) == 4
    assert table["importance"].is_monotonic_decreasing
    assert table["importance"].sum() == pytest.approx(1.0)


def test_feature_importance_plot_respects_top_n(iris):
    pipe = fitted("Random Forest", iris, {"n_estimators": 20})
    figure = plot_feature_importance(pipe, top_n=2)
    assert isinstance(figure, Figure)
    assert len(figure.axes[0].patches) == 2


def test_feature_names_follow_one_hot_encoding():
    X = pd.DataFrame({"city": ["A", "B", "A", "B", "A", "B"], "v": range(6)})
    pipe = build_pipeline("classification", "Decision Tree", X=X)
    pipe.fit(X, [0, 1, 0, 1, 0, 1])
    names = get_feature_names(pipe)
    assert "city_A" in names and "city_B" in names and "v" in names
    assert set(feature_importance_table(pipe)["feature"]) == set(names)


def test_loss_curve_plot_for_neural_network(iris):
    pipe = fitted("Neural Network", iris, {"max_iter": 100})
    figure = plot_loss_curve(pipe)
    assert isinstance(figure, Figure)
    assert len(figure.axes[0].lines[0].get_xdata()) == len(pipe[-1].loss_curve_)


def test_plots_refuse_the_wrong_model(iris):
    knn = fitted("KNN", iris)
    tree = fitted("Decision Tree", iris)
    with pytest.raises(ValueError):
        plot_decision_tree(knn)
    with pytest.raises(ValueError):
        plot_feature_importance(knn)
    with pytest.raises(ValueError):
        plot_loss_curve(tree)
    with pytest.raises(ValueError):
        plot_decision_tree(tree, max_depth=0)
    with pytest.raises(ValueError):
        plot_feature_importance(tree, top_n=0)


def test_available_plots_match_the_algorithm(iris):
    assert available_model_plots(fitted("Decision Tree", iris)) == [
        "Decision tree", "Feature importance"
    ]
    assert available_model_plots(
        fitted("Random Forest", iris, {"n_estimators": 10})
    ) == ["Feature importance"]
    assert available_model_plots(
        fitted("Neural Network", iris, {"max_iter": 100})
    ) == ["Loss curve"]
    assert available_model_plots(fitted("KNN", iris)) == []
    assert set(MODEL_PLOTS) == {"Decision tree", "Feature importance", "Loss curve"}