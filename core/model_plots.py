"""Plots that explain a TRAINED model (US18, US21, US33).

Kept in its own module (not core/visualization.py) so it never conflicts with
the dataset and result plots written by other members.

Every function takes the fitted ``Pipeline`` built by
``core.models.build_pipeline`` (``state.MODEL``) and returns a matplotlib
``Figure`` that Streamlit shows with ``st.pyplot(fig)``. No UI code here.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    plot_tree,
)

TREE_TYPES = (DecisionTreeClassifier, DecisionTreeRegressor)


def _final_model(pipeline):
    """Return the estimator at the end of a pipeline (or the object itself)."""
    named_steps = getattr(pipeline, "named_steps", None)
    if named_steps is not None:
        return named_steps["model"]
    return pipeline


def get_feature_names(pipeline) -> list[str]:
    """Return the names of the columns the final model actually sees.

    After preprocessing, one-hot encoding turns ``city`` into ``city_Rabat``,
    ``city_Fes``... so these names can differ from the original columns.
    """
    named_steps = getattr(pipeline, "named_steps", {})
    prep = named_steps.get("prep")
    if prep is not None:
        return [str(name) for name in prep.get_feature_names_out()]
    model = _final_model(pipeline)
    n_features = getattr(model, "n_features_in_", 0)
    return [f"x{i}" for i in range(n_features)]


def plot_decision_tree(pipeline, max_depth: int = 3) -> Figure:
    """Draw a fitted decision tree (US18).

    Args:
        pipeline: a fitted pipeline whose model is a decision tree.
        max_depth: number of levels drawn. Deeper trees are unreadable, so
            the plot is cut here (the model itself is not changed).

    Raises:
        ValueError: if the model is not a decision tree or ``max_depth`` < 1.
    """
    model = _final_model(pipeline)
    if not isinstance(model, TREE_TYPES):
        raise ValueError("The tree plot needs a trained Decision Tree model.")
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1.")

    class_names = None
    if isinstance(model, DecisionTreeClassifier):
        class_names = [str(c) for c in model.classes_]

    figure = Figure(figsize=(14, 7))
    FigureCanvasAgg(figure)  # plot_tree needs a canvas to measure the text
    axes = figure.subplots()
    plot_tree(
        model,
        feature_names=get_feature_names(pipeline),
        class_names=class_names,
        filled=True,
        rounded=True,
        max_depth=max_depth,
        fontsize=8,
        ax=axes,
    )
    axes.set_title(f"Decision tree (first {max_depth} levels shown)")
    return figure


def feature_importance_table(pipeline) -> pd.DataFrame:
    """Return the importance of each feature, largest first (US21).

    Returns:
        A DataFrame with the columns ``feature`` and ``importance``. The
        importances of a tree or forest add up to 1.

    Raises:
        ValueError: if the model gives no ``feature_importances_`` (only
            Decision Tree and Random Forest do).
    """
    model = _final_model(pipeline)
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ValueError(
            "Feature importance needs a Decision Tree or Random Forest model."
        )
    table = pd.DataFrame(
        {"feature": get_feature_names(pipeline), "importance": importances}
    )
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def plot_feature_importance(pipeline, top_n: int = 15) -> Figure:
    """Draw a bar chart of the most important features (US21).

    Args:
        pipeline: a fitted pipeline with a Decision Tree or Random Forest.
        top_n: number of features shown.

    Raises:
        ValueError: if the model has no importances or ``top_n`` < 1.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    top = feature_importance_table(pipeline).head(top_n).iloc[::-1]

    figure = Figure(figsize=(8, max(3, 0.4 * len(top) + 1)))
    axes = figure.subplots()
    axes.barh(top["feature"], top["importance"], color="#2F65CE")
    axes.set_xlabel("Importance")
    axes.set_title("Feature importance")
    figure.tight_layout()
    return figure


def plot_loss_curve(pipeline) -> Figure:
    """Draw the training loss of a neural network, epoch by epoch (US33).

    A loss that keeps falling means the network is still learning. A flat
    curve means it has converged.

    Raises:
        ValueError: if the model is not a trained neural network.
    """
    model = _final_model(pipeline)
    loss = getattr(model, "loss_curve_", None)
    if loss is None:
        raise ValueError("The loss curve needs a trained Neural Network model.")

    figure = Figure(figsize=(8, 4))
    axes = figure.subplots()
    axes.plot(range(1, len(loss) + 1), loss, color="#2F65CE")
    axes.set_xlabel("Epoch")
    axes.set_ylabel("Loss")
    axes.set_title("Training loss")
    figure.tight_layout()
    return figure


# plot name shown in the app -> function that draws it
MODEL_PLOTS = {
    "Decision tree": plot_decision_tree,
    "Feature importance": plot_feature_importance,
    "Loss curve": plot_loss_curve,
}


def available_model_plots(pipeline) -> list[str]:
    """Return the names of the plots that make sense for this fitted model."""
    model = _final_model(pipeline)
    names = []
    if isinstance(model, TREE_TYPES):
        names.append("Decision tree")
    if getattr(model, "feature_importances_", None) is not None:
        names.append("Feature importance")
    if getattr(model, "loss_curve_", None) is not None:
        names.append("Loss curve")
    return names