"""US31 - Classification plots: confusion heatmap, ROC curve, decision boundary.

This module contains no Streamlit UI code.
Each plot function returns a Matplotlib Figure.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import auc, confusion_matrix, roc_curve

INK = "#2B1A4A"


# --------------------------------------------------------- confusion matrix
def _validate_labels(y_true, y_pred):
    """Validate actual and predicted class labels."""

    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")

    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length.")

    if len(actual) == 0:
        raise ValueError("At least one sample is required.")

    if pd.isna(actual).any() or pd.isna(predicted).any():
        raise ValueError("y_true and y_pred must not contain missing values.")

    return actual, predicted


def plot_confusion_heatmap(y_true, y_pred, labels=None, normalize=False):
    """Plot the confusion matrix as a heatmap.

    Args:
        y_true: actual class labels.
        y_pred: predicted class labels.
        labels: class order for the axes. If None, every class found in
            y_true or y_pred is used, sorted.
        normalize: if True, each row is shown as a share of its actual class
            (rows add up to 1). If False, raw counts are shown.

    Raises:
        ValueError: for labels of different lengths, empty input, or missing
            values.
    """

    actual, predicted = _validate_labels(y_true, y_pred)

    if labels is None:
        labels = np.unique(np.concatenate([actual, predicted]))
    labels = np.asarray(labels)

    matrix = confusion_matrix(actual, predicted, labels=labels)

    if normalize:
        totals = matrix.sum(axis=1, keepdims=True)
        shown = np.divide(
            matrix,
            totals,
            out=np.zeros(matrix.shape, dtype=float),
            where=totals != 0,
        )
        number_format = ".2f"
    else:
        shown = matrix
        number_format = "d"

    names = [str(label) for label in labels]

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        shown,
        annot=True,
        fmt=number_format,
        cmap="Purples",
        xticklabels=names,
        yticklabels=names,
        linewidths=1,
        linecolor="white",
        ax=ax,
    )

    ax.set_title("Confusion Matrix (share of each actual class)" if normalize
                 else "Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    fig.tight_layout()

    return fig


# ---------------------------------------------------------------- ROC curve
def get_class_scores(model, X):
    """Return ``(scores, classes)`` for a fitted classifier.

    Uses ``predict_proba`` when the model has it, otherwise
    ``decision_function``. For two classes, ``scores`` is one-dimensional
    (the score of the second class). For more classes it has one column per
    class, in the order of ``classes``.

    Raises:
        ValueError: if the model cannot produce scores.
    """

    if not hasattr(model, "classes_"):
        raise ValueError("The model must be fitted before plotting a ROC curve.")

    classes = np.asarray(model.classes_)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
    else:
        raise ValueError(
            "This model cannot output scores (no predict_proba or "
            "decision_function), so a ROC curve is not available."
        )

    scores = np.asarray(scores, dtype=float)

    if len(classes) == 2 and scores.ndim == 2 and scores.shape[1] == 2:
        scores = scores[:, 1]

    return scores, classes


def plot_roc_from_scores(y_true, y_score, classes):
    """Plot ROC curves from class scores.

    Two classes give one curve (the second class is the positive class).
    More classes give one one-vs-rest curve per class.

    Args:
        y_true: actual class labels.
        y_score: 1-D scores (two classes) or an array with one column per
            class (in the order of ``classes``).
        classes: class labels, in the order of the score columns.

    Raises:
        ValueError: for invalid shapes, non-finite scores, or when no class
            has both positive and negative samples.
    """

    actual = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    classes = np.asarray(classes)

    if actual.ndim != 1:
        raise ValueError("y_true must be one-dimensional.")

    if len(classes) < 2:
        raise ValueError("At least two classes are required.")

    if len(scores) != len(actual):
        raise ValueError("y_true and y_score must have the same length.")

    if not np.isfinite(scores).all():
        raise ValueError("y_score must contain only finite values.")

    if scores.ndim == 2 and scores.shape[1] == 2 and len(classes) == 2:
        scores = scores[:, 1]

    curves = []  # (label, binary truth, scores)

    if scores.ndim == 1:
        if len(classes) != 2:
            raise ValueError("1-D scores are only valid for two classes.")
        positive = classes[1]
        curves.append(
            (f"Positive class: {positive}", (actual == positive).astype(int), scores)
        )
    elif scores.ndim == 2:
        if scores.shape[1] != len(classes):
            raise ValueError("y_score needs one column per class.")
        for index, name in enumerate(classes):
            curves.append(
                (f"Class {name}", (actual == name).astype(int), scores[:, index])
            )
    else:
        raise ValueError("y_score must be one- or two-dimensional.")

    fig, ax = plt.subplots(figsize=(8, 6))

    drawn = 0
    for label, truth, class_scores in curves:
        # A curve needs both positive and negative samples.
        if truth.sum() == 0 or truth.sum() == len(truth):
            continue
        fpr, tpr, _ = roc_curve(truth, class_scores)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC = {auc(fpr, tpr):.2f})")
        drawn += 1

    if drawn == 0:
        plt.close(fig)
        raise ValueError(
            "A ROC curve needs at least one class with both positive and "
            "negative samples in y_true."
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color=INK, alpha=0.6, label="Chance")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("ROC Curve")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig


def plot_roc_curve(model, X, y_true):
    """Plot the ROC curve(s) of a fitted classifier on the data (X, y_true)."""

    scores, classes = get_class_scores(model, X)
    return plot_roc_from_scores(y_true, scores, classes)


# -------------------------------------------------------- decision boundary
def plot_decision_boundary(estimator, X, y, resolution=150, title=None):
    """Plot the decision boundary of a classifier on two features.

    The estimator is cloned and trained on the two features given in ``X``
    (the original estimator is not modified), then asked to predict every
    point of a grid so each class gets its own coloured region.

    Args:
        estimator: an unfitted classifier or pipeline.
        X: a DataFrame or array with exactly two numerical columns.
        y: class labels, one per row of X (at least two classes).
        resolution: number of grid points along each axis (at least 20).
        title: optional plot title.

    Raises:
        TypeError: if X is not numerical.
        ValueError: for the wrong number of features, non-finite values,
            mismatched lengths, a single class, or a bad resolution.
    """

    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 20:
        raise ValueError("resolution must be an integer of at least 20.")

    if isinstance(X, pd.DataFrame):
        frame = X.reset_index(drop=True)
    else:
        values = np.asarray(X)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional dataset.")
        frame = pd.DataFrame(values, columns=["Feature 1", "Feature 2"][: values.shape[1]])

    if frame.shape[1] != 2:
        raise ValueError("X must contain exactly two features.")

    try:
        frame = frame.astype(float)
    except (TypeError, ValueError):
        raise TypeError("X must contain numerical values.") from None

    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("X must contain only finite values.")

    labels = np.asarray(y)

    if labels.ndim != 1 or len(labels) != len(frame):
        raise ValueError("y must be one-dimensional with one label per row of X.")

    if pd.isna(labels).any():
        raise ValueError("y must not contain missing values.")

    classes = np.unique(labels)

    if len(classes) < 2:
        raise ValueError("At least two classes are required.")

    model = clone(estimator).fit(frame, labels)

    first, second = frame.columns

    def _bounds(column):
        low, high = frame[column].min(), frame[column].max()
        margin = (high - low) * 0.1 or 1.0
        return low - margin, high + margin

    x_low, x_high = _bounds(first)
    y_low, y_high = _bounds(second)

    xx, yy = np.meshgrid(
        np.linspace(x_low, x_high, resolution),
        np.linspace(y_low, y_high, resolution),
    )
    grid = pd.DataFrame({first: xx.ravel(), second: yy.ravel()})

    predicted = np.asarray(model.predict(grid))
    regions = np.searchsorted(classes, predicted).reshape(xx.shape)

    palette = plt.get_cmap("tab10" if len(classes) <= 10 else "tab20")
    colors = [palette(i % palette.N) for i in range(len(classes))]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.contourf(
        xx,
        yy,
        regions,
        levels=np.arange(-0.5, len(classes), 1),
        colors=colors,
        alpha=0.25,
    )

    for index, name in enumerate(classes):
        mask = labels == name
        ax.scatter(
            frame.loc[mask, first],
            frame.loc[mask, second],
            color=colors[index],
            edgecolor=INK,
            linewidth=0.8,
            label=f"Class {name}",
        )

    ax.set_xlim(x_low, x_high)
    ax.set_ylim(y_low, y_high)
    ax.set_title(title or "Decision Boundary")
    ax.set_xlabel(str(first))
    ax.set_ylabel(str(second))
    ax.legend()

    fig.tight_layout()

    return fig