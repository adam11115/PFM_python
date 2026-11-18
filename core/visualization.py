
"""Univariate data visualization functions.

This module contains no Streamlit UI code.
Each function returns a Matplotlib Figure.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from pandas.api.types import is_numeric_dtype
from sklearn.decomposition import PCA


def _get_column_data(df, column):
    """Validate the DataFrame and return a non-empty column."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The DataFrame is empty.")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    data = df[column].dropna()

    if data.empty:
        raise ValueError(f"Column '{column}' contains no valid values.")

    return data


# US6 - Histogram
def plot_histogram(df, column, bins=20):
    """Create a histogram for a numerical column."""

    data = _get_column_data(df, column)

    if not is_numeric_dtype(data):
        raise TypeError("Histogram requires a numerical column.")

    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(data, bins=bins, edgecolor="black")

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    fig.tight_layout()

    return fig


# US6 - Boxplot
def plot_boxplot(df, column):
    """Create a boxplot for a numerical column."""

    data = _get_column_data(df, column)

    if not is_numeric_dtype(data):
        raise TypeError("Boxplot requires a numerical column.")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(data)

    ax.set_title(f"Boxplot of {column}")
    ax.set_ylabel(column)

    fig.tight_layout()

    return fig


# US6 - Barplot
def plot_barplot(df, column):
    """Create a barplot showing the frequency of each category."""

    data = _get_column_data(df, column)

    counts = data.value_counts()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        counts.index.astype(str),
        counts.values,
        edgecolor="black",
    )

    ax.set_title(f"Frequency of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()

    return fig

# US7 Bivariate / multivariate: scatter, correlation heatmap, pairplot

# US7 - Scatter Plot
def plot_scatter(df, x_column, y_column):
    """Create a scatter plot between two numerical columns."""

    x_data = _get_column_data(df, x_column)
    y_data = _get_column_data(df, y_column)

    if not is_numeric_dtype(x_data):
        raise TypeError("X column must be numerical.")

    if not is_numeric_dtype(y_data):
        raise TypeError("Y column must be numerical.")

    # Keep only rows where both columns have valid values.
    valid_data = df[[x_column, y_column]].dropna()

    if valid_data.empty:
        raise ValueError("No valid pairs of values are available.")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(valid_data[x_column], valid_data[y_column])

    ax.set_title(f"{y_column} vs {x_column}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)

    fig.tight_layout()

    return fig


# US7 - Correlation Heatmap
def plot_correlation_heatmap(df):
    """Create a correlation heatmap for numerical columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The DataFrame is empty.")

    numeric_data = df.select_dtypes(include="number")

    if numeric_data.shape[1] < 2:
        raise ValueError("At least two numerical columns are required.")

    correlation = numeric_data.corr()

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax,
    )

    ax.set_title("Correlation Heatmap")

    fig.tight_layout()

    return fig


# US7 - Pairplot
def plot_pairplot(df, columns=None):
    """Create a pairplot for selected numerical columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The DataFrame is empty.")

    if columns is None:
        numeric_data = df.select_dtypes(include="number")
    else:
        if len(columns) < 2:
            raise ValueError("At least two columns must be selected.")

        for column in columns:
            if column not in df.columns:
                raise ValueError(f"Column '{column}' does not exist.")

            if not is_numeric_dtype(df[column]):
                raise TypeError(
                    f"Column '{column}' must be numerical."
                )

        numeric_data = df[columns]

    if numeric_data.shape[1] < 2:
        raise ValueError("At least two numerical columns are required.")

    numeric_data = numeric_data.dropna()

    if numeric_data.empty:
        raise ValueError("No valid rows are available.")

    pair_grid = sns.pairplot(numeric_data)

    pair_grid.fig.suptitle("Pairplot", y=1.02)

    return pair_grid.fig


# US30 - Regression plots

def _validate_regression_data(y_true, y_pred):
    """Validate actual and predicted values for regression plots."""

    try:
        actual = np.asarray(y_true, dtype=float)
        predicted = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("y_true and y_pred must contain numerical values.")

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional.")

    if len(actual) != len(predicted):
        raise ValueError("y_true and y_pred must have the same length.")

    if len(actual) < 2:
        raise ValueError("At least two samples are required.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("y_true and y_pred must contain only finite values.")

    return actual, predicted


def plot_regression_fit(X, y_true, y_pred, feature_name="Feature"):
    """
    Plot actual observations and predicted values against one feature.

    X must contain exactly one numerical feature.
    """

    actual, predicted = _validate_regression_data(y_true, y_pred)

    try:
        features = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("X must contain numerical values.")

    if features.ndim == 2:
        if features.shape[1] != 1:
            raise ValueError("X must contain exactly one feature.")
        features = features.ravel()
    elif features.ndim != 1:
        raise ValueError("X must be one-dimensional or have one column.")

    if len(features) != len(actual):
        raise ValueError("X, y_true and y_pred must have the same length.")

    if not np.isfinite(features).all():
        raise ValueError("X must contain only finite values.")

    # Sort by X so the predicted line is displayed in the correct order.
    sorted_indices = np.argsort(features)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        features,
        actual,
        label="Actual values",
        alpha=0.7,
    )

    ax.plot(
        features[sorted_indices],
        predicted[sorted_indices],
        label="Predicted values",
        linewidth=2,
    )

    ax.set_title("Regression Fit")
    ax.set_xlabel(feature_name)
    ax.set_ylabel("Target")
    ax.legend()

    fig.tight_layout()

    return fig


def plot_residuals(y_true, y_pred):
    """Plot residuals against predicted values."""

    actual, predicted = _validate_regression_data(y_true, y_pred)
    residuals = actual - predicted

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(predicted, residuals, alpha=0.7)
    ax.axhline(y=0, linestyle="--", linewidth=2)

    ax.set_title("Residual Plot")
    ax.set_xlabel("Predicted values")
    ax.set_ylabel("Residuals")

    fig.tight_layout()

    return fig


def plot_predicted_vs_actual(y_true, y_pred):
    """Compare predicted values with actual values."""

    actual, predicted = _validate_regression_data(y_true, y_pred)

    min_value = min(actual.min(), predicted.min())
    max_value = max(actual.max(), predicted.max())

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(actual, predicted, alpha=0.7)

    # Ideal predictions lie on the y = x diagonal.
    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        linewidth=2,
        label="Ideal predictions",
    )

    ax.set_title("Predicted vs Actual")
    ax.set_xlabel("Actual values")
    ax.set_ylabel("Predicted values")
    ax.legend()

    fig.tight_layout()

    return fig



# US32 - Cluster plot (PCA to 2D)



def plot_clusters_pca(X, labels):
    """
    Visualize existing clusters in two dimensions using PCA.

    Parameters
    ----------
    X : array-like or pandas DataFrame
        Numerical dataset containing the features.
    labels : array-like
        Cluster label assigned to each observation.

    Returns
    -------
    matplotlib.figure.Figure
        Scatter plot showing the clusters in two PCA dimensions.
    """

    # Validate and convert the feature data.
    try:
        features = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise TypeError("X must contain numerical values.")

    if features.ndim != 2:
        raise ValueError("X must be a two-dimensional dataset.")

    if features.shape[1] < 2:
        raise ValueError("X must contain at least two features.")

    if features.shape[0] < 2:
        raise ValueError("At least two samples are required.")

    if not np.isfinite(features).all():
        raise ValueError("X must contain only finite values.")

    # Validate cluster labels.
    cluster_labels = np.asarray(labels)

    if cluster_labels.ndim != 1:
        raise ValueError("labels must be one-dimensional.")

    if len(cluster_labels) != len(features):
        raise ValueError("X and labels must have the same length.")

    if pd.isna(cluster_labels).any():
        raise ValueError("labels must not contain missing values.")

    # Reduce the dataset to two principal components.
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(features)

    # Create the cluster visualization.
    fig, ax = plt.subplots(figsize=(8, 6))

    unique_labels = pd.unique(cluster_labels)

    for cluster in unique_labels:
        mask = cluster_labels == cluster

        ax.scatter(
            reduced_data[mask, 0],
            reduced_data[mask, 1],
            label=f"Cluster {cluster}",
            alpha=0.7,
        )

    variance = pca.explained_variance_ratio_ * 100

    ax.set_title("Cluster Visualization using PCA")
    ax.set_xlabel(f"PC1 ({variance[0]:.2f}% variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.2f}% variance)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    return fig
