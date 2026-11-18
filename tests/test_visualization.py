import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from core.visualization import (
    plot_histogram,
    plot_boxplot,
    plot_barplot,
    plot_scatter,
    plot_correlation_heatmap,
    plot_pairplot,
    plot_regression_fit,
    plot_residuals,
    plot_predicted_vs_actual,
    plot_clusters_pca,
)

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "Age": [20, 25, 30, 35, 40],
        "Salary": [2000, 2500, 3000, 3500, 4000],
        "City": ["Tangier", "Rabat", "Tangier", "Casablanca", "Rabat"],
    })


def test_plot_histogram(sample_data):
    fig = plot_histogram(sample_data, "Age")

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1

    plt.close(fig)


def test_plot_boxplot(sample_data):
    fig = plot_boxplot(sample_data, "Salary")

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1

    plt.close(fig)


def test_plot_barplot(sample_data):
    fig = plot_barplot(sample_data, "City")

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1

    # Tangier appears twice, Rabat twice, Casablanca once.
    bars = fig.axes[0].patches
    heights = sorted(
        bar.get_height()
        for bar in bars
        if isinstance(bar, Rectangle)
    )

    assert heights == [1, 2, 2]

    plt.close(fig)


def test_histogram_rejects_categorical_column(sample_data):
    with pytest.raises(TypeError, match="numerical column"):
        plot_histogram(sample_data, "City")


def test_boxplot_rejects_categorical_column(sample_data):
    with pytest.raises(TypeError, match="numerical column"):
        plot_boxplot(sample_data, "City")


def test_plot_rejects_unknown_column(sample_data):
    with pytest.raises(ValueError, match="does not exist"):
        plot_histogram(sample_data, "Unknown")


def test_plot_rejects_empty_dataframe():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="DataFrame is empty"):
        plot_histogram(df, "Age")


def test_plot_rejects_column_with_only_missing_values():
    df = pd.DataFrame({
        "Age": [None, None, None]
    })

    with pytest.raises(ValueError, match="no valid values"):
        plot_histogram(df, "Age")


def test_histogram_rejects_invalid_bins(sample_data):
    with pytest.raises(ValueError, match="positive integer"):
        plot_histogram(sample_data, "Age", bins=0)


# US7 - Scatter Plot
def test_plot_scatter(sample_data):
    fig = plot_scatter(sample_data, "Age", "Salary")

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].collections) == 1

    plt.close(fig)


def test_scatter_rejects_categorical_column(sample_data):
    with pytest.raises(TypeError, match="numerical"):
        plot_scatter(sample_data, "Age", "City")


# US7 - Correlation Heatmap
def test_plot_correlation_heatmap(sample_data):
    fig = plot_correlation_heatmap(sample_data)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2

    plt.close(fig)


def test_heatmap_requires_two_numerical_columns():
    df = pd.DataFrame({
        "Age": [20, 25, 30],
        "City": ["Tangier", "Rabat", "Casa"],
    })

    with pytest.raises(ValueError, match="two numerical columns"):
        plot_correlation_heatmap(df)


# US7 - Pairplot
def test_plot_pairplot(sample_data):
    fig = plot_pairplot(sample_data, ["Age", "Salary"])

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 6

    plt.close(fig)


def test_pairplot_rejects_categorical_column(sample_data):
    with pytest.raises(TypeError, match="numerical"):
        plot_pairplot(sample_data, ["Age", "City"])


def test_pairplot_requires_two_columns(sample_data):
    with pytest.raises(ValueError, match="two columns"):
        plot_pairplot(sample_data, ["Age"])



# US30 - Regression plots

@pytest.fixture
def regression_data():
    X = [1, 2, 3, 4, 5]
    y_true = [2, 4, 6, 8, 10]
    y_pred = [2.2, 3.8, 6.1, 7.9, 9.8]

    return X, y_true, y_pred


def test_plot_regression_fit(regression_data):
    X, y_true, y_pred = regression_data

    fig = plot_regression_fit(
        X,
        y_true,
        y_pred,
        feature_name="Study hours",
    )

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].collections) == 1
    assert len(fig.axes[0].lines) == 1

    plt.close(fig)


def test_plot_regression_fit_accepts_dataframe(regression_data):
    X, y_true, y_pred = regression_data

    fig = plot_regression_fit(
        pd.DataFrame({"Study hours": X}),
        y_true,
        y_pred,
    )

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_plot_regression_fit_rejects_multiple_features(regression_data):
    _, y_true, y_pred = regression_data
    X = [[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]]

    with pytest.raises(ValueError, match="exactly one feature"):
        plot_regression_fit(X, y_true, y_pred)


def test_plot_residuals(regression_data):
    _, y_true, y_pred = regression_data

    fig = plot_residuals(y_true, y_pred)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].collections) == 1
    assert len(fig.axes[0].lines) == 1

    plt.close(fig)


def test_plot_predicted_vs_actual(regression_data):
    _, y_true, y_pred = regression_data

    fig = plot_predicted_vs_actual(y_true, y_pred)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    assert len(fig.axes[0].collections) == 1
    assert len(fig.axes[0].lines) == 1

    plt.close(fig)


def test_regression_plots_reject_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        plot_residuals([1, 2, 3], [1, 2])


def test_regression_plots_reject_non_numerical_values():
    with pytest.raises(TypeError, match="numerical"):
        plot_predicted_vs_actual([1, 2, "abc"], [1, 2, 3])


def test_regression_plots_reject_insufficient_samples():
    with pytest.raises(ValueError, match="At least two samples"):
        plot_residuals([1], [1])


def test_regression_fit_rejects_different_X_length(regression_data):
    _, y_true, y_pred = regression_data

    with pytest.raises(ValueError, match="same length"):
        plot_regression_fit([1, 2, 3], y_true, y_pred)


# US32 - Cluster plot (PCA to 2D)

@pytest.fixture
def cluster_data():
    X = [
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [8, 9, 10],
        [9, 10, 11],
        [10, 11, 12],
    ]

    labels = [0, 0, 0, 1, 1, 1]

    return X, labels


def test_plot_clusters_pca(cluster_data):
    X, labels = cluster_data

    fig = plot_clusters_pca(X, labels)

    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1

    # Two clusters must produce two scatter groups.
    assert len(fig.axes[0].collections) == 2

    assert "PC1" in fig.axes[0].get_xlabel()
    assert "PC2" in fig.axes[0].get_ylabel()

    plt.close(fig)


def test_plot_clusters_pca_accepts_dataframe(cluster_data):
    X, labels = cluster_data

    X = pd.DataFrame(X, columns=["Feature1", "Feature2", "Feature3"])

    fig = plot_clusters_pca(X, labels)

    assert isinstance(fig, Figure)

    plt.close(fig)


def test_plot_clusters_pca_rejects_non_numerical_data():
    X = [
        [1, 2],
        [3, "abc"],
        [4, 5],
    ]

    labels = [0, 0, 1]

    with pytest.raises(TypeError, match="numerical"):
        plot_clusters_pca(X, labels)


def test_plot_clusters_pca_rejects_insufficient_features():
    X = [[1], [2], [3]]
    labels = [0, 0, 1]

    with pytest.raises(ValueError, match="at least two features"):
        plot_clusters_pca(X, labels)


def test_plot_clusters_pca_rejects_different_lengths(cluster_data):
    X, _ = cluster_data

    labels = [0, 0, 1]

    with pytest.raises(ValueError, match="same length"):
        plot_clusters_pca(X, labels)


def test_plot_clusters_pca_rejects_missing_values():
    X = [
        [1, 2],
        [3, float("nan")],
        [4, 5],
    ]

    labels = [0, 0, 1]

    with pytest.raises(ValueError, match="finite"):
        plot_clusters_pca(X, labels)


def test_plot_clusters_pca_rejects_missing_labels():
    X = [[1, 2], [3, 4], [5, 6]]
    labels = [0, None, 1]

    with pytest.raises(ValueError, match="missing values"):
        plot_clusters_pca(X, labels)


def test_plot_clusters_pca_rejects_infinite_values():
    X = [[1, 2], [3, float("inf")], [5, 6]]
    labels = [0, 0, 1]

    with pytest.raises(ValueError, match="finite"):
        plot_clusters_pca(X, labels)