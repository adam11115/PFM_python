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
)
from core.visualization import (
    plot_histogram,
    plot_boxplot,
    plot_barplot,
    plot_scatter,
    plot_correlation_heatmap,
    plot_pairplot,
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