
"""Univariate data visualization functions.

This module contains no Streamlit UI code.
Each function returns a Matplotlib Figure.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pandas.api.types import is_numeric_dtype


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