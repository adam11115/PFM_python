
"""Univariate data visualization functions.

This module contains no Streamlit UI code.
Each function returns a Matplotlib Figure.
"""

import pandas as pd
import matplotlib.pyplot as plt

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
