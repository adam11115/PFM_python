import streamlit as st
import io

from core import state
from core.preprocessing import summarize
from core.visualization import (
    plot_histogram,
    plot_boxplot,
    plot_barplot,
    plot_scatter,
    plot_correlation_heatmap,
    plot_pairplot,
)
from core.ui import next_step, page_header, pipeline_tracker, require_data, setup_page


# ---------------------------------------------------------
# Helper - Display chart and provide PNG download
# ---------------------------------------------------------

def render_chart_with_download(fig, filename, key):
    """Display a compact Matplotlib figure with a PNG download button."""

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=200,
        bbox_inches="tight",
    )

    chart_bytes = buffer.getvalue()

    # Display the chart in a narrower central column.
    col_left, col_chart, col_right = st.columns([1, 2, 1])

    with col_chart:
        st.pyplot(
            fig,
            width="stretch",
            clear_figure=True,
        )

    st.download_button(
        label="Download chart (PNG)",
        data=chart_bytes,
        file_name=filename,
        mime="image/png",
        key=key,
    )


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------

setup_page("Explore", "explore")

page_header(
    "explore",
    "Explore",
    "Look at your data before you change it.",
)
pipeline_tracker()

df = require_data()

st.session_state[state.EXPLORED] = True

summary = summarize(df)

numeric_columns = summary["numeric_columns"]
categorical_columns = summary["categorical_columns"]


# ---------------------------------------------------------
# US5 - Dataset overview
# ---------------------------------------------------------

st.header("Dataset overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Rows", summary["n_rows"])
col2.metric("Columns", summary["n_cols"])
col3.metric("Duplicates", summary["n_duplicates"])
col4.metric("Missing values", summary["total_missing"])

total_cells = summary["n_rows"] * summary["n_cols"]

if total_cells > 0:
    missing_percentage = (
        summary["total_missing"] / total_cells
    ) * 100
else:
    missing_percentage = 0.0

st.caption(
    f"Missing data: {missing_percentage:.2f}% "
    f"of all dataset cells."
)

with st.expander("Dataset preview", expanded=True):
    st.dataframe(df.head(10), width="stretch")

with st.expander("Column information"):
    st.dataframe(
        summary["columns"],
        width="stretch",
        hide_index=True,
    )

if summary["numeric_stats"] is not None:
    with st.expander("Numerical statistics"):
        st.dataframe(
            summary["numeric_stats"],
            width="stretch",
        )

st.divider()


# ---------------------------------------------------------
# US6 - Univariate visualizations
# ---------------------------------------------------------

st.header("Univariate analysis")

if not numeric_columns and not categorical_columns:
    st.info("No columns are available for visualization.")

else:
    chart_type = st.radio(
        "Choose a visualization",
        ["Histogram", "Boxplot", "Barplot"],
        horizontal=True,
    )

    # Histogram
    if chart_type == "Histogram":
        if not numeric_columns:
            st.warning(
                "A histogram requires at least one numerical column."
            )
        else:
            selected_column = st.selectbox(
                "Select a numerical column",
                numeric_columns,
                key="histogram_column",
            )

            bins = st.slider(
                "Number of bins",
                min_value=5,
                max_value=100,
                value=20,
                key="histogram_bins",
            )

            try:
                fig = plot_histogram(
                    df,
                    selected_column,
                    bins=bins,
                )

                render_chart_with_download(
                    fig,
                    f"histogram_{selected_column}.png",
                    "download_histogram",
                )

            except (ValueError, TypeError) as error:
                st.warning(str(error))

    # Boxplot
    elif chart_type == "Boxplot":
        if not numeric_columns:
            st.warning(
                "A boxplot requires at least one numerical column."
            )
        else:
            selected_column = st.selectbox(
                "Select a numerical column",
                numeric_columns,
                key="boxplot_column",
            )

            try:
                fig = plot_boxplot(df, selected_column)

                render_chart_with_download(
                    fig,
                    f"boxplot_{selected_column}.png",
                    "download_boxplot",
                )

            except (ValueError, TypeError) as error:
                st.warning(str(error))

    # Barplot
    elif chart_type == "Barplot":
        if not categorical_columns:
            st.warning(
                "A barplot requires at least one categorical column."
            )
        else:
            selected_column = st.selectbox(
                "Select a categorical column",
                categorical_columns,
                key="barplot_column",
            )

            try:
                fig = plot_barplot(df, selected_column)

                render_chart_with_download(
                    fig,
                    f"barplot_{selected_column}.png",
                    "download_barplot",
                )

            except (ValueError, TypeError) as error:
                st.warning(str(error))

st.divider()


# ---------------------------------------------------------
# US7 - Bivariate and multivariate visualizations
# ---------------------------------------------------------

st.header("Bivariate and multivariate analysis")

if len(numeric_columns) < 2:
    st.info(
        "At least two numerical columns are required "
        "for scatter plots, correlation heatmaps and pairplots."
    )

else:
    analysis_type = st.radio(
        "Choose an analysis",
        [
            "Scatter plot",
            "Correlation heatmap",
            "Pairplot",
        ],
        horizontal=True,
    )

    # Scatter plot
    if analysis_type == "Scatter plot":
        col_x, col_y = st.columns(2)

        with col_x:
            x_column = st.selectbox(
                "X-axis",
                numeric_columns,
                index=0,
                key="scatter_x",
            )

        with col_y:
            y_column = st.selectbox(
                "Y-axis",
                numeric_columns,
                index=1,
                key="scatter_y",
            )

        if x_column == y_column:
            st.warning(
                "Select two different columns for the scatter plot."
            )
        else:
            try:
                fig = plot_scatter(df, x_column, y_column)

                render_chart_with_download(
                    fig,
                    f"scatter_{x_column}_{y_column}.png",
                    "download_scatter",
                )

            except (ValueError, TypeError) as error:
                st.warning(str(error))

    # Correlation heatmap
    elif analysis_type == "Correlation heatmap":
        st.write(
            "This heatmap shows the correlation between numerical "
            "variables."
        )

        try:
            fig = plot_correlation_heatmap(df)

            render_chart_with_download(
                fig,
                "correlation_heatmap.png",
                "download_heatmap",
            )

        except (ValueError, TypeError) as error:
            st.warning(str(error))

    # Pairplot
    elif analysis_type == "Pairplot":
        st.write(
            "Select at least two numerical columns to compare "
            "their distributions and relationships."
        )

        default_columns = numeric_columns[
            :min(4, len(numeric_columns))
        ]

        selected_columns = st.multiselect(
            "Select numerical columns",
            numeric_columns,
            default=default_columns,
            key="pairplot_columns",
        )

        if len(selected_columns) < 2:
            st.warning("Select at least two numerical columns.")

        else:
            if len(df) > 1000:
                st.caption(
                    "For performance, the pairplot uses a random "
                    "sample of 1,000 rows."
                )

                pairplot_df = df.sample(
                    n=1000,
                    random_state=42,
                )
            else:
                pairplot_df = df

            try:
                fig = plot_pairplot(
                    pairplot_df,
                    columns=selected_columns,
                )

                render_chart_with_download(
                    fig,
                    "pairplot.png",
                    "download_pairplot",
                )

            except (ValueError, TypeError) as error:
                st.warning(str(error))

st.divider()
next_step("pages/3_Preprocess.py", "Continue to Preprocess")