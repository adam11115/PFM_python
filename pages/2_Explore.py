import io

import plotly.express as px
import streamlit as st

from core.workspace import output_panel

from components.chart_display import show_figure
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
from core.ui import next_step, page_header, require_data


# ---------------------------------------------------------
# Helper - Display chart and provide PNG download
# ---------------------------------------------------------

def render_chart_with_download(fig, filename, key, *, show=True):
    """Display a compact Matplotlib figure with a PNG download button."""

    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=200,
        bbox_inches="tight",
    )

    chart_bytes = buffer.getvalue()

    if show:
        show_figure(fig, filename.removesuffix(".png").replace("_", " "))
    else:
        import matplotlib.pyplot as plt
        plt.close(fig)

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

page_header(
    "Explore data",
    "Review data quality, distributions and relationships before preparing the dataset.",
)

dataset = require_data()
st.session_state[state.EXPLORED] = True


def reset_filter():
    st.session_state["explore_group"] = None
    st.session_state["explore_selection"] = []


def clear_selection():
    st.session_state["explore_selection"] = []


with st.container():
    with st.container(border=True):
        st.subheader("Filters")
        groupable = [
            column for column in dataset
            if 1 < dataset[column].nunique(dropna=True) <= 30
        ]
        group = st.selectbox(
            "Group by column", groupable, index=None, key="explore_group",
            placeholder="Select a category", on_change=clear_selection,
        )
        selected = []
        if group is not None:
            selected = st.multiselect(
                "Show only these groups", dataset[group].dropna().unique().tolist(),
                key="explore_selection", format_func=str,
            )
        st.button(
            "Reset selection", disabled=group is None, on_click=reset_filter,
            icon=":material/restart_alt:",
        )
        df = dataset.loc[dataset[group].isin(selected)] if selected else dataset
        st.caption(f"{len(df):,} of {len(dataset):,} rows in view")

summary = summarize(df)

with output_panel():
    preview, columns, statistics = st.tabs(["Filtered preview", "Columns", "Statistics"])
    with preview:
        st.caption(f"{len(df):,} of {len(dataset):,} rows in view")
        st.dataframe(df.head(50), hide_index=True)
    with columns:
        st.dataframe(summary["columns"], hide_index=True)
    with statistics:
        if summary["numeric_stats"] is not None:
            st.dataframe(summary["numeric_stats"])
        else:
            st.caption("No numerical columns in the current view.")


numeric_columns = summary["numeric_columns"]
categorical_columns = summary["categorical_columns"]


# ---------------------------------------------------------
# US5 - Dataset overview
# ---------------------------------------------------------

with st.container():
    profile_tab, distribution_tab, relationship_tab = st.tabs(
        ["Dataset profile", "Distributions", "Relationships"]
    )

    with profile_tab:
        st.subheader("Dataset profile")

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

    with distribution_tab:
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

    # ---------------------------------------------------------
    # US7 - Bivariate and multivariate visualizations
    # ---------------------------------------------------------

    with relationship_tab:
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
                        sample = df.sample(5000, random_state=42) if len(df) > 5000 else df
                        if len(sample) != len(df):
                            st.caption("The scatter plot displays a sample of 5,000 filtered rows.")
                        plot_data = sample[[x_column, y_column]].copy()
                        hue = None
                        if group is not None:
                            hue = "Group"
                            while hue in plot_data:
                                hue += " "
                            plot_data[hue] = sample[group].map(str)
                        interactive = px.scatter(plot_data, x=x_column, y=y_column, color=hue)
                        interactive.update_layout(paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=12, b=12))
                        st.plotly_chart(interactive, key="filtered_scatter", alt="Scatter plot of the filtered rows")
                        fig = plot_scatter(sample, x_column, y_column)
                        render_chart_with_download(
                            fig,
                            f"scatter_{x_column}_{y_column}.png",
                            "download_scatter",
                            show=False,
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

next_step("pages/3_Preprocess.py", "Continue to Preprocess")
