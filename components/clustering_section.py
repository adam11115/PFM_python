"""Streamlit section for the Clustering page: K-Means and elbow method (US22, US27).

All ML logic lives in ``core/clustering.py``, ``core/visualization.py`` and
``core/model_io.py``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core.workspace import output_panel

from components.chart_display import show_figure
from core.clustering import (
    KMEANS_DESCRIPTION,
    KMEANS_HYPERPARAMS,
    build_kmeans_pipeline,
    elbow_curve,
    evaluate_clustering,
    fit_clusters,
)
from core.model_io import model_to_bytes
from core.results_export import MIME_BINARY, MIME_CSV, dataframe_csv_bytes
from core.state import TARGET, TASK, get_clustering, get_df, mark_exported, record_experiment, set_clustering
from core.ui import empty_state
from core.visualization import plot_clusters_pca

MAX_ELBOW_K = 15


def _default_columns(df: pd.DataFrame) -> list[str]:
    """Select all columns by default, excluding the target if one was set."""
    columns = df.columns.tolist()
    target = st.session_state.get(TARGET)
    if target in columns and len(columns) > 1:
        return [col for col in columns if col != target]
    return columns


def _select_columns(df: pd.DataFrame) -> pd.DataFrame | None:
    """Let the user choose which columns K-Means should group on."""
    st.subheader("1. Columns for clustering")
    selected = st.multiselect(
        "Features to include",
        df.columns.tolist(),
        default=_default_columns(df),
        key="clustering_columns",
        help="Numeric and categorical columns are both accepted (prepared automatically).",
    )
    if not selected:
        st.warning("Select at least one column to continue.")
        return None
    return df[selected]


def _hyperparam_inputs(n_rows: int) -> dict:
    """Build the K-Means parameter controls from ``KMEANS_HYPERPARAMS``."""
    st.subheader("2. K-Means settings")
    st.caption(KMEANS_DESCRIPTION)

    params = {}
    left, right = st.columns(2)

    n_spec = KMEANS_HYPERPARAMS["n_clusters"]
    max_k = min(n_spec["max"], n_rows)
    default_k = min(n_spec["default"], max_k)
    with left:
        if max_k <= n_spec["min"]:
            st.number_input(
                "n_clusters (K)",
                min_value=n_spec["min"],
                max_value=n_spec["min"],
                value=n_spec["min"],
                disabled=True,
                key="clustering_hp_n_clusters",
                help=n_spec["help"],
            )
            params["n_clusters"] = n_spec["min"]
        else:
            params["n_clusters"] = st.slider(
                "n_clusters (K)",
                min_value=n_spec["min"],
                max_value=max_k,
                value=default_k,
                key="clustering_hp_n_clusters",
                help=n_spec["help"],
            )

        init_spec = KMEANS_HYPERPARAMS["init"]
        params["init"] = st.selectbox(
            "init",
            init_spec["options"],
            index=init_spec["options"].index(init_spec["default"]),
            key="clustering_hp_init",
            help=init_spec["help"],
        )

    with right:
        n_init_spec = KMEANS_HYPERPARAMS["n_init"]
        params["n_init"] = st.slider(
            "n_init",
            min_value=n_init_spec["min"],
            max_value=n_init_spec["max"],
            value=n_init_spec["default"],
            key="clustering_hp_n_init",
            help=n_init_spec["help"],
        )

        iter_spec = KMEANS_HYPERPARAMS["max_iter"]
        params["max_iter"] = st.slider(
            "max_iter",
            min_value=iter_spec["min"],
            max_value=iter_spec["max"],
            value=iter_spec["default"],
            step=10,
            key="clustering_hp_max_iter",
            help=iter_spec["help"],
        )

    return params


def _plot_elbow(curve: pd.DataFrame):
    """Plot inertia (elbow) and silhouette scores across values of K."""
    fig, (ax_inertia, ax_sil) = plt.subplots(1, 2, figsize=(10, 4))

    ax_inertia.plot(curve["k"], curve["inertia"], marker="o", color="#15253C")
    ax_inertia.set_title("Elbow curve (Inertia)")
    ax_inertia.set_xlabel("Number of clusters (K)")
    ax_inertia.set_ylabel("Inertia (lower = tighter)")
    ax_inertia.set_xticks(curve["k"])

    valid_sil = curve.dropna(subset=["silhouette"])
    ax_sil.plot(valid_sil["k"], valid_sil["silhouette"], marker="o", color="#0A7F80")
    ax_sil.set_title("Silhouette score")
    ax_sil.set_xlabel("Number of clusters (K)")
    ax_sil.set_ylabel("Silhouette (higher = better)")
    ax_sil.set_xticks(curve["k"])

    fig.tight_layout()
    return fig


def _render_elbow_section(X: pd.DataFrame, params: dict) -> None:
    """Optional elbow & silhouette helper to guide the choice of K."""
    st.subheader("3. Find the best K (elbow method)")
    max_limit = min(MAX_ELBOW_K, len(X))

    if max_limit <= 2:
        max_k = max_limit
        st.caption(f"Testing K from 1 to {max_k}.")
    else:
        max_k = st.slider(
            "Maximum K to test",
            min_value=2,
            max_value=max_limit,
            value=min(10, max_limit),
            key="clustering_elbow_max_k",
        )

    if st.button("Compute elbow curve", key="clustering_elbow_btn"):
        try:
            with st.spinner("Testing values of K..."):
                curve = elbow_curve(
                    X,
                    range(1, max_k + 1),
                    params=params,
                    with_silhouette=True,
                )
        except (ValueError, TypeError) as error:
            st.error(str(error))
            return

        fig = _plot_elbow(curve)
        show_figure(fig, "K-Means elbow and silhouette curves")
        plt.close(fig)

        valid_sil = curve.dropna(subset=["silhouette"])
        if not valid_sil.empty:
            best_k = int(valid_sil.loc[valid_sil["silhouette"].idxmax(), "k"])
            best_sil = float(valid_sil["silhouette"].max())
            st.info(
                f"Best silhouette score: **K = {best_k}** ({best_sil:.3f}). "
                "Also look for the bend in the inertia curve."
            )

        with st.expander("Elbow table"):
            st.dataframe(curve.round(4), hide_index=True)


def _with_cluster_column(df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Return a copy of ``df`` with a non-colliding ``cluster`` column."""
    result = df.copy()
    name = "cluster"
    number = 2
    while name in result.columns:
        name = f"cluster_{number}"
        number += 1
    result[name] = labels.reindex(result.index)
    return result


def _render_run_section(X: pd.DataFrame, params: dict) -> None:
    """Run K-Means and save the fitted pipeline and results to shared state."""
    st.subheader("4. Run K-Means")
    if st.button("Run K-Means", type="primary", key="clustering_run_btn"):
        try:
            pipeline = build_kmeans_pipeline(X, params)
            with st.spinner("Clustering..."):
                fit_result = fit_clusters(pipeline, X)
                try:
                    metrics = evaluate_clustering(pipeline, X)
                except ValueError:
                    metrics = {"Silhouette": None, "Inertia": fit_result["inertia"]}
        except ValueError as error:
            st.error(str(error))
            return
        except Exception as error:
            st.error(f"Clustering failed: {error}")
            return

        set_clustering(
            {
                "pipeline": pipeline,
                "columns": X.columns.tolist(),
                "params": dict(params),
                "labels": fit_result["labels"],
                "sizes": fit_result["sizes"],
                "centers": fit_result["centers"],
                "metrics": metrics,
            }
        )
        st.session_state[TASK] = "clustering"
        record_experiment("K-Means", params, "clustering", metrics)
        with output_panel():
            st.success(
                f"K-Means trained with K = {params['n_clusters']} clusters. "
                "Details are on the Results page."
            )

            silhouette = metrics.get("Silhouette")
            summary = {
                "Silhouette": f"{silhouette:.4f}" if silhouette is not None else "N/A",
                "Inertia": f"{metrics['Inertia']:.2f}",
            }
            st.table(pd.DataFrame.from_dict(summary, orient="index", columns=["Value"]))
    elif get_clustering() is not None:
        existing = get_clustering()
        st.info(
            f"A K-Means model (K = {existing['params']['n_clusters']}) is already trained. "
            "Details are on the Results page, or run again to replace it."
        )


def _render_downloads(labeled_df: pd.DataFrame, result: dict) -> None:
    """Offer CSV export of labeled rows and joblib export of the pipeline."""
    st.markdown("**Downloads**")
    csv_bytes = dataframe_csv_bytes(labeled_df)
    model_bytes = model_to_bytes(
        result["pipeline"],
        metadata={
            "task": "clustering",
            "algorithm": "K-Means",
            "n_clusters": result["params"]["n_clusters"],
            "metrics": result["metrics"],
        },
    )
    left, right = st.columns(2)
    with left:
        st.download_button(
            "Download clustered data (CSV)",
            data=csv_bytes,
            file_name="clustered_dataset.csv",
            mime=MIME_CSV,
            key="clustering_download_csv",
            on_click=mark_exported,
            width="stretch",
        )
    with right:
        st.download_button(
            "Download K-Means model (.joblib)",
            data=model_bytes,
            file_name="kmeans_model.joblib",
            mime=MIME_BINARY,
            key="clustering_download_model",
            on_click=mark_exported,
            width="stretch",
        )


def render_clustering_results(df: pd.DataFrame | None = None) -> None:
    """Display clustering metrics, cluster summary, 2D PCA plot and downloads."""
    df = df if df is not None else get_df()
    result = get_clustering()
    if df is None or result is None:
        empty_state(
            "No clustering model yet",
            "Run K-Means on the Model page to see its results here.",
        )
        return

    st.subheader("Clustering metrics")
    columns = result["columns"]
    st.caption(
        f"K = {result['params']['n_clusters']} on "
        f"{len(columns)} column(s): {', '.join(columns)}."
    )

    metrics = result["metrics"]
    silhouette = metrics.get("Silhouette")
    c1, c2 = st.columns(2)
    c1.metric(
        "Silhouette score",
        f"{silhouette:.4f}" if silhouette is not None else "N/A",
        help="Between -1 and 1; higher means tighter, better-separated clusters.",
    )
    c2.metric(
        "Inertia",
        f"{metrics['Inertia']:.2f}",
        help="Sum of squared distances to the closest cluster center (lower = tighter).",
    )
    if silhouette is None:
        st.caption("Silhouette requires at least 2 clusters and fewer clusters than rows.")

    sizes_df = result["sizes"].rename_axis("cluster").reset_index(name="rows")
    left, right = st.columns(2)
    with left:
        st.markdown("**Cluster sizes**")
        st.dataframe(sizes_df, hide_index=True)
    with right:
        st.markdown("**Cluster centers (prepared space)**")
        st.dataframe(result["centers"].round(4), hide_index=True)

    st.markdown("**Clusters in 2D (PCA)**")
    try:
        prepared = result["pipeline"][:-1].transform(df[columns])
        fig = plot_clusters_pca(prepared, result["labels"])
        show_figure(fig, "K-Means clusters projected with PCA")
        plt.close(fig)
    except (ValueError, TypeError) as error:
        st.info(f"2D PCA plot unavailable: {error}")

    labeled_df = _with_cluster_column(df, result["labels"])
    with st.expander("Preview data with cluster labels"):
        st.dataframe(labeled_df.head(20))

    _render_downloads(labeled_df, result)


def render_clustering_section() -> None:
    """Render the Clustering setup and training workflow on the Model page."""
    df = get_df()
    if df is None:
        empty_state(
            "No dataset yet",
            "Import a dataset on the Data page before running K-Means.",
        )
        return

    if len(df) < 2:
        st.warning("Clustering requires at least 2 rows.")
        return

    X = _select_columns(df)
    if X is None:
        return

    params = _hyperparam_inputs(len(X))
    _render_elbow_section(X, params)
    _render_run_section(X, params)
