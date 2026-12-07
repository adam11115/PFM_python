"""UI tests for components/clustering_section.py and clustering inside pages/4_Model.py."""

import io
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris
from streamlit.testing.v1 import AppTest

from core.model_io import load_model


def _app():
    from components.clustering_section import render_clustering_section
    from core.state import init_state

    init_state()
    render_clustering_section()


def _start(df: pd.DataFrame | None = None, target: str | None = None) -> AppTest:
    at = AppTest.from_function(_app, default_timeout=30)
    if df is not None:
        at.session_state["df"] = df
        at.session_state["df_raw"] = df
    if target is not None:
        at.session_state["target"] = target
    at.run()
    return at


def test_starts_without_dataset():
    at = _start()

    assert not at.exception
    assert not at.multiselect


def test_small_dataset_shows_warning_without_crashing():
    at = _start(pd.DataFrame({"a": [1.0]}))

    assert not at.exception
    assert any("at least 2 rows" in w.value for w in at.warning)


def test_default_columns_exclude_target_and_show_hyperparams():
    df = load_iris(as_frame=True).frame
    at = _start(df, target="target")

    assert not at.exception
    selected = at.multiselect(key="clustering_columns").value
    assert "target" not in selected
    assert len(selected) == 4
    assert at.slider(key="clustering_hp_n_clusters").value == 3
    assert at.selectbox(key="clustering_hp_init").value == "k-means++"


def test_empty_column_selection_shows_warning():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
    at = _start(df)
    at.multiselect(key="clustering_columns").set_value([]).run()

    assert not at.exception
    assert any("at least one column" in w.value for w in at.warning)


def test_elbow_curve_computes_and_suggests_k():
    df = load_iris(as_frame=True).frame.drop(columns=["target"])
    at = _start(df)
    at.slider(key="clustering_elbow_max_k").set_value(5).run()
    at.button(key="clustering_elbow_btn").click().run()

    assert not at.exception
    assert any("Best silhouette score" in info.value for info in at.info)
    assert len(at.dataframe) == 1
    assert at.dataframe[0].value["k"].tolist() == [1, 2, 3, 4, 5]


def test_two_row_dataset_handles_small_k_bounds():
    df = pd.DataFrame({"a": [1.0, 5.0], "b": [2.0, 6.0]})
    at = _start(df)
    at.button(key="clustering_elbow_btn").click().run()

    assert not at.exception
    assert at.dataframe[0].value["k"].tolist() == [1, 2]


def test_run_kmeans_saves_state_and_renders_results():
    df = load_iris(as_frame=True).frame.drop(columns=["target"])
    at = _start(df)
    at.button(key="clustering_run_btn").click().run()

    assert not at.exception
    assert any("K = 3" in s.value for s in at.success)

    saved = at.session_state["clustering"]
    assert saved is not None
    assert saved["columns"] == list(df.columns)
    assert len(saved["labels"]) == 150
    assert saved["sizes"].sum() == 150
    assert 0.3 < saved["metrics"]["Silhouette"] < 0.6

    metric_labels = {m.label: m.value for m in at.metric}
    assert "Silhouette score" in metric_labels
    assert "Inertia" in metric_labels


def test_run_kmeans_single_feature_handles_pca_gracefully():
    df = pd.DataFrame({"a": [1.0, 1.5, 2.0, 10.0, 10.5, 11.0]})
    at = _start(df)
    at.slider(key="clustering_hp_n_clusters").set_value(2).run()
    at.button(key="clustering_run_btn").click().run()

    assert not at.exception
    assert at.session_state["clustering"] is not None
    assert any("2D PCA plot unavailable" in info.value for info in at.info)


def test_run_kmeans_two_rows_shows_na_silhouette():
    df = pd.DataFrame({"a": [1.0, 5.0], "b": [2.0, 6.0]})
    at = _start(df)
    at.button(key="clustering_run_btn").click().run()

    assert not at.exception
    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Silhouette score"] == "N/A"


def test_exported_kmeans_model_from_state_can_be_reloaded():
    from core.model_io import model_to_bytes

    df = load_iris(as_frame=True).frame.drop(columns=["target"])
    at = _start(df)
    at.button(key="clustering_run_btn").click().run()

    saved = at.session_state["clustering"]
    raw = model_to_bytes(
        saved["pipeline"],
        metadata={"task": "clustering", "algorithm": "K-Means"},
    )
    loaded = load_model(io.BytesIO(raw))

    assert loaded["metadata"]["task"] == "clustering"
    assert (loaded["model"].predict(df) == saved["labels"].to_numpy()).all()


def test_model_page_supports_clustering_without_split():
    page_path = Path(__file__).resolve().parent.parent / "pages" / "4_Model.py"
    df = load_iris(as_frame=True).frame.drop(columns=["target"])
    at = AppTest.from_file(page_path, default_timeout=30)
    at.session_state["df"] = df
    at.session_state["df_raw"] = df
    at.run()

    assert not at.exception
    assert at.radio[0].options == ["classification", "regression", "clustering"]
    assert any("No train/test split yet" in w.value for w in at.warning)

    at.radio[0].set_value("clustering").run()
    assert not at.exception
    at.button(key="clustering_run_btn").click().run()

    assert not at.exception
    assert at.session_state["clustering"] is not None
    assert len(at.session_state["clustering"]["labels"]) == 150
