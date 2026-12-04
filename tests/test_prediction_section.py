"""UI tests for components/prediction_section.py and pages/9_Predict.py."""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from core.clustering import build_kmeans_pipeline, fit_clusters
from core.model_io import model_to_bytes
from core.models import default_preprocessor

PAGE_PATH = Path(__file__).resolve().parent.parent / "pages" / "9_Predict.py"


def _fitted_iris_pipeline():
    X, y = load_iris(return_X_y=True, as_frame=True)
    pipe = Pipeline(
        [
            ("prep", default_preprocessor(X, scale=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    ).fit(X, y)
    return pipe, X


def _start_page(**session_values) -> AppTest:
    at = AppTest.from_file(PAGE_PATH, default_timeout=30)
    for key, value in session_values.items():
        at.session_state[key] = value
    at.run()
    return at


def test_predict_page_starts_cleanly_without_model_or_data():
    at = _start_page()

    assert not at.exception
    assert at.radio(key="predict_model_source").value == "Upload a .joblib file"


def test_predict_with_uploaded_joblib_and_csv():
    pipe, X = _fitted_iris_pipeline()
    raw_model = model_to_bytes(
        pipe, metadata={"task": "classification", "algorithm": "Logistic Regression"}
    )
    sample_csv = X.iloc[:5].to_csv(index=False).encode("utf-8")

    at = _start_page()
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")

    at.file_uploader(key="predict_model_file").upload("iris.joblib", raw_model).run()
    assert not at.exception
    assert any("Expected columns (4)" in info.value for info in at.info)

    at.file_uploader(key="predict_data_file").upload("new_iris.csv", sample_csv).run()
    assert not at.exception
    assert any("Generated 5 prediction(s)" in s.value for s in at.success)
    result_df = at.dataframe[0].value
    assert "prediction" in result_df.columns
    assert result_df["prediction"].tolist() == pipe.predict(X.iloc[:5]).tolist()


def test_predict_missing_columns_shows_clear_error():
    pipe, X = _fitted_iris_pipeline()
    raw_model = model_to_bytes(pipe)
    bad_csv = X.iloc[:3].drop(columns=["petal width (cm)"]).to_csv(index=False).encode("utf-8")

    at = _start_page()
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")

    at.file_uploader(key="predict_model_file").upload("iris.joblib", raw_model).run()
    at.file_uploader(key="predict_data_file").upload("bad.csv", bad_csv).run()

    assert not at.exception
    assert any("petal width (cm)" in err.value for err in at.error)


def test_predict_with_corrupted_joblib_shows_clear_error():
    at = _start_page()
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")

    at.file_uploader(key="predict_model_file").upload("broken.joblib", b"not-a-model").run()

    assert not at.exception
    assert any("could not be read" in err.value for err in at.error)


def test_predict_with_session_supervised_model():
    pipe, X = _fitted_iris_pipeline()
    sample_csv = X.iloc[:4].to_csv(index=False).encode("utf-8")

    at = _start_page(
        model=pipe,
        model_name="Logistic Regression",
        task="classification",
    )
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")

    at.radio(key="predict_model_source").set_value("Current supervised model").run()
    at.file_uploader(key="predict_data_file").upload("iris.csv", sample_csv).run()

    assert not at.exception
    assert any("Generated 4 prediction(s)" in s.value for s in at.success)


def test_predict_with_session_kmeans_model():
    X, _ = load_iris(return_X_y=True, as_frame=True)
    kmeans = build_kmeans_pipeline(X, {"n_clusters": 3})
    fit_result = fit_clusters(kmeans, X)
    clustering_state = {
        "pipeline": kmeans,
        "columns": list(X.columns),
        "params": {"n_clusters": 3},
        "labels": fit_result["labels"],
        "sizes": fit_result["sizes"],
        "centers": fit_result["centers"],
        "metrics": {"Silhouette": 0.45, "Inertia": fit_result["inertia"]},
    }
    sample_csv = X.iloc[:4].to_csv(index=False).encode("utf-8")

    at = _start_page(clustering=clustering_state)
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")

    at.radio(key="predict_model_source").set_value("Current K-Means model").run()
    at.file_uploader(key="predict_data_file").upload("iris.csv", sample_csv).run()

    assert not at.exception
    assert any("Generated 4 prediction(s)" in s.value for s in at.success)
    assert set(at.dataframe[0].value["prediction"]) <= {0, 1, 2}


def test_compatibility_warning_is_displayed_when_versions_differ():
    pipe, _ = _fitted_iris_pipeline()
    raw_model = model_to_bytes(pipe, metadata={"sklearn_version": "0.0.1"})

    at = _start_page()
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")

    at.file_uploader(key="predict_model_file").upload("old.joblib", raw_model).run()

    assert not at.exception
    assert any("0.0.1" in w.value for w in at.warning)
