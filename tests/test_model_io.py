"""Unit tests for core/model_io.py (US35)."""

import io

import joblib
import pandas as pd
import pytest
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from core import model_io
from core.clustering import build_kmeans_pipeline, fit_clusters
from core.model_io import (
    compatibility_warnings,
    load_model,
    model_to_bytes,
    save_model,
)
from core.models import default_preprocessor


@pytest.fixture(scope="module")
def iris():
    return load_iris(return_X_y=True, as_frame=True)


@pytest.fixture(scope="module")
def fitted(iris):
    X, y = iris
    model = Pipeline(
        [
            ("prep", default_preprocessor(X, scale=True)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    return model.fit(X, y)


def test_a_saved_model_predicts_exactly_like_the_original(fitted, iris, tmp_path):
    X, _ = iris
    path = tmp_path / "model.joblib"
    save_model(fitted, path)
    loaded = load_model(path)

    assert (loaded["model"].predict(X) == fitted.predict(X)).all()


def test_bytes_round_trip_for_a_download(fitted, iris):
    X, _ = iris
    loaded = load_model(io.BytesIO(model_to_bytes(fitted)))

    assert (loaded["model"].predict(X) == fitted.predict(X)).all()


def test_an_uploaded_file_object_with_a_name_is_accepted(fitted, iris):
    X, _ = iris
    upload = io.BytesIO(model_to_bytes(fitted))
    upload.name = "my_model.joblib"

    assert (load_model(upload)["model"].predict(X) == fitted.predict(X)).all()


def test_metadata_has_automatic_and_user_entries(fitted, iris, tmp_path):
    X, _ = iris
    given = {"task": "classification", "algorithm": "Logistic Regression"}
    info = save_model(fitted, tmp_path / "m.joblib", given)
    stored = load_model(tmp_path / "m.joblib")["metadata"]

    assert stored == info
    assert stored["task"] == "classification"
    assert stored["algorithm"] == "Logistic Regression"
    assert stored["features"] == list(X.columns)
    assert {"created", "sklearn_version", "pandas_version"} <= stored.keys()


def test_a_clustering_pipeline_can_be_saved_too(iris, tmp_path):
    X, _ = iris
    pipe = build_kmeans_pipeline(X, {"n_clusters": 3})
    result = fit_clusters(pipe, X)
    save_model(pipe, tmp_path / "kmeans.joblib", {"task": "clustering"})
    loaded = load_model(tmp_path / "kmeans.joblib")["model"]

    assert (loaded.predict(X) == result["labels"].to_numpy()).all()


def test_an_unfitted_model_cannot_be_saved(iris, tmp_path):
    X, _ = iris
    unfitted = Pipeline(
        [("prep", default_preprocessor(X, True)), ("m", LogisticRegression())]
    )

    with pytest.raises(ValueError, match="not fitted"):
        save_model(unfitted, tmp_path / "m.joblib")


def test_something_that_is_not_a_model_cannot_be_saved(tmp_path):
    with pytest.raises(ValueError, match="scikit-learn"):
        save_model("hello", tmp_path / "m.joblib")


def test_metadata_must_be_a_dictionary(fitted, tmp_path):
    with pytest.raises(ValueError, match="dictionary"):
        save_model(fitted, tmp_path / "m.joblib", ["not", "a", "dict"])


def test_the_extension_is_checked_when_saving_and_loading(fitted, tmp_path):
    with pytest.raises(ValueError, match=".joblib"):
        save_model(fitted, tmp_path / "model.pkl")
    with pytest.raises(ValueError, match=".joblib"):
        load_model(tmp_path / "model.pkl")
    upload = io.BytesIO(b"x")
    upload.name = "model.txt"
    with pytest.raises(ValueError, match=".joblib"):
        load_model(upload)


def test_a_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_model(tmp_path / "nothing.joblib")


def test_a_corrupted_file_gives_a_clear_error(tmp_path):
    path = tmp_path / "broken.joblib"
    path.write_bytes(b"this is not a joblib file")

    with pytest.raises(ValueError, match="could not be read"):
        load_model(path)


def test_a_joblib_file_from_elsewhere_is_refused(tmp_path):
    path = tmp_path / "other.joblib"
    joblib.dump({"hello": "world"}, path)

    with pytest.raises(ValueError, match="not saved by this application"):
        load_model(path)


def test_a_model_saved_by_a_newer_version_is_refused(fitted, tmp_path):
    path = tmp_path / "future.joblib"
    joblib.dump(
        {"format_version": model_io.FORMAT_VERSION + 1, "model": fitted, "metadata": {}},
        path,
    )

    with pytest.raises(ValueError, match="newer version"):
        load_model(path)


def test_no_warning_when_the_environment_is_the_same(fitted):
    metadata = model_io.build_metadata(fitted)

    assert compatibility_warnings(metadata) == []


def test_warnings_when_library_versions_differ():
    messages = compatibility_warnings(
        {"sklearn_version": "0.0.1", "pandas_version": "0.0.1"}
    )

    assert len(messages) == 2
    assert "scikit-learn 0.0.1" in messages[0]
    assert "pandas 0.0.1" in messages[1]


def test_missing_version_information_gives_no_warning():
    assert compatibility_warnings({}) == []

def test_a_bare_pipeline_file_is_accepted(fitted, iris, tmp_path):
    X, _ = iris
    path = tmp_path / "exported.joblib"
    joblib.dump(fitted, path)  # what the Export page writes: no metadata
    loaded = load_model(path)

    assert (loaded["model"].predict(X) == fitted.predict(X)).all()
    assert loaded["metadata"] == {"features": list(X.columns)}


def test_a_bare_pipeline_can_come_from_bytes(fitted, iris):
    X, _ = iris
    buffer = io.BytesIO()
    joblib.dump(fitted, buffer)
    loaded = load_model(io.BytesIO(buffer.getvalue()))

    assert (loaded["model"].predict(X) == fitted.predict(X)).all()
    assert compatibility_warnings(loaded["metadata"]) == []


def test_an_unfitted_bare_model_is_refused(iris, tmp_path):
    X, _ = iris
    path = tmp_path / "unfitted.joblib"
    joblib.dump(
        Pipeline([("prep", default_preprocessor(X, True)), ("m", LogisticRegression())]),
        path,
    )

    with pytest.raises(ValueError, match="not fitted"):
        load_model(path)


def test_a_bare_object_that_is_not_a_model_is_refused(tmp_path):
    path = tmp_path / "text.joblib"
    joblib.dump("hello", path)

    with pytest.raises(ValueError, match="not saved by this application"):
        load_model(path)