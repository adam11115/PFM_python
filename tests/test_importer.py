"""Tests for the import interface (core/importer.py), using Streamlit's AppTest."""

import functools
import http.server
import threading

import pandas as pd
import pytest
from sklearn import datasets
from sklearn.utils import Bunch
from streamlit.testing.v1 import AppTest


def _app():
    import streamlit as st

    from core.importer import dataset_importer, dataset_overview
    from core.state import init_state

    init_state()
    if dataset_importer():
        st.rerun()
    dataset_overview()


def _start() -> AppTest:
    at = AppTest.from_function(_app, default_timeout=30)
    at.run()
    return at


def _choose(at: AppTest, source: str) -> None:
    at.radio(key="import_source").set_value(source).run()


@pytest.fixture
def server(tmp_path):
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(tmp_path))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()
    httpd.server_close()


def test_page_starts_without_dataset():
    at = _start()

    assert not at.exception
    assert any("No dataset loaded yet" in info.value for info in at.info)


def test_sample_dataset_is_stored_in_the_session():
    at = _start()
    _choose(at, "Sample dataset")
    at.selectbox(key="import_sample").select("iris")
    at.button(key="import_sample_btn").click().run()

    assert not at.exception
    assert at.session_state["df"].shape == (150, 5)
    assert at.session_state["df_raw"].shape == (150, 5)
    assert at.session_state["source_name"] == "sample: iris"
    assert at.session_state["target"] is None
    assert at.session_state["history"] == []


def test_overview_shows_the_dataset_figures():
    at = _start()
    _choose(at, "Sample dataset")
    at.selectbox(key="import_sample").select("wine")
    at.button(key="import_sample_btn").click().run()

    metrics = {metric.label: metric.value for metric in at.metric}

    assert metrics["Rows"] == "178"
    assert metrics["Columns"] == "14"
    assert metrics["Missing values"] == "0"


def test_overview_shows_numeric_describe_stats():
    at = _start()
    _choose(at, "Sample dataset")
    at.selectbox(key="import_sample").select("iris")
    at.button(key="import_sample_btn").click().run()

    assert not at.exception
    # columns table + numeric describe() table + first rows preview
    assert len(at.dataframe) == 3
    describe_df = at.dataframe[1].value
    assert "mean" in describe_df.index
    assert "sepal length (cm)" in describe_df.columns


def test_new_dataset_replaces_the_previous_one():
    at = _start()
    _choose(at, "Sample dataset")
    at.selectbox(key="import_sample").select("iris")
    at.button(key="import_sample_btn").click().run()
    at.selectbox(key="import_sample").select("wine")
    at.button(key="import_sample_btn").click().run()

    assert at.session_state["df"].shape == (178, 14)
    assert at.session_state["source_name"] == "sample: wine"


def test_bad_link_shows_an_error_and_keeps_the_dataset():
    at = _start()
    _choose(at, "Sample dataset")
    at.button(key="import_sample_btn").click().run()
    _choose(at, "Web link")
    at.text_input(key="import_url").set_value("ftp://example.com/a.csv").run()
    at.button(key="import_url_btn").click().run()

    assert any("http" in error.value for error in at.error)
    assert at.session_state["source_name"].startswith("sample:")


def test_link_button_is_disabled_without_a_link():
    at = _start()
    _choose(at, "Web link")

    assert at.button(key="import_url_btn").disabled


def test_dataset_from_a_link(server):
    base, folder = server
    (folder / "data.csv").write_text("nom;age\nSara;23\nAli;31\n", encoding="utf-8")
    at = _start()
    _choose(at, "Web link")
    at.text_input(key="import_url").set_value(f"{base}/data.csv").run()
    at.button(key="import_url_btn").click().run()

    assert not at.exception
    assert at.session_state["df"].shape == (2, 2)
    assert at.session_state["source_name"] == f"{base}/data.csv"


def test_link_without_extension_uses_the_chosen_type(server):
    base, folder = server
    (folder / "export").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    at = _start()
    _choose(at, "Web link")
    at.text_input(key="import_url").set_value(f"{base}/export").run()
    at.selectbox(key="import_url_type").select("csv")
    at.button(key="import_url_btn").click().run()

    assert at.session_state["df"].shape == (2, 2)


def test_openml_dataset(monkeypatch):
    frame = pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]})
    monkeypatch.setattr(
        datasets,
        "fetch_openml",
        lambda **kwargs: Bunch(frame=frame, target_names=["y"]),
    )
    at = _start()
    _choose(at, "OpenML")
    at.text_input(key="import_openml").set_value("titanic").run()
    at.button(key="import_openml_btn").click().run()

    assert not at.exception
    assert at.session_state["df"].shape == (3, 2)
    assert at.session_state["source_name"] == "OpenML: titanic"


def test_openml_error_is_shown(monkeypatch):
    def fail(**kwargs):
        raise OSError("offline")

    monkeypatch.setattr(datasets, "fetch_openml", fail)
    at = _start()
    _choose(at, "OpenML")
    at.text_input(key="import_openml").set_value("titanic").run()
    at.button(key="import_openml_btn").click().run()

    assert any("Could not load the OpenML dataset" in e.value for e in at.error)
    assert at.session_state["df"] is None


def test_uploaded_file():
    at = _start()
    if not hasattr(at, "file_uploader"):
        pytest.skip("This Streamlit version cannot simulate file uploads.")
    at.file_uploader(key="import_file").upload(
        "clients.csv", "nom;age;ville\nSara;23;Tétouan\nAli;31;Tanger\n".encode("utf-8")
    ).run()
    at.button(key="import_file_btn").click().run()

    assert not at.exception
    assert at.session_state["df"].shape == (2, 3)
    assert at.session_state["source_name"] == "clients.csv"
    assert at.session_state["df"].loc[0, "ville"] == "Tétouan"