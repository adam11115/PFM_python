"""Unit tests for load_from_url and load_openml (no real internet needed)."""

import functools
import http.server
import threading

import pandas as pd
import pytest
from sklearn import datasets
from sklearn.utils import Bunch

from core import data_loader
from core.data_loader import load_from_url, load_openml


# ---------------- a tiny local web server ----------------
class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):  # keep the test output clean
        pass


@pytest.fixture
def server(tmp_path):
    handler = functools.partial(_QuietHandler, directory=str(tmp_path))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()
    httpd.server_close()


# ---------------- load_from_url ----------------
def test_url_csv(server):
    base, folder = server
    (folder / "data.csv").write_text("nom;age\nSara;23\nAli;31\n", encoding="utf-8")

    df = load_from_url(f"{base}/data.csv")

    assert list(df.columns) == ["nom", "age"]
    assert df.shape == (2, 2)


def test_url_json_and_excel(server):
    base, folder = server
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    frame.to_json(folder / "data.json")
    frame.to_excel(folder / "data.xlsx", index=False)

    assert load_from_url(f"{base}/data.json").shape == (3, 2)
    assert load_from_url(f"{base}/data.xlsx").shape == (3, 2)


def test_url_with_a_query_string(server):
    base, folder = server
    (folder / "data.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    df = load_from_url(f"{base}/data.csv?download=1")

    assert df.shape == (2, 2)


def test_url_without_extension_needs_file_type(server):
    base, folder = server
    (folder / "export").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    with pytest.raises(ValueError, match="file_type"):
        load_from_url(f"{base}/export")
    assert load_from_url(f"{base}/export", file_type="csv").shape == (2, 2)
    assert load_from_url(f"{base}/export", file_type=".CSV").shape == (2, 2)


def test_url_with_unsupported_extension_is_refused(server):
    base, _ = server

    with pytest.raises(ValueError, match="Cannot tell the file type"):
        load_from_url(f"{base}/photo.png")


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd.csv", "ftp://example.com/a.csv", "data.csv", ""]
)
def test_url_must_be_http_or_https(url):
    with pytest.raises(ValueError, match="http"):
        load_from_url(url)


def test_url_not_found(server):
    base, _ = server

    with pytest.raises(ValueError, match="404"):
        load_from_url(f"{base}/missing.csv")


def test_url_unreachable_server():
    with pytest.raises(ValueError, match="Could not download"):
        load_from_url("http://127.0.0.1:1/data.csv", timeout=2)


def test_url_file_too_large(server, monkeypatch):
    base, folder = server
    (folder / "big.csv").write_text("a,b\n" + "1,2\n" * 100, encoding="utf-8")
    monkeypatch.setattr(data_loader, "MAX_DOWNLOAD_BYTES", 50)

    with pytest.raises(ValueError, match="larger than"):
        load_from_url(f"{base}/big.csv")


def test_url_empty_file(server):
    base, folder = server
    (folder / "empty.csv").write_text("a,b\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no data"):
        load_from_url(f"{base}/empty.csv")


# ---------------- load_openml (fetch_openml is faked) ----------------
def _fake_fetch(monkeypatch, frame, target_names=("y",)):
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return Bunch(frame=frame, target_names=list(target_names))

    monkeypatch.setattr(datasets, "fetch_openml", fake)
    return calls


def test_openml_by_name(monkeypatch):
    frame = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    calls = _fake_fetch(monkeypatch, frame)

    df, target = load_openml("titanic")

    assert target == "y"
    assert df.shape == (2, 2)
    assert calls[0]["name"] == "titanic"
    assert calls[0]["version"] == "active"
    assert calls[0]["as_frame"] is True


def test_openml_with_a_version(monkeypatch):
    calls = _fake_fetch(monkeypatch, pd.DataFrame({"a": [1]}))

    load_openml("titanic", version=1)

    assert calls[0]["version"] == 1


@pytest.mark.parametrize("dataset", [40945, "40945", " 40945 "])
def test_openml_by_id(monkeypatch, dataset):
    calls = _fake_fetch(monkeypatch, pd.DataFrame({"a": [1]}))

    load_openml(dataset)

    assert calls[0]["data_id"] == 40945
    assert "name" not in calls[0]


def test_openml_categories_become_text(monkeypatch):
    frame = pd.DataFrame({"city": pd.Categorical(["a", "b", "a"]), "n": [1, 2, 3]})
    _fake_fetch(monkeypatch, frame)

    df, _ = load_openml("anything")

    assert df["city"].dtype == object or str(df["city"].dtype) in ("str", "string")


def test_openml_without_target(monkeypatch):
    _fake_fetch(monkeypatch, pd.DataFrame({"a": [1, 2]}), target_names=())

    _, target = load_openml("anything")

    assert target is None


@pytest.mark.parametrize(
    "error", [ValueError("No active dataset foo found."), OSError("offline")]
)
def test_openml_errors_become_clear_messages(monkeypatch, error):
    def fake(**kwargs):
        raise error

    monkeypatch.setattr(datasets, "fetch_openml", fake)

    with pytest.raises(ValueError, match="Could not load the OpenML dataset"):
        load_openml("foo")


@pytest.mark.parametrize("dataset", ["", "   ", None])
def test_openml_needs_a_name_or_id(dataset):
    with pytest.raises(ValueError, match="name or id"):
        load_openml(dataset)