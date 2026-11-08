"""Unit tests for core/data_loader.py (no internet needed)."""

import pandas as pd
import pytest

from core.data_loader import list_samples, load_file, load_sample


def test_load_csv_with_semicolon(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("nom;age;ville\nSara;23;Tanger\nAli;31;Tétouan\n", encoding="utf-8")

    df = load_file(path)

    assert list(df.columns) == ["nom", "age", "ville"]
    assert df.shape == (2, 3)
    assert df.loc[1, "ville"] == "Tétouan"


def test_load_csv_with_comma(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")

    df = load_file(path)

    assert list(df.columns) == ["a", "b"]
    assert df.shape == (2, 2)


def test_load_csv_latin1_encoding(tmp_path):
    path = tmp_path / "data.csv"
    path.write_bytes("nom;ville\nSara;Tétouan\nAli;Rabat\n".encode("latin-1"))

    df = load_file(path)

    assert df.loc[0, "ville"] == "Tétouan"


def test_load_excel(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]}).to_excel(path, index=False)

    df = load_file(path)

    assert df.shape == (3, 2)


def test_load_json(tmp_path):
    path = tmp_path / "data.json"
    pd.DataFrame({"x": [1, 2], "y": [3, 4]}).to_json(path)

    df = load_file(path)

    assert df.shape == (2, 2)


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(b"not a dataset")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(path)


def test_empty_csv_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("a,b\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_file(path)


def test_list_samples_contains_expected_names():
    names = list_samples()
    assert "iris" in names
    assert "titanic" in names


@pytest.mark.parametrize(
    "name, shape",
    [
        ("iris", (150, 5)),
        ("wine", (178, 14)),
        ("breast_cancer", (569, 31)),
        ("diabetes", (442, 11)),
    ],
)
def test_offline_samples(name, shape):
    df, target = load_sample(name)

    assert df.shape == shape
    assert target in df.columns


def test_unknown_sample_raises():
    with pytest.raises(ValueError, match="Unknown sample dataset"):
        load_sample("does_not_exist")