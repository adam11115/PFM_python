"""Unit tests for detect_task in core/preprocessing.py."""

import pandas as pd
import pytest

from core.data_loader import load_sample
from core.preprocessing import detect_task


def test_no_target_means_clustering():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})

    assert detect_task(df) == "clustering"
    assert detect_task(df, None) == "clustering"


def test_text_target_is_classification():
    df = pd.DataFrame({"y": ["a", "b", "a", "c"]})

    assert detect_task(df, "y") == "classification"


def test_boolean_target_is_classification():
    df = pd.DataFrame({"y": [True, False, True, False]})

    assert detect_task(df, "y") == "classification"


def test_few_integers_is_classification():
    df = pd.DataFrame({"y": [0, 1, 2, 1, 0, 2]})

    assert detect_task(df, "y") == "classification"


def test_integer_valued_floats_is_classification():
    df = pd.DataFrame({"y": [0.0, 1.0, 1.0, 0.0]})

    assert detect_task(df, "y") == "classification"


def test_decimal_numbers_is_regression():
    df = pd.DataFrame({"y": [1.5, 2.7, 3.1, 4.8]})

    assert detect_task(df, "y") == "regression"


def test_many_integers_is_regression():
    df = pd.DataFrame({"y": list(range(30))})

    assert detect_task(df, "y") == "regression"


def test_max_classes_can_be_changed():
    df = pd.DataFrame({"y": list(range(15)) * 2})

    assert detect_task(df, "y") == "regression"
    assert detect_task(df, "y", max_classes=20) == "classification"


def test_missing_values_in_target_are_ignored():
    df = pd.DataFrame({"y": [0.0, 1.0, None, 1.0]})

    assert detect_task(df, "y") == "classification"


def test_unknown_column_raises():
    df = pd.DataFrame({"y": [1, 2]})

    with pytest.raises(ValueError, match="Unknown column"):
        detect_task(df, "nope")


def test_constant_target_raises():
    df = pd.DataFrame({"y": [5, 5, 5]})

    with pytest.raises(ValueError, match="single value"):
        detect_task(df, "y")


def test_empty_target_raises():
    df = pd.DataFrame({"y": [None, None]})

    with pytest.raises(ValueError, match="no values"):
        detect_task(df, "y")


def test_identifier_like_text_target_raises():
    df = pd.DataFrame({"name": [f"person_{i}" for i in range(80)]})

    with pytest.raises(ValueError, match="identifier"):
        detect_task(df, "name")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("iris", "classification"),
        ("wine", "classification"),
        ("breast_cancer", "classification"),
        ("diabetes", "regression"),
    ],
)
def test_sample_datasets(name, expected):
    df, target = load_sample(name)

    assert detect_task(df, target) == expected