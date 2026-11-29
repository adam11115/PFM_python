"""Unit tests for the helper of core/manual.py (US4)."""

import numpy as np
import pandas as pd

from core.manual import _coerce_numbers


def test_numeric_text_becomes_numbers():
    df = pd.DataFrame({"age": ["20", "30", "40"]})

    out = _coerce_numbers(df)

    assert out["age"].tolist() == [20, 30, 40]
    assert pd.api.types.is_numeric_dtype(out["age"])


def test_text_columns_stay_text():
    df = pd.DataFrame({"city": ["Tanger", "Rabat"]})

    out = _coerce_numbers(df)

    assert out["city"].tolist() == ["Tanger", "Rabat"]


def test_mixed_column_stays_unchanged():
    df = pd.DataFrame({"mix": ["10", "abc"]})

    out = _coerce_numbers(df)

    assert out["mix"].tolist() == ["10", "abc"]


def test_empty_cells_become_nan_in_numeric_columns():
    df = pd.DataFrame({"score": ["1.5", None, "3"]})

    out = _coerce_numbers(df)

    assert np.isnan(out.loc[1, "score"])
    assert out.loc[2, "score"] == 3


def test_original_is_not_modified():
    df = pd.DataFrame({"age": ["20", "30"]})

    _coerce_numbers(df)

    assert df["age"].tolist() == ["20", "30"]