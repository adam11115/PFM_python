"""Unit tests for the encoding functions in core/preprocessing.py."""

import pandas as pd
import pytest

from core.preprocessing import apply_encoders, encode_columns, fit_encoders

ORDER = ["bas", "moyen", "haut"]


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ville": ["Tanger", "Rabat", "Tanger"],
            "niveau": ["bas", "haut", "moyen"],
            "age": [20, 30, 40],
        },
        index=[10, 11, 12],
    )


def test_onehot_columns_and_values():
    out = encode_columns(make_df(), {"onehot": ["ville"]})

    assert "ville" not in out.columns
    assert list(out.columns) == ["niveau", "age", "ville_Rabat", "ville_Tanger"]
    assert out["ville_Tanger"].tolist() == [1, 0, 1]
    assert out["ville_Rabat"].tolist() == [0, 1, 0]


def test_ordinal_follows_given_order():
    out = encode_columns(make_df(), {"ordinal": {"niveau": ORDER}})

    assert out["niveau"].tolist() == [0, 2, 1]


def test_index_and_other_columns_are_kept():
    config = {"onehot": ["ville"], "ordinal": {"niveau": ORDER}}
    out = encode_columns(make_df(), config)

    assert out.index.tolist() == [10, 11, 12]
    assert out["age"].tolist() == [20, 30, 40]


def test_original_is_not_modified():
    df = make_df()
    encode_columns(df, {"onehot": ["ville"]})

    assert "ville" in df.columns


def test_empty_config_returns_a_copy():
    df = make_df()
    out = encode_columns(df, {})

    pd.testing.assert_frame_equal(out, df)


def test_missing_values_raise():
    df = make_df()
    df.loc[10, "ville"] = None

    with pytest.raises(ValueError, match="missing values"):
        encode_columns(df, {"onehot": ["ville"]})


def test_unknown_column_raises():
    with pytest.raises(ValueError, match="Unknown column"):
        encode_columns(make_df(), {"onehot": ["nope"]})


def test_unknown_encoding_type_raises():
    with pytest.raises(ValueError, match="Unknown encoding"):
        encode_columns(make_df(), {"label": ["ville"]})


def test_column_with_two_encodings_raises():
    config = {"onehot": ["niveau"], "ordinal": {"niveau": ORDER}}

    with pytest.raises(ValueError, match="two encodings"):
        encode_columns(make_df(), config)


def test_value_missing_from_order_raises():
    with pytest.raises(ValueError, match="missing from its order"):
        encode_columns(make_df(), {"ordinal": {"niveau": ["bas", "haut"]}})


def test_duplicate_order_raises():
    config = {"ordinal": {"niveau": ["bas", "bas", "moyen", "haut"]}}

    with pytest.raises(ValueError, match="duplicates"):
        encode_columns(make_df(), config)


def test_too_many_categories_raises():
    df = pd.DataFrame({"id": [f"u{i}" for i in range(60)]})

    with pytest.raises(ValueError, match="limited to"):
        encode_columns(df, {"onehot": ["id"]})


def test_encoders_learned_on_train_are_applied_to_test():
    train = make_df()
    test = pd.DataFrame({"ville": ["Fès"], "niveau": ["inconnu"], "age": [50]})
    config = {"onehot": ["ville"], "ordinal": {"niveau": ORDER}}

    encoders = fit_encoders(train, config)
    out_train = apply_encoders(train, encoders)
    out_test = apply_encoders(test, encoders)

    assert list(out_test.columns) == list(out_train.columns)
    assert out_test.loc[0, "ville_Rabat"] == 0
    assert out_test.loc[0, "ville_Tanger"] == 0
    assert out_test.loc[0, "niveau"] == -1