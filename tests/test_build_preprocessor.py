"""Unit tests for build_preprocessor in core/preprocessing.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from core.preprocessing import build_preprocessor

ORDER = ["bas", "moyen", "haut"]


def make_X() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [20.0, 30.0, None, 40.0, 25.0, 35.0, 45.0, None],
            "ville": [
                "Tanger", "Rabat", None, "Tanger", "Fès", "Rabat", "Tanger", "Fès",
            ],
            "niveau": ["bas", "haut", "moyen", "bas", "haut", "moyen", "bas", "haut"],
            "salaire": [1000, 2000, 3000, 4000, 1500, 2500, 3500, 5000],
            "ok": [True, False, True, False, True, False, True, False],
        }
    )


FULL = dict(
    missing={"age": "median", "ville": "mode"},
    encoding={"onehot": ["ville"], "ordinal": {"niveau": ORDER}},
    scaling={"age": "standard", "salaire": "minmax"},
)


def test_full_pipeline_output_is_a_clean_dataframe():
    out = build_preprocessor(make_X(), **FULL).fit_transform(make_X())

    assert isinstance(out, pd.DataFrame)
    assert out.isna().sum().sum() == 0
    for column in (
        "age", "salaire", "niveau", "ok", "ville_Fès", "ville_Rabat", "ville_Tanger",
    ):
        assert column in out.columns
    assert "ville" not in out.columns
    assert out["salaire"].min() == 0.0
    assert out["salaire"].max() == 1.0
    assert np.isclose(out["age"].mean(), 0.0)


def test_ordinal_follows_given_order():
    out = build_preprocessor(make_X(), **FULL).fit_transform(make_X())

    assert out["niveau"].tolist()[:3] == [0, 2, 1]


def test_untouched_columns_are_kept():
    X = make_X().drop(columns=["ville", "niveau"])
    out = build_preprocessor(X, missing={"age": "mean"}).fit_transform(X)

    assert out["salaire"].tolist() == X["salaire"].tolist()
    assert out["ok"].tolist() == X["ok"].tolist()


def test_no_config_passes_numeric_data_through():
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3, 4]})
    out = build_preprocessor(X).fit_transform(X)

    pd.testing.assert_frame_equal(out, X, check_dtype=False)


def test_statistics_are_learned_on_train_only():
    train = pd.DataFrame({"x": [10.0, 20.0, 30.0]})
    test = pd.DataFrame({"x": [None, 1000.0]})

    prep = build_preprocessor(train, missing={"x": "mean"}).fit(train)
    out = prep.transform(test)

    assert out.loc[0, "x"] == 20.0


def test_unseen_categories_do_not_crash():
    train = make_X().dropna()
    test = pd.DataFrame(
        {
            "age": [33.0],
            "ville": ["Agadir"],
            "niveau": ["inconnu"],
            "salaire": [2000],
            "ok": [True],
        }
    )
    prep = build_preprocessor(train, **FULL).fit(train)
    out = prep.transform(test)

    assert out.loc[0, "ville_Rabat"] == 0
    assert out.loc[0, "ville_Tanger"] == 0
    assert out.loc[0, "niveau"] == -1


def test_scaling_an_ordinal_column_is_allowed():
    X = make_X()[["niveau"]]
    prep = build_preprocessor(
        X, encoding={"ordinal": {"niveau": ORDER}}, scaling={"niveau": "minmax"}
    )
    out = prep.fit_transform(X)

    assert out["niveau"].min() == 0.0
    assert out["niveau"].max() == 1.0


def test_original_data_is_not_modified():
    X = make_X()
    build_preprocessor(X, **FULL).fit_transform(X)

    assert X["age"].isna().sum() == 2
    assert "ville" in X.columns


def test_drop_rows_is_refused():
    with pytest.raises(ValueError, match="BEFORE the train/test split"):
        build_preprocessor(make_X(), missing={"age": "drop_rows"})


def test_mean_on_text_column_is_refused():
    with pytest.raises(ValueError, match="non-numeric"):
        build_preprocessor(make_X(), missing={"ville": "mean"})


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError, match="Unknown strategy"):
        build_preprocessor(make_X(), missing={"age": "magic"})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"missing": {"nope": "mean"}},
        {"encoding": {"onehot": ["nope"]}},
        {"encoding": {"ordinal": {"nope": ORDER}}},
        {"scaling": {"nope": "standard"}},
    ],
)
def test_unknown_column_is_refused(kwargs):
    with pytest.raises(ValueError, match="Unknown column"):
        build_preprocessor(make_X(), **kwargs)


def test_text_column_without_encoding_is_refused():
    X = make_X()[["age", "ville"]]

    with pytest.raises(ValueError, match="choose an encoding"):
        build_preprocessor(X)


def test_scaling_a_onehot_column_is_refused():
    with pytest.raises(ValueError, match="one-hot"):
        build_preprocessor(
            make_X()[["ville"]],
            encoding={"onehot": ["ville"]},
            scaling={"ville": "standard"},
        )


def test_scaling_a_text_column_is_refused():
    X = make_X()[["ville", "niveau"]]

    with pytest.raises(ValueError, match="not numeric"):
        build_preprocessor(
            X,
            encoding={"onehot": ["niveau"], "ordinal": {}},
            scaling={"ville": "standard"},
        )


def test_two_encodings_on_one_column_are_refused():
    with pytest.raises(ValueError, match="two encodings"):
        build_preprocessor(
            make_X(), encoding={"onehot": ["niveau"], "ordinal": {"niveau": ORDER}}
        )


def test_unknown_encoding_type_is_refused():
    with pytest.raises(ValueError, match="Unknown encoding"):
        build_preprocessor(make_X(), encoding={"label": ["ville"]})


def test_unknown_scaling_method_is_refused():
    with pytest.raises(ValueError, match="Unknown scaling method"):
        build_preprocessor(make_X(), scaling={"age": "robust"})


def test_duplicate_order_is_refused():
    with pytest.raises(ValueError, match="duplicates"):
        build_preprocessor(
            make_X()[["niveau"]],
            encoding={"ordinal": {"niveau": ["bas", "bas", "haut"]}},
        )


def test_works_in_a_pipeline_with_cross_validation():
    rng = np.random.default_rng(0)
    n = 60
    X = pd.DataFrame(
        {
            "age": np.where(
                rng.random(n) < 0.1, np.nan, rng.integers(18, 70, n).astype(float)
            ),
            "ville": rng.choice(["Tanger", "Rabat", "Fès"], n),
            "niveau": rng.choice(ORDER, n),
            "salaire": rng.integers(1000, 6000, n),
        }
    )
    y = (X["salaire"] > 3500).astype(int)

    model = Pipeline(
        [
            (
                "prep",
                build_preprocessor(
                    X,
                    missing={"age": "median"},
                    encoding={"onehot": ["ville"], "ordinal": {"niveau": ORDER}},
                    scaling={"age": "standard", "salaire": "standard"},
                ),
            ),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    scores = cross_val_score(model, X, y, cv=3)

    assert len(scores) == 3
    assert (scores > 0.5).all()


def test_preprocessor_can_be_cloned():
    prep = build_preprocessor(make_X(), **FULL)
    cloned = clone(prep)

    assert cloned.fit_transform(make_X()).shape == prep.fit_transform(make_X()).shape