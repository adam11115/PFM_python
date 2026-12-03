"""Unit tests for the clustering part of core/state.py."""

import types

import pandas as pd
import pytest

from core import state


@pytest.fixture(autouse=True)
def fake_streamlit(monkeypatch):
    """Replace st with a plain dict so the tests run without Streamlit."""
    fake = types.SimpleNamespace(session_state={})
    monkeypatch.setattr(state, "st", fake)
    state.init_state()
    return fake


def make_df() -> pd.DataFrame:
    return pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})


def make_result() -> dict:
    return {"pipeline": "fitted", "columns": ["a"], "labels": [0, 1, 0]}


def test_there_is_no_clustering_result_at_the_start():
    assert state.get_clustering() is None
    assert state.st.session_state[state.CLUSTERING] is None


def test_set_clustering_keeps_the_result():
    state.set_clustering(make_result())

    assert state.get_clustering() == make_result()


def test_set_clustering_stores_a_copy_of_the_dictionary():
    result = make_result()
    state.set_clustering(result)
    result["columns"] = ["changed"]
    result["new_key"] = 1

    assert "new_key" not in state.get_clustering()


def test_set_clustering_refuses_something_that_is_not_a_dictionary():
    with pytest.raises(ValueError, match="dictionary"):
        state.set_clustering(["not", "a", "dict"])


def test_clustering_does_not_touch_the_supervised_model():
    state.st.session_state[state.MODEL] = "classifier"
    state.st.session_state[state.METRICS] = {"Accuracy": 0.9}

    state.set_clustering(make_result())

    assert state.st.session_state[state.MODEL] == "classifier"
    assert state.st.session_state[state.METRICS] == {"Accuracy": 0.9}


def test_a_new_dataset_clears_the_clustering():
    state.set_clustering(make_result())

    state.set_dataset(make_df(), "new.csv")

    assert state.get_clustering() is None


def test_a_cleaning_step_clears_the_clustering():
    state.set_dataset(make_df(), "t")
    state.set_clustering(make_result())

    state.apply_step("step", state.get_df().copy())

    assert state.get_clustering() is None


def test_undo_clears_the_clustering():
    state.set_dataset(make_df(), "t")
    state.apply_step("step", state.get_df().copy())
    state.set_clustering(make_result())

    state.undo()

    assert state.get_clustering() is None


def test_reset_to_raw_clears_the_clustering():
    state.set_dataset(make_df(), "t")
    state.apply_step("step", state.get_df().copy())
    state.set_clustering(make_result())

    state.reset_to_raw()

    assert state.get_clustering() is None


def test_splitting_the_data_keeps_the_clustering():
    state.set_clustering(make_result())

    state.set_split_data(make_df(), make_df(), pd.Series([0]), pd.Series([1]))
    assert state.get_clustering() == make_result()

    state.clear_split_data()
    assert state.get_clustering() == make_result()


def test_the_split_still_clears_the_supervised_model():
    state.st.session_state[state.MODEL] = "old model"

    state.set_split_data(make_df(), make_df(), pd.Series([0]), pd.Series([1]))

    assert state.st.session_state[state.MODEL] is None