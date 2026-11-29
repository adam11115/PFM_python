"""Unit tests for core/state.py (state management, history and undo)."""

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


# ------------------------------------------------------------ init_state
def test_init_state_creates_every_key():
    for key in state._DEFAULTS:
        assert key in state.st.session_state

    assert state.st.session_state[state.DF] is None
    assert state.st.session_state[state.HISTORY] == []
    assert state.st.session_state[state.FEATURES] == []


def test_init_state_does_not_overwrite_existing_values():
    state.st.session_state[state.DF] = "keep me"

    state.init_state()

    assert state.st.session_state[state.DF] == "keep me"


def test_default_lists_are_never_shared():
    first = state._DEFAULTS[state.HISTORY]()
    second = state._DEFAULTS[state.HISTORY]()

    assert first is not second


# ------------------------------------------------------------ set_dataset
def test_set_dataset_stores_copies_and_source():
    original = make_df()

    state.set_dataset(original, "file.csv")
    original.loc[0, "a"] = 999

    assert state.get_df().loc[0, "a"] == 1
    assert state.st.session_state[state.DF_RAW].loc[0, "a"] == 1
    assert state.get_source() == "file.csv"


def test_set_dataset_resets_everything_that_depends_on_the_data():
    state.st.session_state[state.MODEL] = "model"
    state.st.session_state[state.METRICS] = {"Accuracy": 1.0}
    state.st.session_state[state.TARGET] = "b"
    state.st.session_state[state.X_TRAIN] = make_df()
    state.st.session_state[state.HISTORY] = [{"label": "old", "df": make_df()}]

    state.set_dataset(make_df(), "new.csv")

    session = state.st.session_state
    assert session[state.MODEL] is None
    assert session[state.METRICS] is None
    assert session[state.TARGET] is None
    assert session[state.X_TRAIN] is None
    assert session[state.HISTORY] == []


def test_get_df_is_none_before_any_import():
    assert state.get_df() is None


# --------------------------------------------------- history and undo (US13)
def test_apply_step_replaces_the_dataset_and_records_a_label():
    state.set_dataset(make_df(), "t")

    state.apply_step("Drop column b", state.get_df().drop(columns="b"))

    assert list(state.get_df().columns) == ["a"]
    assert state.history_labels() == ["Drop column b"]
    assert state.can_undo()


def test_undo_restores_the_previous_dataset_and_returns_its_label():
    state.set_dataset(make_df(), "t")
    state.apply_step("Drop column b", state.get_df().drop(columns="b"))

    label = state.undo()

    assert label == "Drop column b"
    assert list(state.get_df().columns) == ["a", "b"]
    assert state.history_labels() == []
    assert not state.can_undo()


def test_undo_goes_back_one_step_at_a_time():
    state.set_dataset(make_df(), "t")
    state.apply_step("one", state.get_df().assign(c=1))
    state.apply_step("two", state.get_df().assign(d=2))

    assert state.undo() == "two"
    assert list(state.get_df().columns) == ["a", "b", "c"]
    assert state.undo() == "one"
    assert list(state.get_df().columns) == ["a", "b"]


def test_undo_with_nothing_to_undo_returns_none():
    state.set_dataset(make_df(), "t")

    assert state.undo() is None
    assert list(state.get_df().columns) == ["a", "b"]


def test_history_snapshot_is_not_changed_by_later_edits():
    state.set_dataset(make_df(), "t")
    current = state.get_df()
    state.apply_step("add c", current.assign(c=1))

    current.loc[0, "a"] = 99  # edit the old object after the step
    state.undo()

    assert state.get_df().loc[0, "a"] == 1


def test_history_keeps_only_the_most_recent_steps():
    state.set_dataset(make_df(), "t")

    for i in range(state.MAX_HISTORY + 5):
        state.apply_step(f"step {i}", state.get_df().copy())

    labels = state.history_labels()
    assert len(labels) == state.MAX_HISTORY
    assert labels[0] == "step 5"
    assert labels[-1] == f"step {state.MAX_HISTORY + 4}"


def test_apply_step_invalidates_the_model_and_the_split():
    state.set_dataset(make_df(), "t")
    state.st.session_state[state.MODEL] = "model"
    state.st.session_state[state.METRICS] = {"R2": 1.0}
    state.st.session_state[state.X_TRAIN] = make_df()

    state.apply_step("step", state.get_df().copy())

    session = state.st.session_state
    assert session[state.MODEL] is None
    assert session[state.METRICS] is None
    assert session[state.X_TRAIN] is None


def test_undo_invalidates_the_model():
    state.set_dataset(make_df(), "t")
    state.apply_step("step", state.get_df().copy())
    state.st.session_state[state.MODEL] = "model"

    state.undo()

    assert state.st.session_state[state.MODEL] is None


def test_reset_to_raw_drops_every_step():
    state.set_dataset(make_df(), "t")
    state.apply_step("one", state.get_df().assign(c=1))
    state.apply_step("two", state.get_df().assign(d=2))

    state.reset_to_raw()

    assert list(state.get_df().columns) == ["a", "b"]
    assert state.history_labels() == []


def test_reset_to_raw_without_a_dataset_does_nothing():
    state.reset_to_raw()

    assert state.get_df() is None


# --------------------------------------------------------------- split data
def test_set_split_data_stores_copies():
    X_train, X_test = make_df(), make_df()
    y_train, y_test = pd.Series([0, 1, 0]), pd.Series([1, 0, 1])

    state.set_split_data(X_train, X_test, y_train, y_test)
    X_train.loc[0, "a"] = 999

    session = state.st.session_state
    assert session[state.X_TRAIN].loc[0, "a"] == 1
    assert session[state.Y_TEST].tolist() == [1, 0, 1]


def test_set_split_data_clears_the_previous_model():
    state.st.session_state[state.MODEL] = "old model"
    state.st.session_state[state.METRICS] = {"Accuracy": 0.9}

    state.set_split_data(make_df(), make_df(), pd.Series([0]), pd.Series([1]))

    assert state.st.session_state[state.MODEL] is None
    assert state.st.session_state[state.METRICS] is None


def test_clear_split_data_empties_the_split_and_the_model():
    state.set_split_data(make_df(), make_df(), pd.Series([0]), pd.Series([1]))
    state.st.session_state[state.MODEL] = "model"

    state.clear_split_data()

    session = state.st.session_state
    for key in (state.X_TRAIN, state.X_TEST, state.Y_TRAIN, state.Y_TEST, state.MODEL):
        assert session[key] is None


# ----------------------------------------------------------------- progress
def test_progress_starts_empty():
    assert state.progress() == [False] * 6


def test_progress_follows_the_user_through_the_pipeline():
    state.set_dataset(make_df(), "t")
    assert state.progress() == [True, False, False, False, False, False]

    state.st.session_state[state.EXPLORED] = True
    assert state.progress()[1] is True

    state.apply_step("step", state.get_df().copy())
    assert state.progress()[2] is True

    state.st.session_state[state.MODEL] = "model"
    state.st.session_state[state.METRICS] = {"Accuracy": 1.0}
    state.st.session_state[state.EXPORTED] = True
    assert state.progress() == [True] * 6


def test_progress_counts_a_split_as_preprocessing_done():
    state.set_dataset(make_df(), "t")

    state.set_split_data(make_df(), make_df(), pd.Series([0]), pd.Series([1]))

    assert state.progress()[2] is True