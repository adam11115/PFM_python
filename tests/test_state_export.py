"""Tests for the export keys of core/state.py."""

import types

import pandas as pd
import pytest

from core import state


@pytest.fixture(autouse=True)
def fake_streamlit(monkeypatch):
    fake = types.SimpleNamespace(session_state={})
    monkeypatch.setattr(state, "st", fake)
    state.init_state()


def files():
    return {"a.csv": {"data": b"x", "mime": "text/csv", "description": "d", "model_id": None}}


def test_export_files_start_empty():
    assert state.get_export_files() == {}


def test_set_and_get_export_files():
    state.set_export_files(files())

    assert list(state.get_export_files()) == ["a.csv"]


def test_mark_exported_lights_up_the_export_step():
    state.mark_exported()

    assert state.progress()[5] is True


def test_new_dataset_clears_the_prepared_files():
    state.set_export_files(files())

    state.set_dataset(pd.DataFrame({"a": [1]}), "t")

    assert state.get_export_files() == {}


def test_cleaning_step_clears_the_prepared_files():
    state.set_dataset(pd.DataFrame({"a": [1]}), "t")
    state.set_export_files(files())

    state.apply_step("step", state.get_df().copy())

    assert state.get_export_files() == {}


def test_undo_clears_the_prepared_files():
    state.set_dataset(pd.DataFrame({"a": [1]}), "t")
    state.apply_step("step", state.get_df().copy())
    state.set_export_files(files())

    state.undo()

    assert state.get_export_files() == {}


def test_new_split_clears_the_prepared_files():
    state.set_export_files(files())

    state.set_split_data(pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [2]}), pd.Series([0]), pd.Series([1]))

    assert state.get_export_files() == {}