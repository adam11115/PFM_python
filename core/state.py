"""Single source of truth for everything stored in st.session_state.

Rule for the whole team: never invent a session_state key in a page.
Add it here, document it, and import the constant.

Keys
----
DF          current dataset (pandas DataFrame) after every applied step
DF_RAW      the dataset exactly as imported (never modified)
SOURCE      human-readable name of the dataset (file name, URL, "manual table")
TARGET      name of the target column (set in Preprocess / Model)
FEATURES    list of feature column names
TASK        "classification" or "regression"
MODEL       the trained scikit-learn estimator
MODEL_NAME  display name of the trained model
METRICS     dict of evaluation results
EXPLORED    True once the user opened the Explore page
EXPORTED    True once the user exported something
HISTORY     list of {"label": str, "df": DataFrame} snapshots (US13)
X_TRAIN     features d'entraînement
X_TEST      features de test
Y_TRAIN     cible d'entraînement
Y_TEST      cible de test
EXPORT_FILES  files prepared on the Export page: {name: {data, mime, description, model_id}}
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

DF = "df"
DF_RAW = "df_raw"
SOURCE = "source_name"
TARGET = "target"
FEATURES = "features"
TASK = "task"
MODEL = "model"
MODEL_NAME = "model_name"
METRICS = "metrics"
EXPLORED = "explored"
EXPORTED = "exported"
HISTORY = "history"
X_TRAIN = "X_train"
X_TEST = "X_test"
Y_TRAIN = "y_train"
Y_TEST = "y_test"
EXPORT_FILES = "export_files"

MAX_HISTORY = 20

_DEFAULTS = {
    DF: lambda: None,
    DF_RAW: lambda: None,
    SOURCE: lambda: "",
    TARGET: lambda: None,
    FEATURES: lambda: [],
    TASK: lambda: None,
    MODEL: lambda: None,
    MODEL_NAME: lambda: "",
    METRICS: lambda: None,
    EXPLORED: lambda: False,
    EXPORTED: lambda: False,
    HISTORY: lambda: [],
    X_TRAIN: lambda: None,
    X_TEST: lambda: None,
    Y_TRAIN: lambda: None,
    Y_TEST: lambda: None,
    EXPORT_FILES: lambda: {},
}


def init_state() -> None:
    """Create every key once. Safe to call at the top of every page."""
    for key, make_default in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = make_default()


def _reset_downstream() -> None:
    """Anything computed from the dataset or split becomes invalid when it changes."""
    st.session_state[X_TRAIN] = None
    st.session_state[X_TEST] = None
    st.session_state[Y_TRAIN] = None
    st.session_state[Y_TEST] = None

    st.session_state[MODEL] = None
    st.session_state[MODEL_NAME] = ""
    st.session_state[METRICS] = None
    st.session_state[EXPORTED] = False
    st.session_state[EXPORT_FILES] = {}


# ---------------------------------------------------------------- dataset
def set_dataset(df: pd.DataFrame, source_name: str) -> None:
    """Called by the importers (file, URL, OpenML, manual table)."""
    st.session_state[DF_RAW] = df.copy()
    st.session_state[DF] = df.copy()
    st.session_state[SOURCE] = source_name
    st.session_state[HISTORY] = []
    st.session_state[TARGET] = None
    st.session_state[FEATURES] = []
    st.session_state[TASK] = None
    st.session_state[EXPLORED] = False
    _reset_downstream()


def get_df() -> pd.DataFrame | None:
    return st.session_state.get(DF)


def get_source() -> str:
    return st.session_state.get(SOURCE, "")

def set_split_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Store the training and testing datasets after splitting."""
    _reset_downstream()

    st.session_state[X_TRAIN] = X_train.copy()
    st.session_state[X_TEST] = X_test.copy()
    st.session_state[Y_TRAIN] = y_train.copy()
    st.session_state[Y_TEST] = y_test.copy()


def clear_split_data() -> None:
    """Clear splits and any model results that depend on them."""
    _reset_downstream()


# ---------------------------------------------------- step history (US13)
def apply_step(label: str, new_df: pd.DataFrame) -> None:
    """Record a cleaning step. Preprocessing code calls this instead of
    writing to st.session_state[DF] directly, so every step can be undone."""
    history = st.session_state[HISTORY]
    history.append({"label": label, "df": st.session_state[DF].copy()})
    del history[:-MAX_HISTORY]
    st.session_state[DF] = new_df
    _reset_downstream()


def history_labels() -> list[str]:
    return [entry["label"] for entry in st.session_state.get(HISTORY, [])]


def can_undo() -> bool:
    return bool(st.session_state.get(HISTORY))


def undo() -> str | None:
    """Revert the last step and return its label (None if nothing to undo)."""
    history = st.session_state.get(HISTORY, [])
    if not history:
        return None
    entry = history.pop()
    st.session_state[DF] = entry["df"]
    _reset_downstream()
    return entry["label"]


def reset_to_raw() -> None:
    """Drop every step and go back to the dataset as imported."""
    raw = st.session_state.get(DF_RAW)
    if raw is not None:
        st.session_state[DF] = raw.copy()
        st.session_state[HISTORY] = []
        _reset_downstream()


# ------------------------------------------------------------ export files
def set_export_files(files: dict) -> None:
    """Keep the files prepared on the Export page between reruns."""
    st.session_state[EXPORT_FILES] = dict(files)


def get_export_files() -> dict:
    return st.session_state.get(EXPORT_FILES) or {}


def mark_exported() -> None:
    """Callback of the download buttons: lights up the Export step."""
    st.session_state[EXPORTED] = True


# ------------------------------------------------------------ progress
def progress() -> list[bool]:
    """One flag per pipeline stage: Data, Explore, Preprocess, Model,
    Results, Export. Drives the sticker tracker on the home page."""
    s = st.session_state
    return [
        s.get(DF) is not None,
        bool(s.get(EXPLORED)),
        bool(s.get(HISTORY)) or s.get(X_TRAIN) is not None,
        s.get(MODEL) is not None,
        s.get(METRICS) is not None,
        bool(s.get(EXPORTED)),
    ]