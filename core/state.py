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
CLUSTERING  result of the last K-Means run (a dict written by the Clustering page), or None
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
CV_RESULT = "cv_result"
EXPLORED = "explored"
EXPORTED = "exported"
HISTORY = "history"
X_TRAIN = "X_train"
X_TEST = "X_test"
Y_TRAIN = "y_train"
Y_TEST = "y_test"
EXPORT_FILES = "export_files"
CLUSTERING = "clustering"
RUNS = "runs"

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
    CV_RESULT: lambda: None,
    EXPLORED: lambda: False,
    EXPORTED: lambda: False,
    HISTORY: lambda: [],
    X_TRAIN: lambda: None,
    X_TEST: lambda: None,
    Y_TRAIN: lambda: None,
    Y_TEST: lambda: None,
    EXPORT_FILES: lambda: {},
    CLUSTERING: lambda: None,
    RUNS: lambda: {},
}


def init_state() -> None:
    """Create every key once. Safe to call at the top of every page."""
    for key, make_default in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = make_default()


def _reset_downstream(keep_clustering: bool = False) -> None:
    """Anything computed from the dataset or split becomes invalid when it changes.

    A K-Means result depends on the dataset but not on the train/test split, so
    the split functions ask to keep it (``keep_clustering=True``).
    """
    st.session_state[X_TRAIN] = None
    st.session_state[X_TEST] = None
    st.session_state[Y_TRAIN] = None
    st.session_state[Y_TEST] = None

    st.session_state[MODEL] = None
    st.session_state[MODEL_NAME] = ""
    st.session_state[METRICS] = None
    st.session_state[CV_RESULT] = None
    st.session_state[EXPORTED] = False
    st.session_state[EXPORT_FILES] = {}
    st.session_state[RUNS] = {}
    if not keep_clustering:
        st.session_state[CLUSTERING] = None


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
    _reset_downstream(keep_clustering=True)

    st.session_state[X_TRAIN] = X_train.copy()
    st.session_state[X_TEST] = X_test.copy()
    st.session_state[Y_TRAIN] = y_train.copy()
    st.session_state[Y_TEST] = y_test.copy()


def clear_split_data() -> None:
    """Clear splits and any model results that depend on them."""
    _reset_downstream(keep_clustering=True)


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

# -------------------------------------------------------------- clustering
def set_clustering(result: dict) -> None:
    """Keep the result of a K-Means run (written by the Clustering page).

    It lives apart from MODEL and METRICS on purpose: those feed the Results
    and Export pages, which expect a supervised model scored on a test set.
    The dictionary holds, for example, the fitted ``pipeline``, the
    ``columns`` used, the ``labels``, the cluster ``sizes`` and the ``metrics``.

    Raises:
        ValueError: if ``result`` is not a dictionary.
    """
    if not isinstance(result, dict):
        raise ValueError("The clustering result must be a dictionary.")
    st.session_state[CLUSTERING] = dict(result)


def get_clustering() -> dict | None:
    """Return the last K-Means result, or None if there is none."""
    return st.session_state.get(CLUSTERING)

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