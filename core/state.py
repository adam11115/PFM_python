"""Single source of truth for everything stored in st.session_state.

Rule for the whole team: never invent a session_state key in a page.
Add it here, document it, and import the constant.

Keys
----
WORKSPACE_EVENTS  activity messages for the current workspace
DECISION_RUN, DECISION_NOTES  retained experiment and notes per experiment
EXPERIMENTS  model records for the current dataset, across train/test splits
SPLIT_ID     identifier for the currently saved train/test split
DF          current dataset (pandas DataFrame) after every applied step
DF_RAW      the dataset exactly as imported (never modified)
SOURCE      human-readable name of the dataset (file name, URL, "manual table")
TARGET      name of the target column (set in Preprocess / Model)
FEATURES    list of feature column names
TASK        "classification" or "regression"
MODEL       the trained scikit-learn estimator
MODEL_TASK  supervised task of the current estimator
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
AUTO_ADVANCE  True when a finished step opens the next page by itself (sidebar switch)
NOTICES     messages to show as notifications on the next page that is displayed
"""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256

import pandas as pd
import streamlit as st

DF = "df"
DF_RAW = "df_raw"
SOURCE = "source_name"
TARGET = "target"
FEATURES = "features"
TASK = "task"
MODEL = "model"
MODEL_TASK = "trained_model_task"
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
EXPERIMENTS = "experiments"
SPLIT_ID = "active_split_id"
DECISION_RUN = "decision_run_id"
DECISION_NOTES = "decision_notes"
WORKSPACE_EVENTS = "workspace_events"
AUTO_ADVANCE = "auto_advance"
NOTICES = "notices"

MAX_HISTORY = 20

_DEFAULTS = {
    DF: lambda: None,
    DF_RAW: lambda: None,
    SOURCE: lambda: "",
    TARGET: lambda: None,
    FEATURES: lambda: [],
    TASK: lambda: None,
    MODEL: lambda: None,
    MODEL_TASK: lambda: None,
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
    EXPERIMENTS: lambda: [],
    SPLIT_ID: lambda: "",
    DECISION_RUN: lambda: None,
    DECISION_NOTES: lambda: {},
    WORKSPACE_EVENTS: lambda: [],
    AUTO_ADVANCE: lambda: True,
    NOTICES: lambda: [],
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
    st.session_state[SPLIT_ID] = ""
    st.session_state[X_TRAIN] = None
    st.session_state[X_TEST] = None
    st.session_state[Y_TRAIN] = None
    st.session_state[Y_TEST] = None

    st.session_state[MODEL] = None
    st.session_state[MODEL_TASK] = None
    st.session_state[MODEL_NAME] = ""
    st.session_state[METRICS] = None
    st.session_state[CV_RESULT] = None
    st.session_state[EXPORTED] = False
    st.session_state[EXPORT_FILES] = {}
    st.session_state[RUNS] = {}
    if not keep_clustering:
        st.session_state[CLUSTERING] = None


def log_event(stage: str, message: str, *, level: str = "Info") -> None:
    """Record an actual workspace operation for the output dock."""
    events = st.session_state.setdefault(WORKSPACE_EVENTS, [])
    events.append({
        "Time (UTC)": datetime.now(UTC).strftime("%H:%M:%S"),
        "Stage": stage,
        "Level": level,
        "Message": message,
    })
    del events[:-80]


def get_workspace_events() -> list[dict]:
    """Return the current session's recent activity in execution order."""
    return st.session_state.get(WORKSPACE_EVENTS, [])


# ---------------------------------------------------------------- dataset
def set_dataset(df: pd.DataFrame, source_name: str) -> None:
    """Called by the importers (file, URL, OpenML, manual table)."""
    st.session_state[DF_RAW] = df.copy()
    st.session_state[DF] = df.copy()
    st.session_state[SOURCE] = source_name
    st.session_state[HISTORY] = []
    st.session_state[EXPERIMENTS] = []
    st.session_state[DECISION_RUN] = None
    st.session_state[DECISION_NOTES] = {}
    st.session_state[TARGET] = None
    st.session_state[FEATURES] = []
    st.session_state[TASK] = None
    st.session_state[EXPLORED] = False
    st.session_state[WORKSPACE_EVENTS] = []
    _reset_downstream()
    log_event("Data", f"Loaded {source_name} · {len(df):,} rows · {df.shape[1]:,} columns")


def get_df() -> pd.DataFrame | None:
    return st.session_state.get(DF)


def get_source() -> str:
    return st.session_state.get(SOURCE, "")


def _split_id(*tables: pd.DataFrame | pd.Series) -> str:
    """Identify the rows, schema and target values evaluated together."""
    digest = sha256()
    for table in tables:
        schema = (tuple(table.columns), tuple(map(str, table.dtypes))) if isinstance(table, pd.DataFrame) else (table.name, str(table.dtype))
        digest.update(repr((table.shape, schema)).encode("utf-8"))
        try:
            rows = pd.util.hash_pandas_object(table, index=True)
        except TypeError:
            rows = pd.util.hash_pandas_object(table.astype(str), index=True)
        digest.update(rows.to_numpy().tobytes())
    return digest.hexdigest()[:12]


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
    st.session_state[SPLIT_ID] = _split_id(X_train, X_test, y_train, y_test)
    log_event("DP", f"Prepared {len(X_train):,} training rows and {len(X_test):,} test rows")


def clear_split_data() -> None:
    """Clear splits and any model results that depend on them."""
    _reset_downstream(keep_clustering=True)


# ---------------------------------------------------- step history (US13)
def apply_step(label: str, new_df: pd.DataFrame, *, settings: dict | None = None) -> None:
    """Record a cleaning step. Preprocessing code calls this instead of
    writing to st.session_state[DF] directly, so every step can be undone."""
    history = st.session_state[HISTORY]
    snapshot = {"label": label, "df": st.session_state[DF].copy()}
    if settings:
        snapshot["settings"] = settings.copy()
    history.append(snapshot)
    del history[:-MAX_HISTORY]
    st.session_state[DF] = new_df
    _reset_downstream()
    log_event("DP", label)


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
    log_event("DP", f"Undid {entry['label']}")
    return entry["label"]


def reset_to_raw() -> None:
    """Drop every step and go back to the dataset as imported."""
    raw = st.session_state.get(DF_RAW)
    if raw is not None:
        st.session_state[DF] = raw.copy()
        st.session_state[HISTORY] = []
        _reset_downstream()


def record_experiment(
    algorithm: str,
    params: dict,
    task: str,
    metrics: dict,
    *,
    baseline: dict | None = None,
    validation: dict | None = None,
) -> None:
    """Save evaluation details without storing an extra model or data copy."""
    from core.analysis import dataset_counts

    train = st.session_state.get(X_TRAIN)
    test = st.session_state.get(X_TEST)
    runs = st.session_state.setdefault(EXPERIMENTS, [])
    if task == "clustering":
        split_id, n_train, n_test = "", len(get_df()), None
    else:
        if not st.session_state.get(SPLIT_ID):
            st.session_state[SPLIT_ID] = _split_id(train, test, st.session_state[Y_TRAIN], st.session_state[Y_TEST])
        split_id = st.session_state[SPLIT_ID]
        n_train, n_test = len(train), len(test)
    runs.append({
        "id": len(runs) + 1,
        "algorithm": algorithm,
        "params": params.copy(),
        "task": task,
        "source": get_source(),
        "target": st.session_state.get(TARGET) if task != "clustering" else None,
        "features": list(st.session_state.get(FEATURES, [])) if task != "clustering"
                    else list((get_clustering() or {}).get("columns", [])),
        "metrics": metrics.copy(),
        "baseline": dict(baseline or {}),
        "validation": dict(validation or {}),
        "split_id": split_id,
        "n_train": n_train,
        "n_test": n_test,
        "prepared_counts": dataset_counts(get_df()) if get_df() is not None else {},
        "original_counts": dataset_counts(st.session_state[DF_RAW]) if st.session_state.get(DF_RAW) is not None else {},
        "cleaning_steps": history_labels(),
    })
    log_event("ML", f"Run {runs[-1]['id']} completed · {algorithm}")


def get_experiments() -> list[dict]:
    """Return run metadata in training order."""
    return st.session_state.get(EXPERIMENTS, [])


def get_selected_experiment() -> dict | None:
    """Return the explicitly retained experiment or the latest as a default."""
    runs = get_experiments()
    chosen = st.session_state.get(DECISION_RUN)
    return next((run for run in runs if run["id"] == chosen), runs[-1] if runs else None)


def select_experiment(run_id: int) -> None:
    st.session_state[DECISION_RUN] = run_id


def save_decision_notes(run_id: int, notes: dict[str, str]) -> None:
    """Commit the entire brief before it is used by the report or presentation."""
    decisions = st.session_state.setdefault(DECISION_NOTES, {})
    decisions[run_id] = notes.copy()
    select_experiment(run_id)
    log_event("Export", f"Saved the decision brief for run {run_id}")


def get_decision_notes(run_id: int) -> dict:
    return st.session_state.get(DECISION_NOTES, {}).get(run_id, {})


# ------------------------------------------------------------ export files
def set_export_files(files: dict) -> None:
    """Keep the files prepared on the Export page between reruns."""
    st.session_state[EXPORT_FILES] = dict(files)
    if files:
        log_event("Export", f"Prepared {len(files)} file(s)")


def get_export_files() -> dict:
    return st.session_state.get(EXPORT_FILES) or {}


def get_available_export_files() -> dict:
    """Return downloads that belong to the current dataset or model."""
    model_id = id(st.session_state.get(MODEL))
    return {
        name: info for name, info in get_export_files().items()
        if info["model_id"] in (None, model_id)
    }


def mark_exported() -> None:
    """Callback of the download buttons: lights up the Export step."""
    st.session_state[EXPORTED] = True
    log_event("Export", "Downloaded an artifact")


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


# ------------------------------------------------------------ navigation
def auto_advance_enabled() -> bool:
    """True when a finished step should open the next page by itself."""
    return bool(st.session_state.get(AUTO_ADVANCE, True))


def set_auto_advance(value: bool) -> None:
    st.session_state[AUTO_ADVANCE] = bool(value)


def queue_notice(message: str) -> None:
    """Keep a message to show on the next page (it survives a page change)."""
    messages = list(st.session_state.get(NOTICES) or [])
    messages.append(str(message))
    st.session_state[NOTICES] = messages


def pop_notices() -> list[str]:
    """Return the queued messages and empty the queue."""
    messages = list(st.session_state.get(NOTICES) or [])
    st.session_state[NOTICES] = []
    return messages


# ------------------------------------------------------------ progress
def progress() -> list[bool]:
    """One flag per pipeline stage: Data, Explore, Preprocess, Model,
    Results, Export. Powers the overview progress indicator."""
    s = st.session_state
    return [
        s.get(DF) is not None,
        bool(s.get(EXPLORED)),
        bool(s.get(HISTORY)) or s.get(X_TRAIN) is not None,
        s.get(MODEL) is not None,
        s.get(METRICS) is not None,
        bool(s.get(EXPORTED)),
    ]
