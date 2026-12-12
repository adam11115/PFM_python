"""Shared train/test split controls for Prepare data and Model."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pandas.api.types import is_numeric_dtype
from sklearn.utils.multiclass import type_of_target

from core import state
from core.preprocessing import detect_task, split_columns, split_dataset


def target_task_problem(target: pd.Series, task: str) -> str | None:
    """Describe a target that cannot be used by the selected supervised task."""
    if task == "regression" and not is_numeric_dtype(target):
        return "Choose a numeric target, or select a classification algorithm."
    if task == "classification":
        try:
            kind = type_of_target(target)
        except ValueError as error:
            return str(error)
        if kind not in {"binary", "multiclass"}:
            return "Choose a column with class labels, or select a regression algorithm."
        if target.nunique() < 2:
            return "Classification needs at least two classes in the training rows."
    return None

def render_training_split(df: pd.DataFrame, *, task: str | None = None) -> bool:
    """Configure and save a train/test split. Return True when a split is saved."""
    if df.empty or df.shape[1] < 2:
        st.warning("Training needs rows and at least two columns: a target and a feature.")
        return False

    st.subheader("Target and features")
    columns = df.columns.tolist()
    saved_target = st.session_state[state.TARGET]
    default_index = columns.index(saved_target) if saved_target in columns else None
    if task is None and default_index is None:
        default_index = 0
    target = st.selectbox(
        "Target column (what you want to predict)",
        columns,
        index=default_index,
        placeholder="Choose the column to predict",
        key="split_target",
    )
    if target is None:
        return False

    numeric, categorical = split_columns(df, target)
    candidates = numeric + categorical
    features = st.multiselect(
        "Features (the inputs)", candidates, default=candidates, key=f"features_{target}",
    )
    if df[target].isna().any():
        st.warning(f"Handle missing values in '{target}' from the Data preparation menu before splitting.")
        return False

    try:
        suggested_task = detect_task(df, target)
    except ValueError as error:
        st.error(str(error))
        return False

    split_task = task or suggested_task
    if task is None:
        st.info(f"Detected task: **{suggested_task}**. You can change it on the Model page.")
    else:
        problem = target_task_problem(df[target], task)
        if problem:
            st.warning(problem)
            return False

    st.subheader("Train/test split")
    test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
    stratify = st.checkbox(
        "Stratify by target (keeps class proportions)",
        value=split_task == "classification",
        disabled=split_task != "classification",
    )
    if not st.button("Split data", key="create_training_split", type="primary", disabled=not features):
        return False

    try:
        X_train, X_test, y_train, y_test = split_dataset(
            df, target, features, test_size=test_size,
            stratify=stratify and split_task == "classification",
        )
    except ValueError as error:
        st.error(str(error))
        return False

    state.set_split_data(X_train, X_test, y_train, y_test)
    st.session_state[state.TARGET] = target
    st.session_state[state.FEATURES] = features
    st.session_state[state.TASK] = split_task
    st.success(f"Split done: {len(X_train)} train rows, {len(X_test)} test rows.")
    return True
