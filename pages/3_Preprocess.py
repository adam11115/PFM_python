"""Preprocess page: clean the data, choose the target, split train/test
(US8, US9, US10, US12).

Only UI code lives here. Logic lives in core/preprocessing.py and section
widgets live in components/preprocess_section.py.
Every cleaning step goes through state.apply_step so it can be undone.
"""

import streamlit as st

from components.preprocess_section import (
    render_encoding_section,
    render_outliers_section,
)
from core import state
from core.preprocessing import (
    available_strategies,
    detect_task,
    handle_missing,
    remove_duplicates,
    split_columns,
    split_dataset,
)
from core.ui import advance, next_step, page_header, pipeline_tracker, require_data, setup_page

state.init_state()
setup_page("Preprocess", icon="preprocess")
page_header(
    "preprocess",
    "Preprocess",
    "Clean the data, choose the target and split it into train and test.",
)
pipeline_tracker()

df = require_data()
st.caption(f"{len(df)} rows | {df.shape[1]} columns")
st.info(
    "Any cleaning step resets the train/test split. "
    "Do the cleaning first, then split."
)

# ---- 1. duplicates (US9)
st.subheader("1. Duplicates")
n_duplicates = int(df.duplicated().sum())
st.write(f"{n_duplicates} duplicated row(s) found.")
if st.button("Remove duplicates", disabled=n_duplicates == 0):
    state.apply_step("Remove duplicates", remove_duplicates(df))
    st.rerun()

# ---- 2. missing values (US8)
st.subheader("2. Missing values")
missing = df.isna().sum()
missing = missing[missing > 0]
if missing.empty:
    st.success("No missing values.")
else:
    LEAVE = "(leave as is)"
    config = {}
    for column, count in missing.items():
        options = [LEAVE] + available_strategies(df, column)
        choice = st.selectbox(
            f"{column}: {count} missing ({count / len(df):.1%})",
            options,
            key=f"missing_{column}",
        )
        if choice != LEAVE:
            config[column] = choice
    if st.button("Apply missing-value strategies", disabled=not config):
        try:
            state.apply_step("Handle missing values", handle_missing(df, config))
        except ValueError as error:
            st.error(str(error))
        else:
            st.rerun()

# ---- 3. outliers (US9)
render_outliers_section(df)

# ---- 4. categorical encoding (US10)
render_encoding_section(df)

# ---- 5. target and features (US12)
st.subheader("5. Target and features")
columns = df.columns.tolist()
saved_target = st.session_state[state.TARGET]
target = st.selectbox(
    "Target column (what you want to predict)",
    columns,
    index=columns.index(saved_target) if saved_target in columns else 0,
)

numeric, categorical = split_columns(df, target)
candidates = numeric + categorical
features = st.multiselect(
    "Features (the inputs)",
    candidates,
    default=candidates,
    key=f"features_{target}",
)

if df[target].isna().any():
    st.warning(
        f"The target '{target}' still has missing values. "
        "Use section 2 and choose drop_rows for it."
    )
    st.stop()

try:
    task = detect_task(df, target)
except ValueError as error:
    st.error(str(error))
    st.stop()
st.info(
    f"Detected task: **{task}**. You can still change it on the Model page."
)

st.caption(
    "Feature scaling is handled automatically inside Model and Clustering "
    "pipelines on the training data only (no data leakage)."
)

# ---- 6. train/test split (US12)
st.subheader("6. Train/test split")
test_size = st.slider("Test size", 0.1, 0.5, 0.2, 0.05)
stratify = st.checkbox(
    "Stratify by target (keeps class proportions)",
    value=task == "classification",
    disabled=task != "classification",
)

if st.button("Split data", type="primary"):
    try:
        X_train, X_test, y_train, y_test = split_dataset(
            df,
            target,
            features,
            test_size=test_size,
            stratify=stratify and task == "classification",
        )
    except ValueError as error:
        st.error(str(error))
        st.stop()
    state.set_split_data(X_train, X_test, y_train, y_test)
    st.session_state[state.TARGET] = target
    st.session_state[state.FEATURES] = features
    st.session_state[state.TASK] = task
    advance(
        "pages/4_Model.py",
        f"Split done: {len(X_train)} train rows, {len(X_test)} test rows.",
    )

if st.session_state[state.X_TRAIN] is not None:
    st.caption(
        f"Current split: train {st.session_state[state.X_TRAIN].shape} | "
        f"test {st.session_state[state.X_TEST].shape}. "
        "You can now open the Model page."
    )
    st.dataframe(st.session_state[state.X_TRAIN].head())
    next_step("pages/4_Model.py", "Continue to Model")