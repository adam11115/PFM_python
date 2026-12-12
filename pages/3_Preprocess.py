"""Preprocess page: clean the data, choose the target, split train/test
(US8, US9, US10, US12).

Only UI code lives here. Logic lives in core/preprocessing.py and section
widgets live in components/preprocess_section.py.
Every cleaning step goes through state.apply_step so it can be undone.
"""

import streamlit as st

from core.workspace import output_panel

from components.preprocess_section import (
    render_encoding_section,
    render_outliers_section,
)
from components.quality import render_cleaning_history
from components.training_split import render_training_split
from core import state
from core.preprocessing import (
    available_strategies,
    handle_missing,
    remove_duplicates,
)
from core.ui import advance, next_step, page_header, require_data

page_header(
    "Prepare data",
    "Clean the dataset, select features and create the training and test sets.",
)

df = require_data()
st.caption(f"{len(df):,} rows · {df.shape[1]:,} columns")
if df.shape[1] == 0:
    st.warning("The dataset needs at least one column.")
    st.stop()
step = st.query_params.get("step") or st.query_params.get("issue")
if step is None and st.query_params.get("column"):
    step = "missing"
if step == "split":
    cleaning_tab, training_tab = None, st.container()
elif step in {"duplicates", "missing", "outliers", "encoding"}:
    cleaning_tab, training_tab = st.container(), None
else:
    cleaning_tab, training_tab = st.tabs(["Data cleaning", "Training configuration"])

with output_panel():
    preview, history = st.tabs(["Current data", "Cleaning history"])
    with preview:
        st.dataframe(df.head(15), hide_index=True)
    with history:
        render_cleaning_history(df)

if cleaning_tab is not None:
    with cleaning_tab:
        if state.can_undo() and st.button("Undo latest transformation", key="history_undo"):
            state.undo()
            st.rerun()

        st.info(
            "Any cleaning step resets the train/test split. "
            "Do the cleaning first, then split."
        )

        # ---- 1. duplicates (US9)
        with st.expander("1. Duplicates", expanded=step in (None, "duplicates")):
            n_duplicates = int(df.duplicated().sum())
            st.write(f"{n_duplicates} duplicated row(s) found.")
            if st.button("Remove duplicates", disabled=n_duplicates == 0):
                state.apply_step("Remove duplicates", remove_duplicates(df))
                st.rerun()

        # ---- 2. missing values (US8)
        with st.expander("2. Missing values", expanded=step in (None, "missing")):
            missing = df.isna().sum()
            missing = missing[missing > 0]
            if missing.empty:
                st.success("No missing values.")
            else:
                LEAVE = "(leave as is)"
                config = {}
                focus = st.query_params.get("column")
                affected = sorted(missing.items(), key=lambda item: str(item[0]) != focus)
                for column, count in affected:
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
                        state.apply_step("Handle missing values", handle_missing(df, config), settings=config)
                    except ValueError as error:
                        st.error(str(error))
                    else:
                        st.rerun()

        # ---- 3. outliers (US9)
        with st.expander("3. Outliers", expanded=step == "outliers"):
            render_outliers_section(df)

        # ---- 4. categorical encoding (US10)
        with st.expander("4. Categorical encoding", expanded=step == "encoding"):
            render_encoding_section(df)

if training_tab is not None:
    with training_tab:
        st.caption("Feature scaling is fitted on the training rows only (no data leakage).")
        if render_training_split(df):
            X_train = st.session_state[state.X_TRAIN]
            X_test = st.session_state[state.X_TEST]
            if state.auto_advance_enabled() and not step:
                advance(
                    "pages/4_Model.py",
                    f"Split done: {len(X_train)} train rows, {len(X_test)} test rows.",
                )
        X_train = st.session_state[state.X_TRAIN]
        if X_train is not None:
            X_test = st.session_state[state.X_TEST]
            st.caption(f"Current split: {len(X_train):,} training rows and {len(X_test):,} test rows.")
            with preview:
                with st.expander("Training split preview"):
                    st.dataframe(X_train.head())
            next_step("pages/4_Model.py", "Continue to Model")
