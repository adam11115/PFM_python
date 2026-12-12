"""Overview of the current analysis."""

import streamlit as st

from core import state
from core.ui import next_step, next_step_page, page_header
from core.workspace import pipeline_progress

_NEXT_ACTIONS = (
    "Import a dataset using the Data menu.",
    "Open Explore data to review distributions and relationships.",
    "Open Prepare data to clean the dataset and create a train/test split.",
    "Choose an algorithm from the ML menu and train it in the workspace.",
    "Open Results to inspect the trained model.",
    "Open Export to prepare your files and reports.",
)

page_header("Analysis overview", "Follow your analysis from the first dataset to the final report.")

df = state.get_df()
clustering = state.get_clustering()
completed = pipeline_progress()
optional = {2} if clustering is not None and not completed[2] else set()
next_index = next(
    (index for index, done in enumerate(completed) if not done and index not in optional),
    None,
)

actions, session = st.columns([1.65, 1], gap="medium")
with actions:
    with st.container(key="overview_hero"):
        if df is None:
            st.header("Start with a dataset", anchor=False)
            st.write("Choose an import method in the Data menu to begin.")
        elif next_index is None:
            st.header("Analysis complete", anchor=False)
            st.write("Your evaluation and export files are available in the workspace.")
        else:
            st.header("Continue your analysis", anchor=False)
            st.write(_NEXT_ACTIONS[next_index])

        finished = sum(completed)
        eligible = len(completed) - len(optional)
        st.html(
            '<div class="wb-workflow-meter">'
            f'<span><strong>{finished}</strong> of {eligible} stages complete</span>'
            f'<progress value="{finished}" max="{eligible}" aria-label="Analysis progress"></progress>'
            '</div>'
        )

        target = next_step_page()
        if target:
            next_step(*target)

with session:
    with st.container(key="overview_session"):
        st.subheader("Current session")
        if df is None:
            st.caption("No dataset loaded")
        else:
            st.text(state.get_source() or "Dataset")
            rows, columns, steps = st.columns(3)
            rows.metric("Rows", len(df), format="localized")
            columns.metric("Columns", df.shape[1], format="localized")
            steps.metric("Steps", len(state.history_labels()), format="localized")
            name = st.session_state[state.MODEL_NAME] or ("K-Means" if clustering else "")
            st.caption(f"Model · {name or 'Untrained'}")
