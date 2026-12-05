"""Streamlit section for the Results page: model comparison table (US28).

Use it from pages/5_Results.py with render_comparison_section().
"""

import streamlit as st

from core import state
from core.evaluation import compare_models


def render_comparison_section():
    """Show every model trained on the current split, best one first."""
    st.subheader("Model comparison")
    task = st.session_state[state.TASK]
    runs = {
        name: run["metrics"]
        for name, run in st.session_state[state.RUNS].items()
        if run["task"] == task
    }
    if len(runs) < 2:
        st.info(
            "Train at least two models on the Model page "
            "(same split) to compare them here."
        )
        return
    try:
        table = compare_models(runs)
    except ValueError as error:
        st.error(str(error))
        return
    st.dataframe(table)
    st.caption("Test-set metrics. The best model is in the first row.")