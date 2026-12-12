"""Compare saved experiments, their parameters and train-only baselines."""

import pandas as pd
import streamlit as st

from core import state
from core.analysis import BASELINE_NAMES, PRIMARY_METRICS, describe_score
from core.evaluation import compare_models


def _name(run: dict) -> str:
    return f"{run['algorithm']} · run {run['id']}"


def _run_card(run: dict) -> None:
    metric = PRIMARY_METRICS[run["task"]]
    st.markdown(f"**{_name(run)}**")
    st.metric(metric, describe_score(run["metrics"].get(metric)))
    if run["n_test"] is None:
        st.caption(f"{run['n_train']:,} clustered rows")
    else:
        st.caption(f"{run['n_train']:,} train · {run['n_test']:,} test · Split {run['split_id']}")
    st.text(f"Target: {run['target']}" if run["target"] is not None else "Unsupervised task")
    with st.expander("Parameters and inputs"):
        st.json({
            "Parameters": run["params"],
            "Features": run["features"],
            "Validation": {name: value for name, value in run["validation"].items() if name != "Scores"},
        }, expanded=True)


def render_comparison_section() -> None:
    """Choose two experiments or compare one experiment with its baseline."""
    st.subheader("Compare experiments")
    task = st.session_state[state.TASK]
    runs = [run for run in state.get_experiments() if run["task"] == task]
    if not runs:
        legacy = {
            name: run["metrics"] for name, run in st.session_state[state.RUNS].items()
            if run["task"] == task
        }
        if len(legacy) >= 2:
            st.dataframe(compare_models(legacy), hide_index=True)
        else:
            st.caption("Train a model to compare its results with another experiment or a baseline.")
        return

    by_id = {run["id"]: run for run in runs}
    metric = PRIMARY_METRICS[task]
    left, right = st.columns(2)
    with left:
        first = st.selectbox("First experiment", list(by_id), index=len(runs) - 1,
                             format_func=lambda key: _name(by_id[key]), key="compare_run_one")
        _run_card(by_id[first])
    first_run = by_id[first]
    options = [run["id"] for run in runs if run["id"] != first]
    if first_run["baseline"]:
        options.insert(0, "baseline")
    if options:
        with right:
            second = st.selectbox(
                "Compare with", options,
                format_func=lambda key: BASELINE_NAMES[task] if key == "baseline" else _name(by_id[key]),
                key="compare_run_two",
            )
            if second == "baseline":
                st.markdown(f"**Baseline · {BASELINE_NAMES[task]}**")
                st.metric(metric, describe_score(first_run["baseline"].get(metric)))
                st.caption("Fitted on the training targets and scored on the same test rows.")
            else:
                _run_card(by_id[second])
        if second != "baseline":
            second_run = by_id[second]
            if first_run["split_id"] and first_run["split_id"] == second_run["split_id"]:
                st.success("Both experiments use the same train/test split.")
            elif first_run["split_id"]:
                st.info("The test splits differ. Read these scores with their evaluation context.")
            else:
                st.caption("Clustering scores describe the fitted groups and selected features.")
    else:
        with right:
            st.caption("Run another experiment to compare configurations.")

    with st.expander("All experiments for this task"):
        st.dataframe(
            pd.DataFrame([
                {"Experiment": _name(run), metric: run["metrics"].get(metric),
                 "Train or fit rows": run["n_train"], "Test rows": run["n_test"],
                 "Split": run["split_id"] or "Clustering"}
                for run in reversed(runs)
            ]),
            hide_index=True,
        )
