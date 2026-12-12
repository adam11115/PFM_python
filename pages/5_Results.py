"""Results page: evaluation metrics (US24, US25), cross-validation (US26),
classification plots (US31) and model comparison (US28).
"""

import streamlit as st

from core.workspace import output_panel

from components.classification_section import render_classification_section
from components.clustering_section import render_clustering_results
from components.comparison_section import render_comparison_section
from components.diagnostics import render_regression_explorer
from core.analysis import PRIMARY_METRICS, describe_score
from core import state
from core.ui import empty_state, next_step, page_header, page_link, require_data


def render_regression_metrics(metrics):
    """Display regression evaluation metrics (US24)."""

    st.subheader("Regression metrics")

    metric_columns = st.columns(4)

    descriptions = {
        "MAE": "Average absolute prediction error. Lower is better.",
        "MSE": "Average squared prediction error. Lower is better.",
        "RMSE": "Root mean squared error. Lower is better.",
        "R2": "Explained variance. Closer to 1 is generally better.",
    }

    for column, name in zip(metric_columns, ["MAE", "MSE", "RMSE", "R2"]):
        value = metrics.get(name)

        if value is not None:
            column.metric(name, f"{value:.4f}")
            column.caption(descriptions[name])


def render_classification_metrics(metrics):
    """Display classification evaluation metrics (US25)."""

    st.subheader("Classification metrics")

    metric_columns = st.columns(4)

    names = ["Accuracy", "Precision", "Recall", "F1-score"]

    descriptions = {
        "Accuracy": "Proportion of correct predictions.",
        "Precision": "Weighted precision across classes.",
        "Recall": "Weighted recall across classes.",
        "F1-score": "Weighted harmonic mean of precision and recall.",
    }

    for column, name in zip(metric_columns, names):
        value = metrics.get(name)

        if value is not None:
            column.metric(name, f"{value:.4f}")
            column.caption(descriptions[name])


def render_cross_validation(cv_result):
    """Display cross-validation results (US26)."""

    st.subheader("Cross-validation")

    if cv_result is None:
        st.info(
            "Cross-validation was not performed. "
            "Enable the K-fold option on the Model page and train again."
        )
        return

    mean = cv_result.get("Mean")
    std = cv_result.get("Std")
    scores = cv_result.get("Scores", [])
    scoring = cv_result.get("Scoring")

    col1, col2, col3 = st.columns(3)

    if mean is not None:
        col1.metric("Mean score", f"{mean:.4f}")

    if std is not None:
        col2.metric("Standard deviation", f"{std:.4f}")

    col3.metric("Number of folds", len(scores))

    if scoring:
        st.caption(f"Scoring method: {scoring}")

    if scores:
        st.write("Score for each fold:")

        score_table = {
            "Fold": [f"Fold {i + 1}" for i in range(len(scores))],
            "Score": [round(float(score), 4) for score in scores],
        }

        st.dataframe(score_table, width="stretch")

        st.bar_chart(score_table, x="Fold", y="Score", height=250)


def render_saved_run(run_id: str) -> None:
    run = next((entry for entry in state.get_experiments() if str(entry["id"]) == run_id), None)
    if run is None:
        page_header("Run unavailable", "Choose a completed experiment from Runs in Resources.")
        empty_state("Run unavailable", "This run is no longer available in this session.")
        return

    page_header(f"Run {run['id']} · {run['algorithm']}", run["source"] or "Experiment details")
    task = run["task"]
    with st.container(key="results_lead"):
        st.subheader(task.capitalize())
        st.caption(f"Target · {run['target']}" if run["target"] is not None else "Unsupervised task")
        train, test, features = st.columns(3)
        train.metric("Fit rows", f"{run['n_train']:,}")
        test.metric("Test rows", f"{run['n_test']:,}" if run["n_test"] is not None else "—")
        features.metric("Features", f"{len(run['features']):,}")
        if run["split_id"]:
            st.caption(f"Split · {run['split_id']}")

    with output_panel():
        metrics_tab, settings_tab = st.tabs(["Saved metrics", "Run settings"])
        with metrics_tab:
            st.dataframe(
                [
                    {
                        "Metric": name,
                        "Score": describe_score(value),
                        "Reference": describe_score(run["baseline"].get(name)),
                    }
                    for name, value in run["metrics"].items()
                ],
                hide_index=True,
            )
            if run["validation"]:
                render_cross_validation(run["validation"])
        with settings_tab:
            st.caption("Features · " + ", ".join(map(str, run["features"])))
            if run["params"]:
                st.dataframe(
                    [{"Setting": name, "Value": str(value)} for name, value in run["params"].items()],
                    hide_index=True,
                )
            if run["cleaning_steps"]:
                st.caption("Preparation · " + " → ".join(run["cleaning_steps"]))


requested_run = st.query_params.get("run")
if requested_run is not None:
    render_saved_run(requested_run)
    st.stop()

page_header(
    "Evaluate results",
    "Review test-set metrics, inspect diagnostic charts and compare trained models.",
)

df = require_data()
task = st.session_state[state.TASK]
model = st.session_state[state.MODEL]
metrics = st.session_state[state.METRICS]
cv_result = st.session_state[state.CV_RESULT]
clustering = state.get_clustering()

clustering_requested = st.query_params.get("view") == "clustering"
clustering_active = clustering is not None and (clustering_requested or task == "clustering" or model is None)
supervised_active = model is not None and metrics is not None and not clustering_active
show_validation = supervised_active and task in {"classification", "regression"}

if clustering_active:
    with st.container(key="results_lead"):
        st.subheader("K-Means")
        st.metric("Silhouette", describe_score(clustering["metrics"].get("Silhouette")))
        st.caption(f"{len(df):,} fitted rows · {len(clustering['columns']):,} features")
elif supervised_active:
    metric = PRIMARY_METRICS.get(task)
    features = st.session_state[state.X_TEST]
    target = st.session_state[state.Y_TEST]
    with st.container(key="results_lead"):
        name, score = st.columns([1.45, 1])
        with name:
            st.subheader(st.session_state[state.MODEL_NAME] or "Trained model")
            st.caption(f"{len(features):,} held-out test rows" if features is not None else "Test-set evaluation")
        if metric:
            score.metric(metric, describe_score(metrics.get(metric)))
    if task == "regression":
        render_regression_metrics(metrics)
    elif task == "classification":
        render_classification_metrics(metrics)
else:
    empty_state(
        "No evaluation results yet",
        "Train an algorithm on the Model page to see performance metrics and diagnostics.",
    )

with st.container(key="results_wide"):
    sections = ["Diagnostics", "Compare experiments"]
    if show_validation:
        sections.append("Cross-validation")
    tabs = st.tabs(sections)
    with tabs[0]:
        if clustering_active:
            render_clustering_results(df)
        elif supervised_active and task == "classification":
            render_classification_section()
        elif supervised_active and task == "regression" and features is not None and target is not None and len(features):
            st.subheader("Predicted versus actual")
            render_regression_explorer(model, features, target)
        else:
            st.caption("No diagnostics to display.")
    with tabs[1]:
        render_comparison_section()
    if show_validation:
        with tabs[2]:
            render_cross_validation(cv_result)

if supervised_active or clustering_active:
    with st.container(horizontal=True):
        page_link(
            "pages/9_Predict.py", "Try a what-if scenario", ":material/online_prediction:",
            query_params={"view": "scenario"},
        )
    next_step("pages/6_Export.py", "Continue to Export")
