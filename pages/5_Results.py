"""Results page: evaluation metrics (US24, US25), cross-validation (US26),
classification plots (US31) and model comparison (US28).
"""

import streamlit as st

from components.classification_section import render_classification_section
from components.clustering_section import render_clustering_results
from components.comparison_section import render_comparison_section
from core import state
from core.ui import next_step, page_header, pipeline_tracker, require_data, setup_page


state.init_state()

setup_page("Results", "results")
page_header("results", "Results", "See how well your model performs.")
pipeline_tracker()

df = require_data()

task = st.session_state[state.TASK]
model = st.session_state[state.MODEL]
metrics = st.session_state[state.METRICS]
cv_result = st.session_state[state.CV_RESULT]
clustering = state.get_clustering()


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

        # Center and reduce the cross-validation chart.
        left, center, right = st.columns([1, 3, 1])

        with center:
            st.bar_chart(
                score_table,
                x="Fold",
                y="Score",
                width="stretch",
            )


if clustering is not None and (task == "clustering" or model is None):
    st.caption("Model: K-Means | Task: clustering")
    render_clustering_results(df)

elif model is None or metrics is None:
    st.info(
        "No evaluation results yet. "
        "Go to the Model page, configure an algorithm and train it first."
    )

else:
    st.caption(
        f"Model: {st.session_state[state.MODEL_NAME]} | "
        f"Task: {task}"
    )

    if task == "regression":
        render_regression_metrics(metrics)

    elif task == "classification":
        render_classification_metrics(metrics)

        # US31 belongs to Dev D. Reuse the existing component.
        # Center and constrain the classification plots.
        left, center, right = st.columns([1, 3, 1])

        with center:
            render_classification_section()

    else:
        st.warning("Unknown task. Please train the model again.")

    st.divider()
    render_cross_validation(cv_result)


# US28: model comparison belongs to Dev B. Keep the existing component.
st.divider()
render_comparison_section()

st.divider()
next_step("pages/6_Export.py", "Continue to Export")