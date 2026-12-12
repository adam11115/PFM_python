"""Decision brief and report context for saved experiments."""

import streamlit as st

from core import state
from core.analysis import BASELINE_NAMES, PRIMARY_METRICS, decision_card_html, describe_score

FIELDS = (
    ("objective", "Analysis objective", 220),
    ("rationale", "Why retain this model?", 550),
    ("limits", "Limitations to communicate", 440),
)


def _brief_fields(run: dict, notes: dict) -> dict:
    metric = PRIMARY_METRICS[run["task"]]
    fields = {
        "Objective": notes.get("objective") or f"{run['task'].capitalize()} analysis",
        "Dataset": run["source"] or "Dataset",
        "Selected experiment": f"{run['algorithm']} · run {run['id']}",
        "Target": run["target"] if run["target"] is not None else "Unsupervised task",
        metric: describe_score(run["metrics"].get(metric)),
    }
    if run["n_test"] is not None:
        fields["Evaluation"] = f"{run['n_test']:,} test rows · Split {run['split_id']}"
        fields["Reference"] = (
            f"{BASELINE_NAMES[run['task']]} · {describe_score(run['baseline'].get(metric))}"
        )
    else:
        fields["Evaluation"] = f"Clustering fit · {run['n_train']:,} rows"
    return fields


def render_decision_section() -> None:
    """Save notes per experiment and offer a printable HTML brief."""
    runs = state.get_experiments()
    st.subheader("Model decision brief")
    if not runs:
        st.caption("Train a model to create a decision brief with its evaluation results.")
        return

    by_id = {run["id"]: run for run in runs}
    selected = state.get_selected_experiment()
    st.selectbox(
        "Experiment to retain", list(by_id),
        index=list(by_id).index(selected["id"]),
        format_func=lambda key: f"{by_id[key]['algorithm']} · run {key}",
        key="decision_choice",
        on_change=lambda: state.select_experiment(st.session_state["decision_choice"]),
    )
    selected = state.get_selected_experiment()
    run_id = selected["id"]
    notes = state.get_decision_notes(run_id)
    with st.form(f"decision_form_{run_id}"):
        edited_notes = {
            field: st.text_area(
                label, value=notes.get(field, ""), max_chars=maximum,
                key=f"decision_{run_id}_{field}", height=75,
            )
            for field, label, maximum in FIELDS
        }
        saved = st.form_submit_button("Save decision", type="primary")
    if saved:
        state.save_decision_notes(run_id, edited_notes)
        notes = edited_notes
    if not notes:
        st.caption("Save the decision to make this brief available for download and presentation.")
        return

    st.success(f"Decision saved for run {run_id}.")
    st.download_button(
        "Download decision brief (HTML)",
        data=decision_card_html(
            _brief_fields(selected, notes), notes.get("rationale", ""), notes.get("limits", ""),
        ),
        file_name=f"model-decision-{run_id}.html",
        mime="text/html",
        on_click=state.mark_exported,
        icon=":material/download:",
    )


def active_report_context(model_name: str, task: str | None) -> dict:
    """Describe the fitted model behind the standard report."""
    run = next(
        (item for item in reversed(state.get_experiments())
         if item["algorithm"] == model_name and item["task"] == task
         and item["split_id"] == st.session_state[state.SPLIT_ID]),
        None,
    )
    context = {"preparation": {"Cleaning operations": state.history_labels()}}
    if run:
        notes = state.get_decision_notes(run["id"])
        context["evaluation_context"] = {
            "Experiment": run["id"],
            "Train/test split": run["split_id"],
            "Reference model": BASELINE_NAMES.get(task, ""),
            "Reference scores": run["baseline"],
            "Cross-validation": {key: value for key, value in run["validation"].items() if key != "Scores"},
        }
        context["decision"] = {label: notes[field] for field, label, _ in FIELDS if notes.get(field)}
    return context
