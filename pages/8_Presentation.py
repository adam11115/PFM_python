"""Presentation view for demonstrating the live analysis with keyboard navigation."""

import pandas as pd
import streamlit as st

from core import state
from core.analysis import BASELINE_NAMES, PRIMARY_METRICS, dataset_counts, describe_score
from core.ui import page_header, page_link, require_data

STAGES = ("Data", "Preparation", "Comparison", "Conclusion")
STAGE_KEY = "presentation_stage"
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE", "Inertia"}


def move_stage(offset: int) -> None:
    """Navigate relative to the latest selection, including after a rerun."""
    index = STAGES.index(st.session_state[STAGE_KEY])
    st.session_state[STAGE_KEY] = STAGES[min(max(index + offset, 0), len(STAGES) - 1)]


page_header("Presentation", "Present the real inputs, methods and findings of the current session.")
df = require_data()
stage = st.radio("Presentation stage", STAGES, horizontal=True, key=STAGE_KEY)
full = st.toggle("Presentation layout", key="presentation_full_screen")
runs = state.get_experiments()
selected = state.get_selected_experiment()
index = STAGES.index(stage)

toolbar = st.columns([1, 1, 2] if full else 2)
previous, following = toolbar[:2]
previous.button(
    "Previous", key="presentation_previous", disabled=index == 0,
    on_click=move_stage, args=(-1,), icon=":material/arrow_back:",
)
following.button(
    "Next", key="presentation_next", disabled=index == len(STAGES) - 1,
    on_click=move_stage, args=(1,), icon=":material/arrow_forward:",
)
if full:
    with toolbar[2]:
        page_link("pages/0_Overview.py", "Back to overview", ":material/dashboard:")

with st.container(key="presentation_full" if full else "presentation_screen"):
    if stage == "Data":
        st.header("What are we analysing?")
        st.text(state.get_source() or "Dataset")
        counts = selected.get("prepared_counts") if selected else None
        cols = st.columns(3)
        for col, (label, value) in zip(cols, (counts or dataset_counts(df)).items()):
            col.metric(label, value, format="localized")
        if selected:
            objective = state.get_decision_notes(selected["id"]).get("objective")
            if objective:
                st.text(objective)
        if not selected or selected["split_id"] == st.session_state[state.SPLIT_ID]:
            st.dataframe(df.head(6), hide_index=True)
    elif stage == "Preparation":
        st.header("How were the inputs prepared?")
        before = st.session_state[state.DF_RAW]
        imported = selected.get("original_counts") if selected else None
        prepared = selected.get("prepared_counts") if selected else None
        if before is not None:
            st.table(pd.DataFrame({
                "Imported": imported or dataset_counts(before),
                "Prepared": prepared or dataset_counts(df),
            }))
        labels = selected.get("cleaning_steps", []) if selected else state.history_labels()
        if labels:
            st.write(pd.DataFrame({"Applied transformations": labels}))
        train, test = st.session_state[state.X_TRAIN], st.session_state[state.X_TEST]
        if selected and selected["n_test"] is not None:
            st.caption(
                f"{selected['n_train']:,} train rows · {selected['n_test']:,} test rows · Split {selected['split_id']}"
            )
        elif train is not None and test is not None:
            st.caption(f"{len(train):,} train rows · {len(test):,} test rows · Split {st.session_state[state.SPLIT_ID]}")
        elif st.session_state[state.TASK] == "clustering":
            st.caption("Clustering uses the selected features from all rows.")
        elif full:
            page_link("pages/3_Preprocess.py", "Prepare the training data", ":material/arrow_forward:")
        else:
            st.caption("The split can be created in Prepare data.")
    elif stage == "Comparison":
        st.header("How do the experiments compare?")
        if selected:
            task = selected["task"]
            metric = PRIMARY_METRICS[task]
            comparable = [
                run for run in runs if run["task"] == task
                and (run["split_id"] == selected["split_id"] if selected["split_id"] else run is selected)
            ]
            # Re-running the same configuration counts once: keep the latest run.
            latest = {}
            for run in comparable:
                params = sorted(run["params"].items(), key=lambda item: item[0])
                latest[(run["algorithm"], repr(params), repr(run["features"]), run["target"])] = run
            comparable = list(latest.values())

            table = pd.DataFrame([
                {
                    "Experiment": f"{run['algorithm']} · {run['id']}",
                    metric: run["metrics"].get(metric),
                    "Scope": f"Test · {run['n_test']:,} rows" if run["n_test"] is not None else "Clustering fit",
                }
                for run in comparable
            ])
            table[metric] = pd.to_numeric(table[metric], errors="coerce")
            lower_is_better = metric in LOWER_IS_BETTER
            table = table.sort_values(
                metric, ascending=lower_is_better, na_position="last"
            ).reset_index(drop=True)

            # The baseline is a reference, not a bar: it would squash the real differences.
            baseline = selected["baseline"].get(metric) if selected["baseline"] else None
            if table[metric].notna().any():
                st.bar_chart(
                    table, x="Experiment", y=metric, sort=False, horizontal=True,
                    height=max(220, 50 * len(table)),
                )
                st.caption(f"Best first. {'Lower' if lower_is_better else 'Higher'} {metric} is better.")
            if baseline is not None and pd.notna(table[metric].iloc[0]):
                best = float(table[metric].iloc[0])
                text = (
                    f"Baseline ({BASELINE_NAMES[task]}): {metric} {float(baseline):.4f}. "
                    f"Best experiment: {table['Experiment'].iloc[0]}, {metric} {best:.4f}"
                )
                if lower_is_better and baseline > 0:
                    text += f", {(baseline - best) / baseline:.0%} lower than the baseline."
                else:
                    text += "."
                st.info(text)

            shown = table
            if baseline is not None:
                shown = pd.concat([
                    table,
                    pd.DataFrame([{
                        "Experiment": f"Baseline · {BASELINE_NAMES[task]}",
                        metric: baseline,
                        "Scope": "Same test rows",
                    }]),
                ], ignore_index=True)
            st.dataframe(
                shown, hide_index=True,
                column_config={metric: st.column_config.NumberColumn(format="%.4f")},
            )
            if full:
                page_link("pages/5_Results.py", "Inspect the evaluation", ":material/arrow_forward:")
        elif full:
            page_link("pages/4_Model.py", "Train a first model", ":material/arrow_forward:")
        else:
            st.caption("Train a model in Model setup to compare experiments.")
    else:
        st.header("What would we use and why?")
        if selected:
            metric = PRIMARY_METRICS[selected["task"]]
            st.subheader(selected["algorithm"])
            st.metric(metric, describe_score(selected["metrics"].get(metric)))
            if selected["n_test"] is not None:
                st.caption(f"Experiment {selected['id']} · {selected['n_test']:,} held-out test rows")
            else:
                st.caption(f"Experiment {selected['id']} · {selected['n_train']:,} clustered rows")
            notes = state.get_decision_notes(selected["id"])
            if notes.get("rationale"):
                st.text(notes["rationale"])
            if notes.get("limits"):
                st.caption(f"Limitations · {notes['limits']}")
            if full:
                page_link("pages/6_Export.py", "Document the decision", ":material/arrow_forward:")
        else:
            st.info("Train and evaluate a model before presenting a conclusion.")
            if full:
                page_link("pages/4_Model.py", "Open model training", ":material/arrow_forward:")