import streamlit as st

from core.workspace import output_panel

from components.decision_section import active_report_context, render_decision_section
from core import state
from core.results_export import EXPORT_OPTIONS, available_charts, build_export_files
from core.ui import empty_state, next_step, page_header, require_data

page_header(
    "Export deliverables",
    "Prepare analysis files, trained models and reports for download.",
)

df = require_data()

session = st.session_state
model = session[state.MODEL]
metrics = session[state.METRICS]
X_train = session[state.X_TRAIN]
X_test = session[state.X_TEST]
y_test = session[state.Y_TEST]
task = session[state.MODEL_TASK] or session[state.TASK]

has_results = model is not None and metrics is not None and X_test is not None
requested_artifact = st.query_params.get("artifact")
requested_kind = st.query_params.get("kind")

files_tab, decision_tab = st.tabs(["Files and reports", "Decision brief"])

with files_tab:
    if not has_results:
        empty_state(
            "No trained model yet",
            "You can already export the cleaned dataset. Train a model on the Model "
            "page to unlock the results, the model and the reports.",
        )

    options = {
        key: spec for key, spec in EXPORT_OPTIONS.items() if has_results or not spec["needs_model"]
    }

    initial_choice = [key for key, spec in options.items() if spec["default"]]
    if requested_kind in options:
        initial_choice = [requested_kind]

    with st.container(border=True):
        choice = st.multiselect(
            "What do you want to export?",
            list(options),
            default=initial_choice,
            format_func=lambda key: options[key]["label"],
        )

        chart_names = []
        if has_results and any(options[key]["needs_charts"] for key in choice):
            chart_choices = available_charts(model, task)
            chart_names = st.multiselect(
                "Charts to include in the reports and the PNG archive",
                chart_choices,
                default=chart_choices,
            )

        prepare = st.button("Prepare files", type="primary", disabled=not choice)

    if prepare:
        with st.spinner("Preparing your files..."):
            try:
                files, notes = build_export_files(
                    choice,
                    df=df,
                    source=state.get_source(),
                    target=session[state.TARGET],
                    features=session[state.FEATURES],
                    task=task,
                    model=model,
                    model_name=session[state.MODEL_NAME],
                    metrics=metrics,
                    X_train=X_train,
                    X_test=X_test,
                    y_test=y_test,
                    chart_names=chart_names,
                    report_context=active_report_context(session[state.MODEL_NAME], task),
                )
            except Exception as error:  # readable message instead of a traceback
                state.log_event("Export", f"Export failed · {error}", level="Error")
                st.error(f"Export failed: {error}")
                st.stop()
        state.set_export_files(files)
        if requested_artifact is not None and requested_artifact not in files:
            del st.query_params["artifact"]
            requested_artifact = None
        for note in notes:
            st.warning(note)

    ready = state.get_available_export_files()
    with output_panel():
        if requested_artifact is not None:
            info = ready.get(requested_artifact)
            if info is None:
                st.caption("This artifact is unavailable. Prepare the file again to download it.")
                ready = {}
            else:
                ready = {requested_artifact: info}

        if ready:
            st.subheader("Selected artifact" if requested_artifact else "Your files")
            columns = st.columns(1 if len(ready) == 1 else 2)
            for index, (name, info) in enumerate(ready.items()):
                with columns[index % len(columns)]:
                    st.download_button(
                        f"Download {name}",
                        data=info["data"],
                        file_name=name,
                        mime=info["mime"],
                        key=f"download_{name}",
                        on_click=state.mark_exported,
                        width="stretch",
                    )
                    st.caption(f"{info['description']} ({len(info['data']) / 1024:.1f} KB)")
        elif requested_artifact is None:
            st.caption("Prepared files and reports will appear here.")

with decision_tab:
    with st.container(border=True):
        render_decision_section()

if has_results:
    next_step("pages/9_Predict.py", "Predict on new data")
