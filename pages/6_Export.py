import streamlit as st

from core import state
from core.results_export import EXPORT_OPTIONS, available_charts, build_export_files
from core.ui import next_step, page_header, pipeline_tracker, require_data, setup_page, sticker

setup_page("Export", "export")
page_header("export", "Export", "Download your data, results, trained model and reports.")
pipeline_tracker()

df = require_data()

session = st.session_state
model = session[state.MODEL]
metrics = session[state.METRICS]
X_train = session[state.X_TRAIN]
X_test = session[state.X_TEST]
y_test = session[state.Y_TEST]
task = session[state.TASK]

has_results = model is not None and metrics is not None and X_test is not None

if not has_results:
    sticker(
        "No trained model yet",
        "You can already export the cleaned dataset. Train a model on the Model "
        "page to unlock the results, the model and the reports.",
        empty=True,
    )
    st.write("")

options = {
    key: spec for key, spec in EXPORT_OPTIONS.items() if has_results or not spec["needs_model"]
}

choice = st.multiselect(
    "What do you want to export?",
    list(options),
    default=[key for key, spec in options.items() if spec["default"]],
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

if st.button("Prepare files", type="primary", disabled=not choice):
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
            )
        except Exception as error:  # readable message instead of a traceback
            st.error(f"Export failed: {error}")
            st.stop()
    state.set_export_files(files)
    for note in notes:
        st.warning(note)

# Files prepared for an older model are hidden once a new model is trained.
ready = {
    name: info
    for name, info in state.get_export_files().items()
    if info["model_id"] in (None, id(model))
}

if ready:
    st.subheader("Your files")
    columns = st.columns(3)
    for index, (name, info) in enumerate(ready.items()):
        with columns[index % 3]:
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

if has_results:
    st.divider()
    next_step("pages/9_Predict.py", "Predict on new data")