"""Compose the center work area, the resource menu, and the bottom output."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from html import escape

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from core import state


@dataclass
class _Panels:
    heading: DeltaGenerator
    output: DeltaGenerator
    empty_output: DeltaGenerator


_panels: ContextVar[_Panels | None] = ContextVar("workspace_panels", default=None)
PIPELINE_PAGES = (
    ("pages/1_Data.py", "Import data", ":material/database:"),
    ("pages/2_Explore.py", "Explore data", ":material/insights:"),
    ("pages/3_Preprocess.py", "Prepare data", ":material/tune:"),
    ("pages/4_Model.py", "Train model", ":material/account_tree:"),
    ("pages/5_Results.py", "Evaluate model", ":material/assessment:"),
    ("pages/6_Export.py", "Export", ":material/download:"),
)


def pipeline_progress() -> list[bool]:
    progress = state.progress()
    progress[2] = st.session_state.get(state.X_TRAIN) is not None
    if state.get_clustering() is not None:
        progress[3:5] = [True, True]
    return progress


def _resource_link(path: str, label: str, detail: str, *, query_params=None) -> None:
    with st.container(gap=None):
        st.page_link(path, label=label, width="stretch", query_params=query_params)
        st.caption(detail)


def _list_items(items: list[tuple[str, str]], empty: str) -> None:
    """Draw a compact list of current session resources."""
    if not items:
        st.caption(empty)
        return

    rows = "".join(
        f"<li><strong>{escape(str(name))}</strong><small>{escape(str(detail))}</small></li>"
        for name, detail in items
    )
    st.html(f'<ul class="wb-resource-list">{rows}</ul>')


def _render_resources(slots: tuple[DeltaGenerator, ...]) -> None:
    pipeline, files, runs, artifacts = slots
    clustering = state.get_clustering()
    with pipeline.container(gap="small"):
        for index, ((path, label, _), done) in enumerate(zip(PIPELINE_PAGES, pipeline_progress())):
            status = "Completed" if done else "Pending"
            if index == 2 and not done and clustering is not None:
                status = "Optional for clustering"
            _resource_link(path, label, status)

    df = state.get_df()
    with files.container(gap="small"):
        if df is None:
            st.caption("Import a dataset to see it here.")
        else:
            _resource_link(
                "pages/1_Data.py", state.get_source() or "Dataset",
                f"{len(df):,} rows · {df.shape[1]:,} columns",
                query_params={"view": "profile"},
            )

    experiments = state.get_experiments()
    with runs.container(gap="small"):
        if not experiments:
            st.caption("Train a model to see its run here.")
        for run in reversed(experiments):
            detail = (
                f"{run['task'].capitalize()} · {run['n_test']:,} test rows"
                if run["n_test"] is not None else f"Clustering · {run['n_train']:,} fit rows"
            )
            _resource_link(
                "pages/5_Results.py", f"Run {run['id']} · {run['algorithm']}", detail,
                query_params={"run": str(run["id"])},
            )

    available = state.get_available_export_files()
    model = st.session_state.get(state.MODEL)
    with artifacts.container(gap="small"):
        for name, info in available.items():
            _resource_link(
                "pages/6_Export.py", name, f"{len(info['data']) / 1024:.1f} KB",
                query_params={"artifact": name},
            )
        if model is not None and not any(name.endswith(".joblib") for name in available):
            _resource_link(
                "pages/6_Export.py", st.session_state.get(state.MODEL_NAME) or "Fitted model",
                "Prepare the trained model file", query_params={"kind": "model_joblib"},
            )
        if clustering is not None:
            _resource_link(
                "pages/5_Results.py", "K-Means downloads", "Cluster labels and fitted model",
                query_params={"view": "clustering"},
            )
        if not available and model is None and clustering is None:
            st.caption("Prepare an export to see it here.")


def _resource_tab() -> str:
    params = st.query_params
    if "artifact" in params or "kind" in params or params.get("view") == "clustering":
        return "Artifacts"
    if "run" in params:
        return "Runs"
    if params.get("view") == "profile":
        return "Files"
    return "Pipeline"


def _render_activity(slots: tuple[DeltaGenerator, ...]) -> None:
    issues, logs, timeline = slots
    events = state.get_workspace_events()
    with issues.container():
        _list_items(
            [(entry["Message"], f"{entry['Stage']} · {entry['Time (UTC)']} UTC")
             for entry in reversed(events) if entry["Level"] == "Error"],
            "No errors recorded.",
        )
    with logs.container():
        if events:
            st.code(
                "\n".join(
                    f"{entry['Time (UTC)']} {entry['Level'].upper()}  {entry['Stage']}  {entry['Message']}"
                    for entry in events
                ),
                language="text",
            )
        else:
            st.caption("Operation logs will appear here.")
    with timeline.container():
        if events:
            st.dataframe(list(reversed(events)), hide_index=True)
        else:
            st.caption("Run an operation to see its timeline.")


def _snapshot() -> tuple:
    events = state.get_workspace_events()
    return (tuple(pipeline_progress()), tuple(state.get_available_export_files()),
            id(events[-1]) if events else None)


def run_workspace(page) -> None:
    """Mount a page and keep resource and activity views in sync."""
    with st.container(key="workspace_shell", horizontal=True, gap=None):
        heading = st.container(key="workspace_heading", gap=None)
        with st.container(key="workspace_tools", gap="small"):
            st.html('<h2 class="wb-pane-title">Resources</h2>')
            tabs = st.tabs(["Pipeline", "Files", "Runs", "Artifacts"], default=_resource_tab())
            resources = tuple(tab.empty() for tab in tabs)
        work = st.container(key="workspace_body", gap="medium")
        with st.container(key="workspace_output", gap=None):
            st.html(
                '<div class="wb-output-bar"><h2 class="wb-pane-title">Output</h2>'
                '<button type="button" class="wb-output-toggle" data-wb-output-toggle '
                'aria-expanded="false"><span class="wb-output-expand">Expand</span>'
                '<span class="wb-output-restore">Restore</span></button></div>'
            )
            with st.container(key="workspace_output_body", gap="small"):
                issues, logs, timeline, preview = st.tabs(
                    ["Issues", "Logs", "Timeline", "Preview"], default="Preview"
                )
                activity = (issues.empty(), logs.empty(), timeline.empty())
                output = preview.container(gap="small")
                empty_output = output.empty()
                empty_output.caption("Previews and generated results appear here.")

    _render_resources(resources)
    _render_activity(activity)
    start = _snapshot()
    token = _panels.set(_Panels(heading, output, empty_output))
    try:
        with work:
            page.run()
    finally:
        _panels.reset(token)

    if _snapshot() != start:
        _render_resources(resources)
        _render_activity(activity)


def heading_panel():
    """Use the workspace heading when the page is served in the app."""
    panels = _panels.get()
    return panels.heading if panels else nullcontext()


@contextmanager
def output_panel():
    """Write generated content into the Preview tab of the bottom pane."""
    panels = _panels.get()
    if panels is None:
        yield
        return

    panels.empty_output.empty()
    with panels.output:
        yield panels.output
