"""Import or build a dataset and inspect its profile."""

import streamlit as st

from core.workspace import output_panel

from components.quality import render_quality_profile
from core.importer import dataset_importer, dataset_overview
from core.manual import manual_dataset_builder
from core.state import auto_advance_enabled, get_df, get_source
from core.ui import advance, next_step, page_header

view = st.query_params.get("view")
source = st.query_params.get("source", "")
df = get_df()


def _on_dataset_loaded() -> None:
    if auto_advance_enabled() and not source and not view:
        advance("pages/2_Explore.py", "Dataset ready.")
    st.rerun()


if view == "profile":
    page_header("Dataset profile", get_source() or "Inspect the dataset in this session.")
    if df is None:
        st.info("Choose an import method in the Data menu.")
    else:
        st.success(f"Dataset ready · {len(df):,} rows and {df.shape[1]:,} columns")
        st.caption("See the dataset profile and quality checks in Output.")
else:
    page_header(
        "Data sources",
        "Import a file, connect to an online data source or create a small dataset.",
    )
    if df is not None:
        st.success(f"Dataset ready · {len(df):,} rows and {df.shape[1]:,} columns")
    with st.container(border=True):
        if view == "table":
            st.subheader("Build a table")
            if manual_dataset_builder():
                _on_dataset_loaded()
        elif source:
            st.subheader("Import dataset")
            if dataset_importer(source):
                _on_dataset_loaded()
        else:
            import_tab, manual_tab = st.tabs(["Import dataset", "Build a table"])
            with import_tab:
                if dataset_importer():
                    _on_dataset_loaded()
            with manual_tab:
                if manual_dataset_builder():
                    _on_dataset_loaded()

if df is not None:
    with output_panel():
        profile, quality = st.tabs(["Dataset profile", "Data quality"])
        with profile:
            dataset_overview()
        with quality:
            render_quality_profile(df)
    next_step("pages/2_Explore.py", "Continue to Explore")
