"""US1 / US2 / US3 interface: load a dataset from a file, a sample, a link or OpenML.

Call ``dataset_importer()`` inside the import tab of 1_Data.py and
``dataset_overview()`` below the tabs. All the loading logic lives in
core/data_loader.py and core/preprocessing.py: this module only draws widgets
and hands the result to ``core.state.set_dataset`` like every other importer.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st


from core.data_loader import (
    list_samples,
    load_file,
    load_from_url,
    load_openml,
    load_sample,
)
from core.preprocessing import summarize
from core.state import get_df, get_source, log_event, set_dataset

_SOURCES = {
    "file": "Upload a file",
    "sample": "Sample dataset",
    "web": "Web link",
    "openml": "OpenML",
}


def _try_load(loader):
    """Run ``loader()``. On failure, show a clear message and return None."""
    try:
        with st.spinner("Loading..."):
            return loader()
    except ValueError as error:  # our own clear messages
        log_event("Data", str(error), level="Error")
        st.error(str(error))
    except Exception as error:  # last safety net for the user interface
        message = f"Could not load the data · {error}"
        log_event("Data", message, level="Error")
        st.error(message)
    return None


def _announce_target(target: str | None) -> None:
    if target:
        st.toast(f"Suggested target column: {target}")


def dataset_importer(preferred_source: str = "") -> bool:
    """Render the importers. Returns True when a dataset was just loaded."""
    sources = list(_SOURCES.values())
    source = _SOURCES.get(preferred_source)
    if source is None:
        source = st.radio(
            "Where does your data come from?", sources, horizontal=True, key="import_source",
        )

    if source == "Upload a file":
        uploaded = st.file_uploader(
            "Choose a CSV, Excel (.xlsx) or JSON file",
            type=["csv", "xlsx", "json"],
            key="import_file",
        )
        if st.button("Load this file", key="import_file_btn", disabled=uploaded is None):
            df = _try_load(lambda: load_file(uploaded))
            if df is not None:
                set_dataset(df, uploaded.name)
                return True

    elif source == "Sample dataset":
        name = st.selectbox("Sample dataset", list_samples(), key="import_sample")
        st.caption(
            "california_housing and titanic are downloaded the first time "
            "(internet needed)."
        )
        if st.button("Load sample", key="import_sample_btn"):
            result = _try_load(lambda: load_sample(name))
            if result is not None:
                df, target = result
                set_dataset(df, f"sample: {name}")
                _announce_target(target)
                return True

    elif source == "Web link":
        url = st.text_input(
            "Link to a CSV, Excel or JSON file",
            placeholder="https://.../data.csv",
            key="import_url",
        )
        file_type = st.selectbox(
            "File type", ["auto", "csv", "xlsx", "json"], key="import_url_type"
        )
        st.caption("Choose a type only if the link does not end with .csv, .xlsx or .json.")
        if st.button("Load from link", key="import_url_btn", disabled=not url.strip()):
            df = _try_load(
                lambda: load_from_url(url, None if file_type == "auto" else file_type)
            )
            if df is not None:
                set_dataset(df, url.strip())
                return True

    else:  # OpenML
        dataset = st.text_input(
            "OpenML dataset name or id",
            placeholder="titanic  or  40945",
            key="import_openml",
        )
        if st.button(
            "Load from OpenML", key="import_openml_btn", disabled=not dataset.strip()
        ):
            result = _try_load(lambda: load_openml(dataset))
            if result is not None:
                df, target = result
                set_dataset(df, f"OpenML: {dataset.strip()}")
                _announce_target(target)
                return True

    return False


def dataset_overview() -> None:
    """Show the dataset currently stored in the session (any importer)."""
    df = get_df()
    st.subheader("Current dataset")
    if df is None:
        st.info("No dataset loaded yet. Use one of the options above.")
        return

    summary = summarize(df)
    st.caption(f"Source: {get_source()}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", summary["n_rows"])
    c2.metric("Columns", summary["n_cols"])
    c3.metric("Duplicate rows", summary["n_duplicates"])
    c4.metric("Missing values", summary["total_missing"])

    st.markdown("**Columns**")
    st.dataframe(summary["columns"], hide_index=True)
    if summary["numeric_stats"] is not None:
        st.markdown("**Numeric summary**")
        st.dataframe(summary["numeric_stats"].round(4))
    st.markdown("**First rows**")
    st.dataframe(df.head(10))
