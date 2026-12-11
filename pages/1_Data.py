import streamlit as st

from core.importer import dataset_importer
from core.manual import manual_dataset_builder
from core.state import get_df
from core.ui import (
    advance,
    material_icon,
    next_step,
    page_header,
    pipeline_tracker,
    setup_page,
)

setup_page("Data", icon="data")
page_header(
    "data",
    "Import dataset",
    "Import a CSV, load one from a URL, or type a small table by hand.",
)
pipeline_tracker()

tab_import, tab_manual = st.tabs(
    [
        f"{material_icon('upload')} Import a dataset",
        f"{material_icon('manual')} Build a dataset by hand",
    ]
)

with tab_import:
    if dataset_importer():
        advance("pages/2_Explore.py", "Dataset ready.")

with tab_manual:
    if manual_dataset_builder():
        advance("pages/2_Explore.py", "Dataset ready.")

if get_df() is not None:
    st.divider()
    next_step("pages/2_Explore.py", "Continue to Explore")