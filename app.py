import streamlit as st

from core.state import get_df, history_labels
from core.ui import page_header, pipeline_tracker, setup_page, sticker

setup_page("Home", "🧪")

page_header(
    "🧪",
    "From a CSV to a trained model",
    "Import a dataset, clean it, train a model and read the results. Every step happens here.",
    "#FF8DB9",
)

pipeline_tracker()

df = get_df()
if df is None:
    left, _ = st.columns([2, 1])
    with left:
        sticker(
            "Start with a dataset",
            "Import a CSV, load one from a URL or OpenML, or type a small table by hand.",
            empty=True,
        )
    st.page_link("pages/1_Data.py", label="Open Data", icon="📥")
else:
    c1, c2, c3 = st.columns(3)
    with c1:
        sticker("Rows", f"{len(df):,}")
    with c2:
        sticker("Columns", f"{df.shape[1]}")
    with c3:
        sticker("Steps applied", f"{len(history_labels())}")
