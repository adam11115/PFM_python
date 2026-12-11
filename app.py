import streamlit as st

from core.state import get_df, history_labels
from core.ui import (
    material_icon,
    next_step,
    next_step_page,
    page_header,
    pipeline_tracker,
    setup_page,
    stat_card,
    sticker,
)


def home():
    setup_page("Home", "home")
    page_header(
        "home",
        "From a CSV to a trained model",
        "Import a dataset, clean it, train a model and read the results. Every step happens here.",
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
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            stat_card("Rows", f"{len(df):,}")
        with c2:
            stat_card("Columns", df.shape[1])
        with c3:
            stat_card("Steps applied", len(history_labels()))

    target = next_step_page()
    if target:
        next_step(*target)


# One list of pages: the sidebar menu shows these names and icons, in this order.
PAGES = [
    st.Page(home, title="Home", icon=material_icon("home"), default=True),
    st.Page("pages/1_Data.py", title="Data", icon=material_icon("data")),
    st.Page("pages/2_Explore.py", title="Explore", icon=material_icon("explore")),
    st.Page("pages/3_Preprocess.py", title="Preprocess", icon=material_icon("preprocess")),
    st.Page("pages/4_Model.py", title="Model", icon=material_icon("model")),
    st.Page("pages/5_Results.py", title="Results", icon=material_icon("results")),
    st.Page("pages/6_Export.py", title="Export", icon=material_icon("export")),
    st.Page("pages/9_Predict.py", title="Predict", icon=material_icon("predict")),
    st.Page("pages/7_Help.py", title="Help", icon=material_icon("help")),
]

st.navigation(PAGES).run()