"""Streamlit entry point for the machine learning workspace."""

import streamlit as st

from core.ui import NAVIGATION, setup_workspace
from core.workspace import PIPELINE_PAGES, run_workspace

st.set_page_config(
    page_title="ML Workbench",
    page_icon=":material/monitoring:",
    layout="wide",
)

pages = {
    group: [st.Page(path, title=title, icon=icon, default=path == "pages/0_Overview.py")
            for path, title, icon in entries]
    for group, entries in NAVIGATION.items()
}
current_page = st.navigation(
    {**pages, "Pipeline": [st.Page(path, title=title, icon=icon)
                           for path, title, icon in PIPELINE_PAGES]},
    position="hidden",
)
# Keep the browser URL in sync when an internal link changes the view on the same page.
params = {key: st.query_params.get_all(key) for key in st.query_params}
route = (current_page.url_path, params)
if route != st.session_state.get("_workspace_route"):
    st.session_state["_workspace_route"] = route
    if params:
        st.query_params.update(params)

setup_workspace(pages, current_page)
run_workspace(current_page)
