import streamlit as st

from core.ui import page_header, require_data, setup_page

setup_page("Explore", "🔭")
page_header("🔭", "Explore", "Look at your data before you change it.", "#FFD96B")

df = require_data()

st.session_state["explored"] = True
st.info("Charts arrive in Sprint 2 (US6, US7).")