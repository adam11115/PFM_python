import streamlit as st
from core.ui import setup_page, page_header, pipeline_tracker
from core.manual import manual_dataset_builder
from core.importer import dataset_importer, dataset_overview

setup_page("Data", icon="📥")
page_header("📥", "Import Dataset", "Import a CSV, load one from a URL, or type a small table by hand.", color="#FF8DB9")
pipeline_tracker()


tab_import, tab_manual = st.tabs(["📁 Import a dataset", "✍️ Build a dataset by hand"])

with tab_import:
       
       if dataset_importer():
        st.toast("Dataset ready")
        st.rerun()
    
    

with tab_manual:
    
    if manual_dataset_builder():
        st.toast("Dataset ready")
        st.rerun()

st.divider()
dataset_overview()