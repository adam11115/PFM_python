import streamlit as st

from core.ui import page_header, setup_page

setup_page("Help", "💡")
page_header("💡", "Help", "A quick guide to each stage of the app.", "#FFF4C9")

guide = {
    "📥 Data": "Import a CSV, load a dataset from a URL or OpenML, or build a small table by hand.",
    "🔭 Explore": "Check column types, missing values and distributions before changing anything.",
    "🧼 Preprocess": "Fill missing values, treat outliers, encode categories and scale numbers. Every step can be undone from the sidebar.",
    "🤖 Model": "Choose the target column, pick an algorithm and train it.",
    "📊 Results": "Read the metrics and charts to judge the model.",
    "📦 Export": "Download the results, the trained model and the charts.",
}
for title, text in guide.items():
    with st.expander(title):
        st.write(text)