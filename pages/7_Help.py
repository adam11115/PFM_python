from pathlib import Path

import streamlit as st

from core.ui import page_header, setup_page

ALGORITHMS_DIR = Path(__file__).resolve().parent.parent / "docs" / "algorithms"

setup_page("Help", "💡")
page_header("💡", "Help", "A quick guide to each stage of the app.", "#FFF4C9")

st.subheader("Workflow guide")
guide = {
    "📥 Data": "Import a CSV, load a dataset from a URL or OpenML, or build a small table by hand.",
    "🔭 Explore": "Check column types, missing values and distributions before changing anything.",
    "🧼 Preprocess": "Fill missing values, treat outliers, encode categories and scale numbers. Every step can be undone from the sidebar.",
    "🤖 Model": "Choose the task (classification, regression or clustering), pick an algorithm and train it.",
    "🫧 Clustering": "Inside Model -> clustering: group similar rows with K-Means, inspect the elbow curve and download clusters.",
    "📊 Results": "Read the metrics and charts to judge the model.",
    "📦 Export": "Download the results, the trained model and the charts.",
    "🔮 Predict": "Load a saved .joblib model (or use one in session) and predict on new data.",
}
for title, text in guide.items():
    with st.expander(title):
        st.write(text)

if ALGORITHMS_DIR.is_dir():
    doc_files = sorted(ALGORITHMS_DIR.glob("*.md"))
    if doc_files:
        st.subheader("Algorithm explanations")
        for doc_path in doc_files:
            content = doc_path.read_text(encoding="utf-8").strip()
            first_line = content.splitlines()[0] if content else ""
            title = (
                first_line.lstrip("# ").strip()
                if first_line.startswith("#")
                else doc_path.stem.replace("_", " ").title()
            )
            with st.expander(title):
                st.markdown(content)