from pathlib import Path

import streamlit as st

from core.ui import material_icon, page_header

ROOT = Path(__file__).resolve().parent.parent
ALGORITHMS_DIR = ROOT / "docs" / "algorithms"
TUTORIAL = ROOT / "docs" / "tutorial.md"

page_header(
    "Help and documentation",
    "A step-by-step tutorial, a guide to each page and an explanation of each algorithm.",
)

GUIDE = [
    ("data", "Data", "Import a CSV, load a dataset from a URL or OpenML, or build a small table by hand."),
    ("explore", "Explore", "Check column types, missing values and distributions before changing anything."),
    ("preprocess", "Preprocess", "Fill missing values, treat outliers, encode categories and scale numbers. Every step can be undone from the sidebar."),
    ("model", "Model", "Choose the task (classification, regression or clustering), pick an algorithm and train it."),
    ("clustering", "Clustering", "Inside Model, choose clustering: group similar rows with K-Means, inspect the elbow curve and download the clusters."),
    ("results", "Results", "Read the metrics and charts to judge the model, and compare the models you trained."),
    ("export", "Export", "Download the results, the trained model, the reports and the charts."),
    ("predict", "Predict", "Load a saved .joblib model (or use the one in this session) and predict on new data."),
]

tab_tutorial, tab_guide, tab_algorithms = st.tabs(
    [
        f"{material_icon('tutorial')} Tutorial",
        f"{material_icon('info')} Page guide",
        f"{material_icon('model')} Algorithms",
    ]
)

with tab_tutorial:
    if TUTORIAL.is_file():
        content = TUTORIAL.read_text(encoding="utf-8")
        st.download_button(
            "Download the tutorial (Markdown)",
            data=content,
            file_name="tutorial.md",
            mime="text/markdown",
            icon=material_icon("export"),
            key="download_tutorial",
        )
        st.markdown(content)
    else:
        st.info("The tutorial file docs/tutorial.md was not found.")

with tab_guide:
    for icon, title, text in GUIDE:
        with st.expander(f"{material_icon(icon)} {title}"):
            st.write(text)

with tab_algorithms:
    doc_files = sorted(ALGORITHMS_DIR.glob("*.md")) if ALGORITHMS_DIR.is_dir() else []
    if not doc_files:
        st.info("No algorithm explanation was found in docs/algorithms.")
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
