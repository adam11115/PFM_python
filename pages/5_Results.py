import streamlit as st

from components.classification_section import render_classification_section
from core.ui import page_header, require_data, setup_page
from components.comparison_section import render_comparison_section

setup_page("Results", "📊")
page_header("📊", "Results", "See how well your model performs.", "#C9B6FF")

df = require_data()

# US31: classification plots (confusion matrix, ROC, decision boundary).
# C adds the metrics (US25), cross-validation (US26) and regression plots
# (US30) around this line.
render_classification_section()
render_comparison_section()