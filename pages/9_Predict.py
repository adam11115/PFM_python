"""Apply a saved or in-session model to new data."""

import streamlit as st

from components.prediction_section import render_prediction_section
from core.ui import page_header

page_header(
    "Make predictions",
    "Select a trained model and apply it to new rows from a dataset.",
)
with st.container(border=True):
    render_prediction_section()
