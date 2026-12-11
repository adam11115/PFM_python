"""Predict page: load a saved model and predict on new data (US35, US37).

Only UI layout lives here; the section lives in components/prediction_section.py
and all logic lives in core/model_io.py and core/prediction.py.
"""

from components.prediction_section import render_prediction_section
from core.ui import page_header, pipeline_tracker, setup_page

setup_page("Predict", icon="predict")
page_header(
    "predict",
    "Predict on new data",
    "Load a saved .joblib model (or use the one in session) and score new rows.",
)
pipeline_tracker()
render_prediction_section()