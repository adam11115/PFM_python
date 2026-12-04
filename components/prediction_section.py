"""Streamlit section for the Predict page: load a model and predict on new data
(US35, US37).

All loading and prediction logic lives in ``core/model_io.py``,
``core/prediction.py`` and ``core/data_loader.py``.
"""

from __future__ import annotations

import streamlit as st

from core.data_loader import load_file
from core.model_io import build_metadata, compatibility_warnings, load_model
from core.prediction import expected_features, predict_new
from core.results_export import MIME_CSV, dataframe_csv_bytes
from core.state import MODEL, MODEL_NAME, TASK, get_clustering
from core.ui import sticker

UPLOAD_OPTION = "Upload a .joblib file"
SESSION_SUPERVISED_OPTION = "Current supervised model"
SESSION_CLUSTERING_OPTION = "Current K-Means model"


def _available_sources() -> list[str]:
    """List model sources available in the current session."""
    sources = [UPLOAD_OPTION]
    if st.session_state.get(MODEL) is not None:
        sources.append(SESSION_SUPERVISED_OPTION)
    if get_clustering() is not None:
        sources.append(SESSION_CLUSTERING_OPTION)
    return sources


def _load_selected_bundle(source: str) -> dict | None:
    """Return ``{"model": ..., "metadata": ...}`` for the chosen source."""
    if source == UPLOAD_OPTION:
        uploaded = st.file_uploader(
            "Choose a trained .joblib model",
            type=["joblib"],
            key="predict_model_file",
        )
        if uploaded is None:
            return None
        try:
            return load_model(uploaded)
        except ValueError as error:
            st.error(str(error))
            return None

    if source == SESSION_SUPERVISED_OPTION:
        model = st.session_state.get(MODEL)
        try:
            metadata = build_metadata(
                model,
                {
                    "task": st.session_state.get(TASK),
                    "algorithm": st.session_state.get(MODEL_NAME),
                },
            )
            return {"model": model, "metadata": metadata}
        except ValueError as error:
            st.error(str(error))
            return None

    clustering = get_clustering()
    try:
        metadata = build_metadata(
            clustering["pipeline"],
            {
                "task": "clustering",
                "algorithm": "K-Means",
                "n_clusters": clustering["params"]["n_clusters"],
            },
        )
        return {"model": clustering["pipeline"], "metadata": metadata}
    except ValueError as error:
        st.error(str(error))
        return None


def _show_model_summary(bundle: dict) -> None:
    """Display model metadata, version warnings and expected input columns."""
    metadata = bundle["metadata"]
    for warning in compatibility_warnings(metadata):
        st.warning(warning)

    details = [
        f"{label}: **{metadata[key]}**"
        for label, key in (
            ("Algorithm", "algorithm"),
            ("Task", "task"),
            ("Created", "created"),
        )
        if metadata.get(key)
    ]
    if details:
        st.caption(" | ".join(details))

    features = expected_features(bundle)
    if features is not None:
        st.info(
            f"Expected columns ({len(features)}): {', '.join(features)}"
        )
    else:
        st.caption(
            "This model has no stored column names: pass the exact training "
            "columns in the same order."
        )


def render_prediction_section() -> None:
    """Render the model import and new-data prediction workflow."""
    st.subheader("1. Choose a trained model")
    sources = _available_sources()
    source = st.radio(
        "Model source",
        sources,
        horizontal=True,
        key="predict_model_source",
    )

    bundle = _load_selected_bundle(source)
    if bundle is None:
        sticker(
            "No model selected",
            "Upload a .joblib file or train a model on the Model or Clustering page.",
            empty=True,
        )
        return

    _show_model_summary(bundle)

    st.subheader("2. Upload new data to predict")
    uploaded_data = st.file_uploader(
        "Choose a CSV, Excel (.xlsx) or JSON file",
        type=["csv", "xlsx", "json"],
        key="predict_data_file",
    )
    column_name = st.text_input(
        "Prediction column name",
        value="prediction",
        key="predict_col_name",
    ).strip() or "prediction"

    if uploaded_data is None:
        return

    try:
        new_df = load_file(uploaded_data)
        out = predict_new(bundle, new_df, column_name=column_name)
    except ValueError as error:
        st.error(str(error))
        return
    except Exception as error:
        st.error(f"Could not generate predictions: {error}")
        return

    result = out["result"]
    st.success(
        f"Generated {len(result)} prediction(s) in column '{out['prediction_column']}'."
    )
    if out["ignored_columns"]:
        st.caption(
            f"Kept unused column(s): {', '.join(out['ignored_columns'])}"
        )

    st.dataframe(result.head(50))
    st.download_button(
        "Download predictions (CSV)",
        data=dataframe_csv_bytes(result),
        file_name="predictions.csv",
        mime=MIME_CSV,
        key="predict_download_csv",
        use_container_width=True,
    )
