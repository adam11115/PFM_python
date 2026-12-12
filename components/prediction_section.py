"""Streamlit section for the Predict page: load a model and predict on new data
(US35, US37).

All loading and prediction logic lives in ``core/model_io.py``,
``core/prediction.py`` and ``core/data_loader.py``.
"""

from __future__ import annotations

from contextlib import nullcontext
from hashlib import sha256

import pandas as pd
import streamlit as st

from core.workspace import output_panel

from core.data_loader import load_file
from core.model_io import build_metadata, compatibility_warnings, load_model
from core.prediction import expected_features, predict_new
from core.results_export import MIME_CSV, dataframe_csv_bytes
from core.state import MODEL, MODEL_NAME, MODEL_TASK, TASK, get_clustering, get_df
from core.ui import empty_state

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
                    "task": st.session_state.get(MODEL_TASK) or st.session_state.get(TASK),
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


def _render_what_if(bundle, data, output) -> None:
    """Use a known input row as an editable scenario for this model."""
    features = expected_features(bundle)
    if data is None or data.empty:
        st.info("Load a dataset in Data or upload example rows in Batch predictions.")
        return
    if features and any(feature not in data.columns for feature in features):
        st.warning("Choose example rows with all the features expected by this model.")
        return

    st.subheader("How would the prediction change?")
    if st.session_state.get("what_if_row", 1) > len(data):
        st.session_state["what_if_row"] = 1
    index = st.number_input(
        "Starting row", min_value=1, max_value=len(data), value=1, step=1, key="what_if_row"
    ) - 1
    row = data.iloc[[index]]
    original = (row[features] if features else row).reset_index(drop=True)
    signature = sha256(original.to_json().encode("utf-8")).hexdigest()[:12]
    st.dataframe(original, hide_index=True, height=76)
    fields = st.multiselect(
        "Features to change", list(original.columns),
        key=f"scenario_fields_{index}_{signature}",
    )
    edited = original.copy()
    for column in fields:
        current = original[column].iloc[0]
        dtype = original[column].dtype
        label = f"Scenario value for {column}"
        key = f"scenario_value_{index}_{signature}_{column}"
        if pd.api.types.is_bool_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
            options = data[column].dropna().unique().tolist()
            value = st.selectbox(label, options, index=options.index(current) if pd.notna(current) else None, key=key)
        elif pd.api.types.is_numeric_dtype(dtype):
            value = st.number_input(label, value=float(current) if pd.notna(current) else None, key=key)
        else:
            value = st.text_input(label, value=str(current) if pd.notna(current) else "", key=key)
        edited[column] = [value]

    try:
        before = predict_new(bundle, original)
        after = predict_new(bundle, edited)
    except (ValueError, TypeError) as error:
        st.warning(str(error))
        return

    old_value = before["result"][before["prediction_column"]].iloc[0]
    new_value = after["result"][after["prediction_column"]].iloc[0]
    with output:
        left, right = st.columns(2)
        left.metric("Original prediction", str(old_value))
        right.metric("Scenario prediction", str(new_value))
        st.caption("Prediction changed" if old_value != new_value else "Prediction stayed the same")


def render_prediction_section() -> None:
    """Render the model import and new-data prediction workflow."""
    st.subheader("Model source")
    sources = _available_sources()
    preferred = SESSION_CLUSTERING_OPTION if st.session_state.get(TASK) == "clustering" else SESSION_SUPERVISED_OPTION
    default_source = sources.index(preferred) if st.query_params.get("view") == "scenario" and preferred in sources else 0
    source = st.radio(
        "Model source",
        sources,
        index=default_source,
        horizontal=True,
        key="predict_model_source",
    )

    bundle = _load_selected_bundle(source)
    if bundle is None:
        empty_state(
            "No model selected",
            "Upload a .joblib file or train a model on the Model page.",
        )
        return

    _show_model_summary(bundle)

    batch, scenario = st.tabs(
        ["Batch predictions", "What if?"],
        default="What if?" if st.query_params.get("view") == "scenario" else "Batch predictions",
    )
    with output_panel() as dock:
        if dock is None:
            batch_result = what_if_result = nullcontext()
        else:
            batch_result, what_if_result = st.tabs(
                ["Batch output", "Scenario output"],
                default="Scenario output" if st.query_params.get("view") == "scenario" else "Batch output",
            )

    new_df = None
    with batch:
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

        if uploaded_data is not None:
            try:
                new_df = load_file(uploaded_data)
                out = predict_new(bundle, new_df, column_name=column_name)
            except ValueError as error:
                st.error(str(error))
                new_df = None
            except Exception as error:
                st.error(f"Could not generate predictions: {error}")
                new_df = None

            if new_df is not None:
                result = out["result"]
                st.success(
                    f"Generated {len(result)} prediction(s) in column '{out['prediction_column']}'."
                )
                if out["ignored_columns"]:
                    st.caption(
                        f"Kept unused column(s): {', '.join(out['ignored_columns'])}"
                    )

                with batch_result:
                    st.dataframe(result.head(50))
                    st.download_button(
                        "Download predictions (CSV)",
                        data=dataframe_csv_bytes(result),
                        file_name="predictions.csv",
                        mime=MIME_CSV,
                        key="predict_download_csv",
                        width="stretch",
                    )

    if new_df is None and dock is not None:
        batch_result.caption("Upload new rows to generate predictions.")

    with scenario:
        _render_what_if(bundle, new_df if new_df is not None else get_df(), what_if_result)
