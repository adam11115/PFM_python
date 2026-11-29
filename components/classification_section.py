"""Streamlit section for the Results page: classification plots (US31).

Use it from pages/5_Results.py with render_classification_section().
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.classification_plots import (
    plot_confusion_heatmap,
    plot_decision_boundary,
    plot_roc_curve,
)
from core.models import build_pipeline
from core.state import MODEL, MODEL_NAME, X_TEST, X_TRAIN, Y_TEST, Y_TRAIN
from core.ui import sticker


def _show(fig):
    st.pyplot(fig)
    plt.close(fig)


def _two_feature_pipeline(model, model_name, X_two):
    """Same algorithm and settings as the trained model, for two features."""

    final_step = model.steps[-1][1] if hasattr(model, "steps") else model

    try:
        pipe = build_pipeline("classification", model_name, None, X=X_two)
        return pipe.set_params(model=clone(final_step))
    except ValueError:
        return Pipeline([("scale", StandardScaler()), ("model", clone(final_step))])


def render_classification_section():
    state = st.session_state
    model = state.get(MODEL)
    X_test = state.get(X_TEST)
    y_test = state.get(Y_TEST)

    if model is None or X_test is None or y_test is None or not hasattr(model, "classes_"):
        sticker(
            "No classification model yet",
            "Train a classification model on the Model page to see its plots here.",
            empty=True,
        )
        return

    st.subheader("Classification plots")
    tab_matrix, tab_roc, tab_boundary = st.tabs(
        ["Confusion matrix", "ROC curve", "Decision boundary"]
    )

    with tab_matrix:
        normalize = st.checkbox("Show the share of each actual class", key="cm_normalize")
        try:
            _show(
                plot_confusion_heatmap(
                    y_test, model.predict(X_test), labels=model.classes_, normalize=normalize
                )
            )
        except ValueError as error:
            st.warning(str(error))

    with tab_roc:
        try:
            _show(plot_roc_curve(model, X_test, y_test))
        except ValueError as error:
            st.warning(str(error))

    with tab_boundary:
        X_train = state.get(X_TRAIN)
        y_train = state.get(Y_TRAIN)

        numeric = [] if X_train is None else list(X_train.select_dtypes("number").columns)
        if y_train is None or len(numeric) < 2:
            st.info("The decision boundary needs at least two numerical features.")
            return

        left, right = st.columns(2)
        feature_x = left.selectbox("Horizontal feature", numeric, index=0, key="db_x")
        feature_y = right.selectbox("Vertical feature", numeric, index=1, key="db_y")

        if feature_x == feature_y:
            st.warning("Pick two different features.")
            return

        st.caption(
            "To draw it in 2D, the model is retrained on these two features only, "
            "with the same settings."
        )

        X_two = X_train[[feature_x, feature_y]].dropna()
        y_all = pd.Series(np.asarray(y_train), index=X_train.index)
        y_two = y_all.loc[X_two.index]

        try:
            pipe = _two_feature_pipeline(model, state.get(MODEL_NAME), X_two)
            _show(
                plot_decision_boundary(
                    pipe, X_two, y_two, title=f"Decision boundary: {feature_x} vs {feature_y}"
                )
            )
        except (ValueError, TypeError) as error:
            st.warning(str(error))