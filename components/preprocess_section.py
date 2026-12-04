"""Streamlit UI sections for Preprocess page: outliers, encoding and scaling
(US9, US10, US11).

All preprocessing logic lives in ``core/preprocessing.py``. Every applied
change goes through ``core.state.apply_step`` so it can be undone.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from core import state
from core.preprocessing import (
    DEFAULT_OUTLIER_THRESHOLDS,
    OUTLIER_ACTIONS,
    OUTLIER_METHODS,
    SCALING_METHODS,
    compute_outlier_bounds,
    encode_columns,
    handle_outliers,
    outlier_report,
    scale_columns,
    split_columns,
)


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric non-boolean column names in table order."""
    return [
        col
        for col in df.columns
        if is_numeric_dtype(df[col]) and not is_bool_dtype(df[col])
    ]


def _parse_ordinal_order(raw_order: str, series: pd.Series) -> list:
    """Parse a comma-separated order string, matching original non-NaN values."""
    by_label = {str(val): val for val in series.dropna().unique()}
    tokens = [part.strip() for part in raw_order.split(",") if part.strip()]
    return [by_label.get(token, token) for token in tokens]


def render_outliers_section(df: pd.DataFrame) -> None:
    """Render the outliers detection and handling controls (US9)."""
    st.subheader("3. Outliers")
    numeric = _numeric_columns(df)
    if not numeric:
        st.info("No numeric columns available for outlier detection.")
        return

    selected = st.multiselect(
        "Numeric columns to check",
        numeric,
        default=[],
        key="outlier_columns",
    )
    left, middle, right = st.columns(3)
    with left:
        method = st.selectbox(
            "Detection method",
            list(OUTLIER_METHODS),
            key="outlier_method",
            help="'iqr': outside [Q1 - k*IQR, Q3 + k*IQR]. 'zscore': |z| > k.",
        )
    with middle:
        threshold = st.number_input(
            "Threshold (k)",
            min_value=0.1,
            max_value=20.0,
            value=float(DEFAULT_OUTLIER_THRESHOLDS[method]),
            step=0.5,
            key=f"outlier_threshold_{method}",
        )
    with right:
        action = st.selectbox(
            "Action",
            list(OUTLIER_ACTIONS),
            key="outlier_action",
            help="'remove' drops rows with outliers; 'clip' caps them at the bounds.",
        )

    bounds = None
    total_outliers = 0
    if selected:
        try:
            bounds = compute_outlier_bounds(
                df, selected, method=method, threshold=float(threshold)
            )
            report = outlier_report(df, bounds)
        except ValueError as error:
            st.error(str(error))
        else:
            total_outliers = int(report["n_outliers"].sum())
            st.dataframe(report.round(4), hide_index=True)

    if st.button(
        "Apply outlier treatment",
        disabled=not bounds or total_outliers == 0,
        key="apply_outliers_btn",
    ):
        try:
            cleaned = handle_outliers(df, bounds, action=action)
        except ValueError as error:
            st.error(str(error))
        else:
            state.apply_step(f"Handle outliers ({method}, {action})", cleaned)
            st.rerun()


def render_encoding_section(df: pd.DataFrame) -> None:
    """Render the categorical encoding controls (US10)."""
    st.subheader("4. Categorical encoding")
    _, categorical = split_columns(df)
    if not categorical:
        st.info("No categorical columns to encode.")
        return

    LEAVE = "(leave as is)"
    onehot_cols: list[str] = []
    ordinal_orders: dict[str, list] = {}
    has_missing_selected = False

    for column in categorical:
        n_missing = int(df[column].isna().sum())
        n_unique = int(df[column].nunique(dropna=True))
        label = f"{column} ({n_unique} unique" + (
            f", {n_missing} missing)" if n_missing else ")"
        )
        method = st.selectbox(
            label,
            [LEAVE, "onehot", "ordinal"],
            key=f"encode_method_{column}",
        )
        if method == LEAVE:
            continue
        if n_missing:
            has_missing_selected = True
            st.warning(
                f"Column '{column}' still has missing values: handle them in section 2 first."
            )
            continue
        if method == "onehot":
            onehot_cols.append(column)
        else:
            unique_vals = sorted(df[column].dropna().unique(), key=str)
            default_order = ", ".join(str(v) for v in unique_vals)
            raw_order = st.text_input(
                f"Order for '{column}' (lowest to highest, comma-separated)",
                value=default_order,
                key=f"encode_order_{column}",
            )
            ordinal_orders[column] = _parse_ordinal_order(raw_order, df[column])

    has_config = bool(onehot_cols or ordinal_orders)
    if st.button(
        "Apply encoding",
        disabled=not has_config or has_missing_selected,
        key="apply_encoding_btn",
    ):
        config = {}
        if onehot_cols:
            config["onehot"] = onehot_cols
        if ordinal_orders:
            config["ordinal"] = ordinal_orders
        try:
            encoded = encode_columns(df, config)
        except (ValueError, TypeError) as error:
            st.error(str(error))
        else:
            state.apply_step("Encode categorical columns", encoded)
            st.rerun()


def render_scaling_section(df: pd.DataFrame) -> None:
    """Render the numeric scaling controls (US11)."""
    st.subheader("5. Feature scaling")
    numeric = _numeric_columns(df)
    if not numeric:
        st.info("No numeric columns available for scaling.")
        return

    st.caption(
        "Tip: the Model page also scales features automatically when needed. "
        "Avoid scaling your target column."
    )
    left, right = st.columns([2, 1])
    with left:
        selected = st.multiselect(
            "Numeric columns to scale",
            numeric,
            default=[],
            key="scale_columns",
        )
    with right:
        method = st.selectbox(
            "Scaling method",
            list(SCALING_METHODS),
            key="scale_method",
            help="'standard': mean 0, std 1. 'minmax': range [0, 1].",
        )

    if st.button(
        "Apply scaling",
        disabled=not selected,
        key="apply_scaling_btn",
    ):
        config = {column: method for column in selected}
        try:
            scaled = scale_columns(df, config)
        except ValueError as error:
            st.error(str(error))
        else:
            state.apply_step(f"Scale columns ({method})", scaled)
            st.rerun()
