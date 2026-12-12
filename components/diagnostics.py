"""Interactive test-set diagnostics for supervised models."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix


def _observations(features, positions, actual, predicted):
    selection = features.iloc[positions].reset_index(drop=True)
    values = pd.DataFrame({
        "Original row": features.index[positions].map(str),
        "Actual": actual[positions],
        "Predicted": predicted[positions],
    })
    return pd.concat({"Outcome": values, "Features": selection}, axis=1)


def render_confusion_explorer(model, features, target) -> None:
    """Inspect the observations behind any actual/predicted class pair."""
    actual, predicted = np.asarray(target), np.asarray(model.predict(features))
    labels = list(model.classes_)
    counts = confusion_matrix(actual, predicted, labels=labels)
    normalize = st.checkbox("Show the share of each actual class", key="cm_normalize")
    row_totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, row_totals, out=np.zeros(counts.shape), where=row_totals != 0)
    scope = (id(model), id(features))

    def pick_cell(row, col):
        st.session_state["confusion_selection"] = (scope, row, col)

    st.caption("Rows show actual classes. Columns show predictions. Select a cell to inspect its observations.")
    if len(labels) <= 6:
        styles = []
        peak = max(int(counts.max()), 1)
        with st.container(key="confusion_grid", gap="small"):
            headings = st.columns(1 + len(labels), gap="small")
            headings[0].html('<div class="wb-matrix-heading">Actual</div>')
            for column, label in zip(headings[1:], labels):
                column.html(f'<div class="wb-matrix-heading">{escape(str(label))}</div>')
            for row, actual_label in enumerate(labels):
                columns = st.columns(1 + len(labels), gap="small")
                columns[0].html(f'<div class="wb-matrix-heading">{escape(str(actual_label))}</div>')
                for col, predicted_label in enumerate(labels):
                    key = f"matrix_cell_{row}_{col}"
                    count = counts[row, col]
                    percent = 8 + round(30 * (shares[row, col] if normalize else count / peak))
                    styles.append(
                        f'.st-key-{key} button {{background: color-mix(in srgb, var(--wb-accent) '
                        f'{percent}%, var(--wb-surface));}}'
                    )
                    label = f"{shares[row, col]:.0%}" if normalize else str(count)
                    columns[col + 1].button(
                        label, key=key, width="stretch",
                        help=f"Actual {actual_label} · Predicted {predicted_label} · {count} rows",
                        on_click=pick_cell, args=(row, col),
                    )
        st.html("<style>" + "".join(styles) + "</style>")
        selection = st.session_state.get("confusion_selection")
        if selection is None or selection[0] != scope:
            errors = counts.copy()
            np.fill_diagonal(errors, 0)
            row, col = np.unravel_index(errors.argmax(), errors.shape) if errors.any() else (0, 0)
        else:
            _, row, col = selection
    else:
        values = (shares * 100).round(1) if normalize else counts
        st.dataframe(pd.DataFrame(values, index=labels, columns=[str(label) for label in labels]))
        first, second = st.columns(2)
        row = first.selectbox("Actual class", range(len(labels)), format_func=lambda index: str(labels[index]))
        col = second.selectbox("Predicted class", range(len(labels)), format_func=lambda index: str(labels[index]))

    positions = np.flatnonzero((actual == labels[row]) & (predicted == labels[col]))
    st.markdown(f"**Actual {labels[row]} · Predicted {labels[col]} · {len(positions):,} rows**")
    if positions.size:
        st.dataframe(_observations(features, positions, actual, predicted), hide_index=True)
    else:
        st.caption("No observations in this cell.")


def render_regression_explorer(model, features, target) -> None:
    """Select individual predictions or review the largest absolute errors."""
    actual = np.asarray(target, dtype=float)
    predicted = np.asarray(model.predict(features), dtype=float)
    error = predicted - actual
    positions = np.arange(len(actual))
    limits = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    figure = go.Figure([
        go.Scatter(
            x=actual, y=predicted, mode="markers",
            customdata=positions.tolist(), name="Test rows",
            hovertemplate="Actual %{x:.4g}<br>Predicted %{y:.4g}<extra>Test row</extra>",
        ),
        go.Scatter(x=limits, y=limits, mode="lines", name="Perfect prediction", line=dict(dash="dash")),
    ])
    figure.update_layout(
        xaxis_title="Actual value", yaxis_title="Predicted value",
        clickmode="event+select", paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=18, b=12),
    )
    selection = st.plotly_chart(
        figure, key="regression_points", on_select="rerun", selection_mode="points",
        alt="Predicted versus actual values on held-out data",
    )
    chosen = [
        point["point_index"] for point in selection.selection.points if point["curve_number"] == 0
    ]
    order = np.array(chosen, dtype=int) if chosen else np.argsort(np.abs(error))[-6:][::-1]
    st.subheader("Selected observations" if chosen else "Largest prediction errors")
    st.caption("Select a point to inspect its input values. Errors are predicted minus actual.")
    rows = _observations(features, order, actual, predicted)
    rows[("Outcome", "Error")] = error[order]
    st.dataframe(rows, hide_index=True)
