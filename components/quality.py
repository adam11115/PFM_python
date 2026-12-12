"""Dataset quality actions and visible cleaning history."""

import pandas as pd
import streamlit as st

from core import state
from core.analysis import dataset_counts
from core.ui import page_link


def render_quality_profile(df: pd.DataFrame) -> None:
    """Show actionable quality issues and the selected target distribution."""
    with st.container(key="dataset_focus"):
        st.subheader("Data quality")
        issues = df.isna().sum().sort_values(ascending=False)
        issues = issues[issues.gt(0)]
        checks, distribution = st.columns([1, 1.55], gap="large")
        with checks:
            st.markdown("**Missing values**")
            if issues.empty:
                st.write("All cells are populated.")
            for column, count in issues.head(5).items():
                page_link(
                    "pages/3_Preprocess.py",
                    f"{column} · {count:,} missing",
                    ":material/arrow_forward:",
                    query_params={"column": str(column)},
                )
            if len(issues) > 5:
                st.caption(f"{len(issues) - 5:,} more columns require review.")
            duplicates = int(df.duplicated().sum())
            if duplicates:
                page_link(
                    "pages/3_Preprocess.py",
                    f"Inspect {duplicates:,} duplicate rows",
                    ":material/arrow_forward:",
                    query_params={"issue": "duplicates"},
                )
            else:
                st.caption("No duplicate rows")
        with distribution:
            columns = df.columns.tolist()
            if columns:
                saved_target = st.session_state.get(state.TARGET)
                target = st.selectbox(
                    "Inspect target distribution",
                    columns,
                    index=columns.index(saved_target) if saved_target in columns else None,
                    placeholder="Choose a target column",
                    key="quality_target",
                )
                if target is not None:
                    values = df[target].dropna()
                    if values.nunique() > 20 and pd.api.types.is_numeric_dtype(values):
                        histogram = values.value_counts(bins=10, sort=False)
                    else:
                        histogram = values.value_counts().head(12)
                    if not histogram.empty:
                        counts = histogram.rename_axis("Target").rename("Rows").reset_index()
                        counts["Target"] = counts["Target"].astype(str)
                        st.bar_chart(counts, x="Target", y="Rows", sort=False, height=220)
                        st.caption(f"{len(values):,} observed values · {len(df) - len(values):,} missing")
                    else:
                        st.caption("This column has no observed values.")


def render_cleaning_history(df: pd.DataFrame) -> None:
    """Compare consecutive snapshots and expose each operation's settings."""
    st.subheader("Cleaning history")
    history = st.session_state.get(state.HISTORY, [])
    if not history:
        st.caption("Applied operations and their effects appear here.")
        return

    for index in range(len(history) - 1, -1, -1):
        entry = history[index]
        before = dataset_counts(entry["df"])
        after = dataset_counts(history[index + 1]["df"] if index + 1 < len(history) else df)
        label = f"{entry['label']} · {before['Rows']:,} → {after['Rows']:,} rows"
        with st.expander(label, expanded=index == len(history) - 1):
            comparison = pd.DataFrame({"Before": before, "After": after})
            comparison["Change"] = comparison["After"] - comparison["Before"]
            st.table(comparison)
            if entry.get("settings"):
                st.json(entry["settings"], expanded=False)
