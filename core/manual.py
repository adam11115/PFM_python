"""US4: build a small dataset by hand. Call manual_dataset_builder() from 1_Data.py."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core.state import set_dataset


def _coerce_numbers(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        try:
            out[col] = pd.to_numeric(out[col])
        except (ValueError, TypeError):
            pass
    return out


def manual_dataset_builder() -> bool:
    """Render the builder. Returns True when a dataset was just created."""
    left, right = st.columns([3, 1])
    names_text = left.text_input("Column names, separated by commas", "age, income, city")
    n_rows = right.number_input("Starting rows", min_value=1, max_value=200, value=5)

    columns = [c.strip() for c in names_text.split(",") if c.strip()]
    if not columns:
        st.warning("Type at least one column name.")
        return False
    if len(set(columns)) != len(columns):
        st.warning("Column names must be unique.")
        return False

    blank = pd.DataFrame({c: [None] * int(n_rows) for c in columns})
    signature = f"{'|'.join(columns)}-{int(n_rows)}"
    edited = st.data_editor(blank, num_rows="dynamic", use_container_width=True,
                            key=f"manual_editor_{signature}")

    if st.button("Use this table", key="manual_use"):
        table = _coerce_numbers(edited.dropna(how="all").reset_index(drop=True))
        if table.empty:
            st.warning("The table is empty. Fill in at least one row.")
            return False
        set_dataset(table, "manual table")
        st.success(f"Dataset ready: {len(table)} rows, {table.shape[1]} columns.")
        return True
    return False
