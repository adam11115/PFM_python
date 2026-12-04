"""UI tests for components/preprocess_section.py and pages/3_Preprocess.py."""

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PAGE_PATH = Path(__file__).resolve().parent.parent / "pages" / "3_Preprocess.py"


def _start_page(df: pd.DataFrame) -> AppTest:
    at = AppTest.from_file(PAGE_PATH, default_timeout=30)
    at.session_state["df"] = df.copy()
    at.session_state["df_raw"] = df.copy()
    at.session_state["source_name"] = "test.csv"
    at.run()
    return at


def test_outliers_clip_updates_dataframe_and_records_history():
    df = pd.DataFrame(
        {
            "age": [20.0, 21.0, 22.0, 23.0, 24.0, 100.0],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    at = _start_page(df)
    at.multiselect(key="outlier_columns").set_value(["age"]).run()
    at.selectbox(key="outlier_action").set_value("clip").run()
    at.button(key="apply_outliers_btn").click().run()

    assert not at.exception
    assert at.session_state["df"]["age"].max() < 100.0
    assert len(at.session_state["df"]) == 6
    assert any("Handle outliers" in h["label"] for h in at.session_state["history"])


def test_outliers_remove_drops_outlier_rows():
    df = pd.DataFrame(
        {
            "age": [20.0, 21.0, 22.0, 23.0, 24.0, 100.0],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    at = _start_page(df)
    at.multiselect(key="outlier_columns").set_value(["age"]).run()
    at.selectbox(key="outlier_action").set_value("remove").run()
    at.button(key="apply_outliers_btn").click().run()

    assert not at.exception
    assert len(at.session_state["df"]) == 5
    assert 100.0 not in at.session_state["df"]["age"].values


def test_onehot_and_ordinal_encoding_update_dataframe():
    df = pd.DataFrame(
        {
            "city": ["Rabat", "Tanger", "Rabat"],
            "level": ["high", "low", "medium"],
            "target": [0, 1, 0],
        }
    )
    at = _start_page(df)
    at.selectbox(key="encode_method_city").set_value("onehot").run()
    at.selectbox(key="encode_method_level").set_value("ordinal").run()
    at.text_input(key="encode_order_level").set_value("low, medium, high").run()
    at.button(key="apply_encoding_btn").click().run()

    assert not at.exception
    result = at.session_state["df"]
    assert "city" not in result.columns
    assert {"city_Rabat", "city_Tanger"} <= set(result.columns)
    assert result["level"].tolist() == [2, 0, 1]
    assert at.session_state["history"][-1]["label"] == "Encode categorical columns"


def test_encoding_with_missing_values_shows_warning_and_disables_button():
    df = pd.DataFrame(
        {
            "city": ["Rabat", None, "Tanger"],
            "target": [0, 1, 0],
        }
    )
    at = _start_page(df)
    at.selectbox(key="encode_method_city").set_value("onehot").run()

    assert not at.exception
    assert any("section 2 first" in w.value for w in at.warning)
    assert at.button(key="apply_encoding_btn").disabled


def test_scaling_standard_and_minmax_update_dataframe():
    df = pd.DataFrame(
        {
            "age": [10.0, 20.0, 30.0, 40.0],
            "target": [0, 1, 0, 1],
        }
    )
    at = _start_page(df)
    at.multiselect(key="scale_columns").set_value(["age"]).run()
    at.selectbox(key="scale_method").set_value("minmax").run()
    at.button(key="apply_scaling_btn").click().run()

    assert not at.exception
    scaled = at.session_state["df"]["age"]
    assert np.isclose(scaled.min(), 0.0)
    assert np.isclose(scaled.max(), 1.0)
    assert at.session_state["history"][-1]["label"] == "Scale columns (minmax)"


def test_scaling_with_missing_values_shows_clear_error():
    df = pd.DataFrame(
        {
            "age": [10.0, None, 30.0, 40.0],
            "target": [0, 1, 0, 1],
        }
    )
    at = _start_page(df)
    at.multiselect(key="scale_columns").set_value(["age"]).run()
    at.button(key="apply_scaling_btn").click().run()

    assert not at.exception
    assert any("missing values" in err.value for err in at.error)
