"""Tests for the icons and the building blocks of core/ui.py."""

import base64
import re

import pytest
from streamlit.testing.v1 import AppTest

from core import ui

EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\uFE0F]")


def test_every_icon_has_shapes_and_a_material_name():
    for name, (shapes, material) in ui._ICONS.items():
        assert shapes.strip(), name
        assert re.fullmatch(r"[a-z0-9_]+", material), name


def test_material_icon_text():
    assert ui.material_icon("data") == ":material/database:"
    assert ui.material_icon("next") == ":material/arrow_forward:"


def test_unknown_icon_falls_back_to_the_default_one():
    assert ui.material_icon("nope") == ":material/dashboard:"
    assert ui.icon_svg("nope") == ui.icon_svg("default")


def test_icon_svg_uses_the_requested_size_and_colour():
    svg = ui.icon_svg("data", size=30, color="#2563EB")

    assert 'width="30"' in svg and 'stroke="#2563EB"' in svg


def test_icon_html_embeds_the_svg_as_a_data_uri():
    html = ui.icon_html("data", 18, "#FFFFFF")

    encoded = re.search(r"base64,([^\"]+)", html).group(1)
    assert "<svg" in base64.b64decode(encoded).decode()
    assert 'width="18"' in html


def test_no_emoji_in_the_icon_registry_or_the_steps():
    text = " ".join(f"{k}{v[0]}{v[1]}" for k, v in ui._ICONS.items())
    text += " ".join(f"{icon}{name}" for icon, name, _ in ui.STEPS)

    assert not EMOJI.search(text)


def test_steps_icons_exist_and_point_to_pages():
    for icon, _name, page in ui.STEPS:
        assert icon in ui._ICONS
        assert page.startswith("pages/") and page.endswith(".py")


def test_palette_colours_are_the_expected_ones():
    assert ui.BG == "#F8FAFC" and ui.BORDER == "#E2E8F0"
    assert ui.PRIMARY == "#2563EB" and ui.INK == "#0F172A"


# ------------------------------------------------ rendering (Streamlit tests)
def markdown_text(at):
    return " ".join(m.value for m in at.markdown)


def test_page_header_shows_title_subtitle_and_icon():
    def app():
        from core.ui import page_header

        page_header("data", "My title", "My subtitle")

    at = AppTest.from_function(app).run()

    text = markdown_text(at)
    assert not at.exception
    assert "My title" in text and "My subtitle" in text and "data:image/svg+xml" in text


def test_tracker_marks_done_next_and_waiting_steps():
    def app():
        import pandas as pd
        import streamlit as st

        from core.ui import pipeline_tracker

        st.session_state["df"] = pd.DataFrame({"a": [1]})
        pipeline_tracker()

    at = AppTest.from_function(app).run()

    text = markdown_text(at)
    assert text.count('class="step done"') == 1
    assert text.count('class="step next"') == 1
    assert text.count('class="step locked"') == 4
    assert "Done" in text and "Up next" in text and "Waiting" in text


def test_next_step_page_starts_with_data_then_follows_progress():
    def app():
        import streamlit as st

        from core.ui import next_step_page

        st.write(str(next_step_page()))

    at = AppTest.from_function(app).run()
    assert "Start with Data" in at.markdown[0].value

    at.session_state["df"] = __import__("pandas").DataFrame({"a": [1]})
    at.run()
    assert "Continue to Explore" in at.markdown[0].value


def test_sticker_and_stat_card_html():
    def app():
        from core.ui import stat_card, sticker

        sticker("Title", "Body", empty=True)
        stat_card("Rows", 12)

    at = AppTest.from_function(app).run()

    text = markdown_text(at)
    assert 'class="sticker empty"' in text and "Title" in text
    assert 'class="stat-value">12<' in text