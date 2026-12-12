"""Shared navigation, page layout and session controls."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path
import re

import streamlit as st
from streamlit.errors import StreamlitAPIException

from core import state
from core.models import list_algorithms
from core.workspace import heading_panel

STYLE_DIR = Path(__file__).resolve().parents[1] / ".streamlit"

# ------------------------------------------------------------------ palette
INK = "#0F172A"
MUTED = "#475569"
BORDER = "#E2E8F0"
BG = "#F8FAFC"
CARD = "#FFFFFF"
PRIMARY = "#2563EB"
PRIMARY_SOFT = "#EFF6FF"
ACCENT = "#0D9488"
ACCENT_TEXT = "#0F766E"
LOCKED_BG = "#F1F5F9"
LOCKED_ICON = "#64748B"

# ------------------------------------------------------------------- icons
_ICONS = {
    "default": (
        '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>'
        '<rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
        "dashboard",
    ),
    "home": ('<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>', "analytics"),
    "data": (
        '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.66 3.58 3 8 3s8-1.34 8-3V5"/>'
        '<path d="M4 11v6c0 1.66 3.58 3 8 3s8-1.34 8-3v-6"/>',
        "database",
    ),
    "explore": (
        '<path d="M3 3v18h18"/><path d="M8 17v-4"/><path d="M13 17V8"/><path d="M18 17v-7"/>',
        "bar_chart",
    ),
    "preprocess": (
        '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/>'
        '<line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/>'
        '<line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/>'
        '<line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/>'
        '<line x1="16" x2="16" y1="18" y2="22"/>',
        "tune",
    ),
    "model": (
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
        "memory",
    ),
    "results": (
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
        "trending_up",
    ),
    "export": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/>'
        '<line x1="12" y1="15" x2="12" y2="3"/>',
        "download",
    ),
    "help": (
        '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
        '<line x1="12" y1="17" x2="12.01" y2="17"/>',
        "help",
    ),
    "predict": ('<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>', "bolt"),
    "clustering": (
        '<circle cx="7" cy="7" r="2"/><circle cx="17" cy="9" r="2"/>'
        '<circle cx="9" cy="17" r="2"/><circle cx="18" cy="18" r="2"/>',
        "scatter_plot",
    ),
    "manual": (
        '<rect x="3" y="3" width="18" height="18" rx="2"/><line x1="3" y1="9" x2="21" y2="9"/>'
        '<line x1="3" y1="15" x2="21" y2="15"/><line x1="9" y1="3" x2="9" y2="21"/>',
        "edit_note",
    ),
    "upload": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/>'
        '<line x1="12" y1="3" x2="12" y2="15"/>',
        "upload_file",
    ),
    "next": (
        '<line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/>',
        "arrow_forward",
    ),
    "undo": (
        '<polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/>',
        "undo",
    ),
    "check": ('<polyline points="20 6 9 17 4 12"/>', "check_circle"),
    "info": (
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/>',
        "info",
    ),
    "session": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>',
        "layers",
    ),
    "tutorial": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/>',
        "description",
    ),
    "compare": (
        '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/>'
        '<polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
        "compare_arrows",
    ),
}

STEPS = [
    ("data", "Data", "pages/1_Data.py"),
    ("explore", "Explore", "pages/2_Explore.py"),
    ("preprocess", "Preprocess", "pages/3_Preprocess.py"),
    ("model", "Model", "pages/4_Model.py"),
    ("results", "Results", "pages/5_Results.py"),
    ("export", "Export", "pages/6_Export.py"),
]


def icon_names() -> list[str]:
    """Every icon name the app knows."""
    return [name for name in _ICONS if name != "default"]


def material_icon(name: str) -> str:
    """Return the ``:material/...:`` text for an icon name (default icon if unknown)."""
    return f":material/{_ICONS.get(name, _ICONS['default'])[1]}:"


def icon_svg(name: str, size: int = 20, color: str = INK) -> str:
    """Return the icon as an SVG string drawn with the given colour."""
    shapes = _ICONS.get(name, _ICONS["default"])[0]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{shapes}</svg>'
    )


def icon_html(name: str, size: int = 20, color: str = INK) -> str:
    """Return an <img> tag with the icon inline (safe inside st.markdown HTML)."""
    data = base64.b64encode(icon_svg(name, size, color).encode("utf-8")).decode("ascii")
    return (
        f'<img class="ic" src="data:image/svg+xml;base64,{data}" '
        f'width="{size}" height="{size}" alt="">'
    )


# ------------------------------------------------------ workbench navigation
NAVIGATION = {
    "": (("pages/0_Overview.py", "Overview", ":material/dashboard:"),),
    "Tools": (
        ("pages/9_Predict.py", "Predictions", ":material/online_prediction:"),
        ("pages/8_Presentation.py", "Presentation", ":material/slideshow:"),
        ("pages/7_Help.py", "Help", ":material/help_outline:"),
    ),
}

_DATA_TOOLS = (
    ("Upload a file", {"source": "file"}),
    ("Sample datasets", {"source": "sample"}),
    ("Web link", {"source": "web"}),
    ("OpenML", {"source": "openml"}),
    ("Build a table", {"view": "table"}),
)

_PREPARATION_TOOLS = (
    ("Duplicates", "duplicates"),
    ("Missing values", "missing"),
    ("Outliers", "outliers"),
    ("Encode categories", "encoding"),
    ("Train/test split", "split"),
)

_DATA_ICONS = {
    "Upload a file": ":material/upload_file:",
    "Sample datasets": ":material/dataset:",
    "Web link": ":material/link:",
    "OpenML": ":material/public:",
    "Build a table": ":material/table_chart:",
}
_PREPARATION_ICONS = {
    "Duplicates": ":material/content_copy:",
    "Missing values": ":material/help_center:",
    "Outliers": ":material/scatter_plot:",
    "Encode categories": ":material/category:",
    "Train/test split": ":material/call_split:",
}


def _preparation_shortcuts() -> None:
    with st.expander("Preparation tools"):
        for label, step in _PREPARATION_TOOLS:
            st.page_link(
                "pages/3_Preprocess.py", label=label, width="stretch",
                icon=_PREPARATION_ICONS.get(label),
                query_params={"step": step},
            )


def _algorithm_shortcuts() -> None:
    for task in ("classification", "regression", "clustering"):
        choices = ["K-Means"] if task == "clustering" else list_algorithms(task)
        with st.expander(task.capitalize()):
            for name in choices:
                st.page_link(
                    "pages/4_Model.py", label=name, width="stretch",
                    query_params={"task": task, "algorithm": name},
                )


def _sidebar_session_controls() -> None:
    """Preserve team session controls (undo last step & auto-advance toggle)."""
    st.divider()
    df = state.get_df()
    if df is not None:
        if st.button(
            "Undo last step",
            icon=material_icon("undo"),
            disabled=not state.can_undo(),
            key="undo_btn",
            width="stretch",
        ):
            state.undo()
            st.rerun()

    auto = st.toggle(
        "Go to the next step automatically",
        value=state.auto_advance_enabled(),
        key="auto_advance_toggle",
        help="When a step is finished, open the next page without using the menu.",
    )
    state.set_auto_advance(auto)


def setup_workspace(pages: dict[str, list], current_page) -> None:
    """Load shared styles and draw the left tool menu."""
    state.init_state()
    st.html(STYLE_DIR / "workspace.css")
    theme_script = (STYLE_DIR / "workspace.js").read_text(encoding="utf-8")
    st.html(f"<script>{theme_script}</script>", unsafe_allow_javascript=True)
    with st.sidebar:
        st.markdown(
            '<div class="wb-brand"><span class="wb-brand-mark" aria-hidden="true">'
            '<i></i><i></i><i></i></span><span>ML Workbench</span></div>',
            unsafe_allow_html=True,
        )
        with st.container(key="workbench_nav", gap=None):
            overview = pages[""][0]
            if overview.url_path == current_page.url_path:
                with st.container(key="workbench_current", gap=None):
                    st.page_link(overview, width="stretch")
            else:
                st.page_link(overview, width="stretch")

            st.html('<p class="wb-nav-label">Data</p>')
            for label, params in _DATA_TOOLS:
                st.page_link("pages/1_Data.py", label=label, icon=_DATA_ICONS.get(label), width="stretch", query_params=params)

            st.html('<p class="wb-nav-label">DP · Data preparation</p>')
            _preparation_shortcuts()
            st.html('<p class="wb-nav-label">ML algorithms</p>')
            _algorithm_shortcuts()
            st.html('<p class="wb-nav-label">Tools</p>')
            for page in pages["Tools"]:
                if page.url_path == current_page.url_path:
                    with st.container(key="workbench_current", gap=None):
                        st.page_link(page, width="stretch")
                else:
                    st.page_link(page, width="stretch")

        _sidebar_session_controls()

    for message in state.pop_notices():
        st.toast(message, icon=material_icon("check"))


def setup_page(title: str, icon: str = "home") -> None:
    """Standalone fallback page setup when a page is executed directly."""
    st.set_page_config(
        page_title=f"{title} | ML Workbench",
        page_icon=material_icon(icon),
        layout="wide",
    )
    state.init_state()
    if (STYLE_DIR / "workspace.css").is_file():
        st.html(STYLE_DIR / "workspace.css")
    for message in state.pop_notices():
        st.toast(message, icon=material_icon("check"))


def page_header(first: str, second: str, third: str | None = None, color: str | None = None) -> None:
    """Render a consistent heading on any app page.

    Supports both ``page_header(title, subtitle)`` (ML Workbench) and
    ``page_header(icon, title, subtitle)`` (legacy / test signature).
    """
    state.init_state()
    if third is not None:
        icon, title, subtitle = first, second, third
        st.markdown(
            f'<div class="hdr"><div class="hdr-icon">{icon_html(icon, 26, PRIMARY)}</div>'
            f'<div><div class="hdr-title">{escape(title)}</div>'
            f'<div class="hdr-sub">{escape(subtitle)}</div></div></div>',
            unsafe_allow_html=True,
        )
        return

    title, subtitle = first, second
    with heading_panel(), st.container(key="workbench_header", gap=None):
        st.title(title, anchor=False)
        st.caption(subtitle)
        df = state.get_df()
        task = st.session_state[state.TASK]
        if state.get_clustering() is not None and not st.session_state[state.MODEL_NAME]:
            task = "clustering"
        values = (
            ("Dataset", state.get_source() or "Dataset" if df is not None else "No data"),
            ("Task", task.capitalize() if task else "Unassigned"),
        )
        context = "".join(
            f'<span class="wb-context-item"><small>{label}</small> {escape(str(value))}</span>'
            for label, value in values
        )
        st.html(
            f'<div class="wb-context">{context}'
            '<button type="button" class="wb-appearance" data-wb-theme-trigger '
            'aria-haspopup="menu">Appearance</button></div>'
        )


def page_link(page_path: str, label: str, icon: str, *, query_params=None) -> None:
    """Display a navigation action when the page is registered."""
    try:
        st.page_link(page_path, label=label, icon=icon, query_params=query_params)
    except StreamlitAPIException:
        # Individual pages can also be served or tested as standalone scripts.
        st.caption(label)


def empty_state(title: str, body: str) -> None:
    """Show the condition needed to use an empty section."""
    st.html(
        f'<div class="wb-empty"><strong>{escape(title)}</strong>'
        f'<p>{escape(body)}</p></div>'
    )


def require_data():
    """Return the dataset or show the import action and stop the page."""
    df = state.get_df()
    if df is None:
        empty_state(
            "No dataset loaded",
            "Choose an import method in the Data menu.",
        )
        st.stop()
    return df


# --------------------------------------------- compatibility & navigation helpers
def pipeline_tracker() -> None:
    """Six steps that fill in as the user moves from Data to Export."""
    done = state.progress()
    next_index = done.index(False) if False in done else -1
    parts = []
    for index, (icon, name, _page) in enumerate(STEPS):
        if done[index]:
            css, status, color = "done", "Done", "#FFFFFF"
        elif index == next_index:
            css, status, color = "next", "Up next", PRIMARY
        else:
            css, status, color = "locked", "Waiting", LOCKED_ICON
        parts.append(
            f'<div class="step {css}"><div class="step-icon">{icon_html(icon, 18, color)}</div>'
            f'<div><div class="step-name">{name}</div><div class="step-state">{status}</div></div></div>'
        )
    st.markdown(f'<div class="track">{"".join(parts)}</div>', unsafe_allow_html=True)


def next_step_page() -> tuple[str, str] | None:
    """Return ``(page, label)`` of the first stage not finished yet, or None."""
    done = state.progress()
    if False not in done:
        return None
    index = done.index(False)
    _icon, name, page = STEPS[index]
    return page, (f"Start with {name}" if index == 0 else f"Continue to {name}")


def sticker(title: str, body: str, empty: bool = False) -> None:
    """A white card with a title and a short text (dashed when ``empty``)."""
    css = "sticker empty" if empty else "sticker"
    st.markdown(f'<div class="{css}"><b>{title}</b>{body}</div>', unsafe_allow_html=True)


def stat_card(label: str, value) -> None:
    """A small card with one big number."""
    st.markdown(
        f'<div class="stat"><div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def advance(page: str, message: str | None = None) -> None:
    """Navigate automatically when auto-advance is enabled, else reload."""
    if message:
        state.queue_notice(message)
    if state.auto_advance_enabled():
        try:
            st.switch_page(page)
        except StreamlitAPIException:
            pass
    st.rerun()


def next_step(page: str, label: str) -> None:
    """A "continue" link at the end of a page."""
    key = "next_step_" + re.sub(r"\W+", "_", page)
    st.write("")
    with st.container(key=key):
        page_link(page, label, material_icon("next"))
