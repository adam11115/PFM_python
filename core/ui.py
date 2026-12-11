"""Shared look and feel: a clean analytics workspace (light theme).

Every page starts with setup_page(...) then page_header(...).

Icons have one name for the whole app (see _ICONS):
- icon_html(name) draws the icon inside custom HTML (page header, tracker);
- material_icon(name) gives the ":material/...:" text that st.tabs, st.button,
  st.page_link and st.expander accept.

To change the colours, edit the constants below and .streamlit/config.toml.
"""
from __future__ import annotations

import base64
import re

import streamlit as st

from core.state import (
    auto_advance_enabled,
    can_undo,
    get_df,
    get_source,
    history_labels,
    init_state,
    pop_notices,
    progress,
    queue_notice,
    set_auto_advance,
    undo,
)

# ------------------------------------------------------------------ palette
INK = "#0F172A"
MUTED = "#475569"
BORDER = "#E2E8F0"
BG = "#F8FAFC"
CARD = "#FFFFFF"
PRIMARY = "#2563EB"
PRIMARY_SOFT = "#EFF6FF"
ACCENT = "#0D9488"  # teal. For a pink accent use "#EC4899"
ACCENT_TEXT = "#0F766E"
LOCKED_BG = "#F1F5F9"
LOCKED_ICON = "#64748B"

# ------------------------------------------------------------------- icons
# name -> (SVG shapes on a 24x24 grid, Material Symbols name)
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


# ---------------------------------------------------------------- pipeline
# (icon, label, page): the six stages shown in the tracker and used for navigation
STEPS = [
    ("data", "Data", "pages/1_Data.py"),
    ("explore", "Explore", "pages/2_Explore.py"),
    ("preprocess", "Preprocess", "pages/3_Preprocess.py"),
    ("model", "Model", "pages/4_Model.py"),
    ("results", "Results", "pages/5_Results.py"),
    ("export", "Export", "pages/6_Export.py"),
]

# ------------------------------------------------------------------- style
_ROOT = f"""
:root {{
  --ink: {INK}; --muted: {MUTED}; --border: {BORDER}; --bg: {BG}; --card: {CARD};
  --primary: {PRIMARY}; --primary-soft: {PRIMARY_SOFT}; --accent: {ACCENT};
}}
"""

_CSS = (
    "<style>\n"
    "@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500&"
    "family=IBM+Plex+Sans:wght@400;500;600&display=swap');\n"
    + _ROOT
    + """
html, body, .stApp { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
.stApp { background: var(--bg); color: var(--ink); }
h1, h2, h3, h4 { font-family: 'IBM Plex Sans', sans-serif; font-weight: 600;
  letter-spacing: -0.01em; color: var(--ink); }

section[data-testid="stSidebar"] { background: var(--card); border-right: 1px solid var(--border); }
.side-title { display: flex; align-items: center; gap: 8px; font-weight: 600; margin: 4px 0 8px; }

/* buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a {
  font-weight: 500; border-radius: 8px; border: 1px solid var(--border);
  background: var(--card); color: var(--ink); box-shadow: 0 2px 6px rgba(15, 23, 42, .05);
  transition: border-color .15s, color .15s, background .15s, box-shadow .15s, transform .15s;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPageLink"] a:hover {
  border-color: var(--primary); color: var(--primary); background: var(--primary-soft);
  box-shadow: 0 4px 12px rgba(37, 99, 235, .10); transform: translateY(-1px);
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: var(--primary); border-color: var(--primary); color: #fff;
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
  background: #1D4ED8; border-color: #1D4ED8; color: #fff;
}
.stButton > button:disabled { background: #F1F5F9; color: #94A3B8; box-shadow: none; transform: none; }
:focus-visible { outline: 2px solid var(--primary) !important; outline-offset: 2px; }

/* the "continue" link at the end of a step */
[class*="st-key-next_step"] [data-testid="stPageLink"] a { background: var(--primary); border-color: var(--primary); }
[class*="st-key-next_step"] [data-testid="stPageLink"] a * { color: #fff !important; }
[class*="st-key-next_step"] [data-testid="stPageLink"] a:hover { background: #1D4ED8; border-color: #1D4ED8; }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { font-weight: 500; color: var(--muted); padding: 8px 14px; }
.stTabs [aria-selected="true"] { color: var(--primary); }
.stTabs [data-baseweb="tab-highlight"] { background: #FF8DB9; height: 3px; border-radius: 999px; }

/* metrics, expanders, figures */
[data-testid="stMetric"] { background: var(--card); border: 1px solid var(--border);
  border-radius: 12px; padding: 14px 16px; box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04); }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; font-weight: 500; }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stExpander"] details { background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04); }
[data-testid="stPyplotFigure"] > div, [data-testid="stImage"] img { background: var(--card);
  border: 1px solid var(--border); border-radius: 12px; padding: 10px;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04); }
[data-testid="stAlert"] { border-radius: 10px; }

/* page header */
.hdr { display: flex; align-items: center; gap: 14px; padding-bottom: 18px;
  margin: 0 0 24px; border-bottom: 1px solid var(--border); }
.hdr-icon { flex: none; width: 48px; height: 48px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--primary-soft) 0%, #FFE4EF 100%);
  border: 1px solid rgba(255, 141, 185, 0.35);
  box-shadow: 0 4px 12px rgba(255, 141, 185, 0.16); border-radius: 12px; }
.hdr-title { font-size: 1.65rem; font-weight: 600; line-height: 1.2; letter-spacing: -0.015em; }
.hdr-sub { margin-top: 2px; color: var(--muted); font-size: 1rem; max-width: 70ch; }

/* pipeline tracker */
.track { display: flex; flex-wrap: wrap; gap: 12px; margin: 0 0 28px; }
.step { display: flex; align-items: center; gap: 10px; min-width: 150px; padding: 10px 14px;
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  transition: transform 0.18s ease, box-shadow 0.18s ease; }
.step:hover { transform: translateY(-1px); box-shadow: 0 6px 14px rgba(15, 23, 42, 0.06); }
.step-icon { flex: none; width: 34px; height: 34px; display: grid; place-items: center; border-radius: 9px; }
.step-name { font-weight: 600; line-height: 1.2; }
.step-state { font-size: .8rem; line-height: 1.2; }
.step.done { border-color: #FF8DB9; box-shadow: 0 4px 12px rgba(255, 141, 185, 0.16); }
.step.done .step-icon { background: var(--accent); }
.step.done .step-state { color: """ + ACCENT_TEXT + """; }
.step.next { border: 2px solid var(--primary); padding: 9px 13px;
  box-shadow: 0 4px 14px rgba(37, 99, 235, 0.10); }
.step.next .step-icon { background: var(--primary-soft); }
.step.next .step-state { color: var(--primary); }
.step.locked { background: """ + LOCKED_BG + """; box-shadow: none; }
.step.locked .step-icon { background: var(--border); }
.step.locked .step-state { color: var(--muted); }

/* cards */
.sticker { background: var(--card); border: 1px solid var(--border); border-top: 3px solid #FF8DB9;
  border-radius: 12px; padding: 16px 20px; height: 100%;
  box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
  transition: box-shadow 0.2s ease, transform 0.2s ease; }
.sticker:hover { transform: translateY(-1px); box-shadow: 0 8px 20px rgba(15, 23, 42, 0.09); }
.sticker b { display: block; font-weight: 600; font-size: 1.05rem; margin-bottom: 4px; }
.sticker.empty { background: transparent; border-style: dashed; border-top-style: dashed;
  border-color: #CBD5E1; box-shadow: none; }
.stat { background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px 18px; box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05); }
.stat-label { color: var(--muted); font-size: .85rem; }
.stat-value { font-family: 'IBM Plex Mono', monospace; font-weight: 500; font-size: 1.75rem; line-height: 1.3; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
@media (max-width: 640px) { .hdr { flex-direction: column; align-items: flex-start; } }
</style>
"""
)


# ------------------------------------------------------------ page setup
def setup_page(title: str, icon: str = "home") -> None:
    """First call of every page: config, state, theme, sidebar, queued messages.

    ``icon`` is an icon name from this module (for example ``"data"``).
    """
    st.set_page_config(
        page_title=f"{title} | ML Analysis",
        page_icon=material_icon(icon),
        layout="wide",
    )
    init_state()
    st.markdown(_CSS, unsafe_allow_html=True)
    _sidebar_panel()
    for message in pop_notices():
        st.toast(message, icon=material_icon("check"))


def _sidebar_panel() -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="side-title">{icon_html("session", 18, PRIMARY)} Session</div>',
            unsafe_allow_html=True,
        )
        df = get_df()
        if df is None:
            st.caption("No dataset yet.")
        else:
            st.markdown(f"**{get_source() or 'Dataset'}**")
            st.caption(f"{len(df)} rows, {df.shape[1]} columns")
            labels = history_labels()
            if labels:
                st.caption("Steps applied")
                for i, label in enumerate(labels, 1):
                    st.write(f"{i}. {label}")
            if st.button(
                "Undo last step",
                icon=material_icon("undo"),
                disabled=not can_undo(),
                key="undo_btn",
            ):
                undo()
                st.rerun()

        st.divider()
        auto = st.toggle(
            "Go to the next step automatically",
            value=auto_advance_enabled(),
            key="auto_advance_toggle",
            help="When a step is finished, open the next page without using the menu.",
        )
        set_auto_advance(auto)


# ------------------------------------------------------------- components
def page_header(icon: str, title: str, subtitle: str, color: str | None = None) -> None:
    """Title block of a page. ``color`` is kept for old calls and ignored."""
    st.markdown(
        f'<div class="hdr"><div class="hdr-icon">{icon_html(icon, 26, PRIMARY)}</div>'
        f'<div><div class="hdr-title">{title}</div>'
        f'<div class="hdr-sub">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )


def pipeline_tracker() -> None:
    """Six steps that fill in as the user moves from Data to Export."""
    done = progress()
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
    done = progress()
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


def require_data():
    """Return the current DataFrame, or show a friendly stop screen."""
    df = get_df()
    if df is None:
        sticker(
            "No dataset yet",
            "Import a file or build a small table on the Data page, then come back here.",
            empty=True,
        )
        try:
            st.page_link("pages/1_Data.py", label="Go to Data", icon=material_icon("data"))
        except Exception:  # page run on its own, outside the multipage app
            st.caption("Open the Data page from the sidebar.")
        st.stop()
    return df


# ------------------------------------------------------------- navigation
def advance(page: str, message: str | None = None) -> None:
    """Call right after a step is finished (its result is already in the state).

    Automatic mode opens ``page`` now. Otherwise the page reloads so the
    sidebar is up to date, and the page shows its own next_step() button.
    ``message`` is shown as a notification on the page that comes next.
    """
    if message:
        queue_notice(message)
    if auto_advance_enabled():
        st.switch_page(page)
    st.rerun()


def next_step(page: str, label: str) -> None:
    """A "continue" link at the end of a page. Use it once per page and target."""
    key = "next_step_" + re.sub(r"\W+", "_", page)
    st.write("")
    with st.container(key=key):
        st.page_link(page, label=label, icon=material_icon("next"))