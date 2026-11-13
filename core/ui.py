"""Shared look and feel: a sticker-book lab.

Every page starts with setup_page(...) then page_header(...).
"""
from __future__ import annotations

import streamlit as st

from core.state import (
    can_undo,
    get_df,
    get_source,
    history_labels,
    init_state,
    progress,
    undo,
)

STEPS = [
    ("📥", "Data", "#FF8DB9"),
    ("🔭", "Explore", "#FFD96B"),
    ("🧼", "Preprocess", "#8FE3C0"),
    ("🤖", "Model", "#9CC9FF"),
    ("📊", "Results", "#C9B6FF"),
    ("📦", "Export", "#FFB98A"),
]

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Figtree:wght@400;500;600&display=swap');

:root { --ink: #2B1A4A; }

html, body, .stApp, [data-testid="stMarkdownContainer"] p {
  font-family: 'Figtree', system-ui, sans-serif;
  color: var(--ink);
}
.stApp {
  background-color: #EFE9FF;
  background-image: radial-gradient(#D6C8FF 1.3px, transparent 1.3px);
  background-size: 22px 22px;
}
h1, h2, h3, h4 { font-family: 'Fredoka', 'Figtree', sans-serif; color: var(--ink); letter-spacing: 0.1px; }

section[data-testid="stSidebar"] { border-right: 3px solid var(--ink); }

.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a {
  font-family: 'Fredoka', sans-serif; font-weight: 600; color: var(--ink);
  background: #FF8DB9; border: 3px solid var(--ink); border-radius: 14px;
  box-shadow: 4px 4px 0 var(--ink); transition: transform .12s, box-shadow .12s;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stPageLink"] a:hover {
  transform: translate(2px, 2px); box-shadow: 2px 2px 0 var(--ink); color: var(--ink); border-color: var(--ink);
}
.stButton > button:disabled { background: #E4DCF7; box-shadow: none; opacity: .7; }
:focus-visible { outline: 3px solid var(--ink) !important; outline-offset: 2px; }

/* page header */
.hero { display: flex; align-items: center; gap: 18px; background: var(--tint);
  border: 3px solid var(--ink); border-radius: 26px; box-shadow: 7px 7px 0 var(--ink);
  padding: 20px 26px; margin: 4px 0 26px; }
.hero-badge { flex: none; width: 64px; height: 64px; display: grid; place-items: center;
  font-size: 34px; background: #fff; border: 3px solid var(--ink); border-radius: 50%; transform: rotate(-8deg); }
.hero-title { font-family: 'Fredoka', sans-serif; font-weight: 700; font-size: 2.1rem; line-height: 1.1; }
.hero-sub { margin-top: 4px; font-size: 1.05rem; max-width: 60ch; }

/* pipeline tracker */
.track { display: flex; flex-wrap: wrap; gap: 16px; margin: 6px 0 30px; }
.step { min-width: 132px; padding: 10px 16px; border: 3px solid var(--ink); border-radius: 18px;
  box-shadow: 4px 4px 0 var(--ink); font-family: 'Fredoka', sans-serif; font-weight: 600; font-size: 1.1rem; }
.step small { display: block; font-family: 'Figtree', sans-serif; font-weight: 500; font-size: .8rem; }
.step:nth-child(odd) { transform: rotate(-1.6deg); }
.step:nth-child(even) { transform: rotate(1.6deg); }
.step.next { background: #fff; border-style: dashed; }
.step.locked { background: #E4DCF7; color: #6F6190; border-color: #8D7FB0; box-shadow: none; }

/* sticker card */
.sticker { background: #fff; border: 3px solid var(--ink); border-radius: 20px;
  box-shadow: 6px 6px 0 var(--ink); padding: 16px 20px; height: 100%; }
.sticker b { font-family: 'Fredoka', sans-serif; font-size: 1.15rem; display: block; margin-bottom: 4px; }
.sticker.empty { border-style: dashed; box-shadow: none; background: rgba(255,255,255,.65); }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
@media (max-width: 640px) { .hero { flex-direction: column; align-items: flex-start; } }
</style>
"""


def setup_page(title: str, icon: str = "🧪") -> None:
    """First call of every page: config, state, theme, sidebar panel."""
    st.set_page_config(page_title=f"{title} | ML Analysis", page_icon=icon, layout="wide")
    init_state()
    st.markdown(_CSS, unsafe_allow_html=True)
    _sidebar_panel()


def _sidebar_panel() -> None:
    with st.sidebar:
        st.markdown("### 🧪 Your session")
        df = get_df()
        if df is None:
            st.caption("No dataset yet.")
            return
        st.markdown(f"**{get_source() or 'Dataset'}**")
        st.caption(f"{len(df)} rows, {df.shape[1]} columns")
        labels = history_labels()
        if labels:
            st.caption("Steps applied")
            for i, label in enumerate(labels, 1):
                st.write(f"{i}. {label}")
        if st.button("Undo last step", disabled=not can_undo(), key="undo_btn"):
            undo()
            st.rerun()


def page_header(emoji: str, title: str, subtitle: str, color: str = "#FF8DB9") -> None:
    st.markdown(
        f'<div class="hero" style="--tint:{color}">'
        f'<div class="hero-badge">{emoji}</div>'
        f'<div><div class="hero-title">{title}</div>'
        f'<div class="hero-sub">{subtitle}</div></div></div>',
        unsafe_allow_html=True,
    )


def pipeline_tracker() -> None:
    """Six stickers that fill in as the user moves through the app."""
    done = progress()
    next_idx = done.index(False) if False in done else -1
    parts = []
    for i, (emoji, name, color) in enumerate(STEPS):
        if done[i]:
            cls, status, style = "done", "done", f' style="background:{color}"'
        elif i == next_idx:
            cls, status, style = "next", "up next", ""
        else:
            cls, status, style = "locked", "waiting", ""
        parts.append(f'<div class="step {cls}"{style}>{emoji} {name}<small>{status}</small></div>')
    st.markdown(f'<div class="track">{"".join(parts)}</div>', unsafe_allow_html=True)


def sticker(title: str, body: str, empty: bool = False) -> None:
    cls = "sticker empty" if empty else "sticker"
    st.markdown(f'<div class="{cls}"><b>{title}</b>{body}</div>', unsafe_allow_html=True)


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
            st.page_link("pages/1_Data.py", label="Go to Data", icon="📥")
        except Exception:  # page run on its own, outside the multipage app
            st.caption("Open the Data page from the sidebar.")
        st.stop()
    return df
