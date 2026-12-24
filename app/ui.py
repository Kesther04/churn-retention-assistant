"""Helpers shared by the landing page and the dashboard."""

import re
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent

LANDING_PAGE = "views/landing.py"
DASHBOARD_PAGE = "views/dashboard.py"

BRAND = """
<div class="nav-brand">
    <svg viewBox="0 0 24 24" fill="none" stroke="#7C3AED" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true">
        <path d="M13 2 4 14h7l-1 8 10-13h-7l1-7z"/>
    </svg>
    Retention Assistant
</div>
"""


@st.cache_data(show_spinner=False)
def load_css() -> str:
    return (APP_DIR / "styles.css").read_text(encoding="utf-8")


def html(markup: str) -> None:
    """Renders trusted markup. Escape any dynamic value before passing it in."""
    st.markdown(re.sub(r"\s*\n\s*", " ", markup).strip(), unsafe_allow_html=True)
