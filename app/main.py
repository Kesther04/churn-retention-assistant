"""Entry point: page setup and routing between the landing page and the dashboard."""

import sys
from pathlib import Path

# Add project root directory to python path for modular imports
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import streamlit as st

from ui import DASHBOARD_PAGE, LANDING_PAGE, load_css

st.set_page_config(page_icon="🔮", layout="wide", initial_sidebar_state="auto")
st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

page = st.navigation(
    [
        st.Page(LANDING_PAGE, title="Churn Retention Assistant", default=True),
        st.Page(DASHBOARD_PAGE, title="Churn dashboard", url_path="dashboard"),
    ],
    position="hidden",
)
page.run()
