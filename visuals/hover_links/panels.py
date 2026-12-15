"""Adds the hover-link script to the page."""

from pathlib import Path

import streamlit as st

SCRIPT = (Path(__file__).parent / "hover_links.js").read_text(encoding="utf-8")


def render():
    with st.container(key="link_js"):
        st.iframe(f"<script>\n{SCRIPT}</script>", height=1)
