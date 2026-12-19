"""Draws the text box, or the coloured text after a scan."""

import streamlit as st

from visuals.input_box.callbacks import edit_text, new_text, pick_random_sig, scan_text
from visuals.q1_ai_or_human.html_parts import coloured_text_html, scale_html
from visuals.shared.parts import html


def render(scan):
    with st.container(key="editor"):
        if scan:
            html(scale_html(len(scan.text.split())))
            html(coloured_text_html(scan))
        else:
            warning = "Enter a text before scanning." if st.session_state.pop("empty_scan", False) else ""
            html(f'<div class="texthead"><b>Your text</b><em class="warn">{warning}</em></div>')
            st.text_area("Paragraph to scan", key="input_text", label_visibility="collapsed",
                         placeholder="Paste or write a paragraph…")
        with st.container(horizontal=True, key="editor_buttons"):
            if scan:
                st.button("New text", icon=":material/add:", key="new", on_click=new_text)
                st.button("Edit", icon=":material/edit:", key="edit", on_click=edit_text)
            else:
                st.button("Scan", icon=":material/search:", key="scan", on_click=scan_text)
            st.button("Random SIG text", icon=":material/casino:", key="random", on_click=pick_random_sig)
