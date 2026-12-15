"""Draws the input box, or after Scan the text coloured word by word. `scan` is None until a text has been scanned."""

import streamlit as st

from visuals.q1_ai_or_human.colours import TEXT_TOP
from visuals.q1_ai_or_human.html_parts import heat_html, scale_html
from visuals.input_box.callbacks import edit_text, new_text, pick_random_sig, scan_text

TEXT_H = 177  # px height of the text box


def render(scan):
    with st.container(key="editor"):
        head = '<div class="ehead"><b>Check a text</b>'
        if scan:
            head += f'<span class="esub">word by word</span>{scale_html(TEXT_TOP)}'
        elif st.session_state.pop("empty_scan", False):
            head += '<span class="ewarn">Enter a paragraph before scanning.</span>'
        st.markdown(head + "</div>", unsafe_allow_html=True)
        if scan:
            st.markdown(f'<div class="heat-text">{heat_html(scan.text, scan.chunks, scan.scores)}</div>',
                        unsafe_allow_html=True)
            n = len(scan.text.split())
        else:
            n = len(st.text_area("Paragraph to scan", height=TEXT_H, key="input_text", label_visibility="collapsed",
                                 placeholder="Paste or write a paragraph…").split())
        with st.container(horizontal=True, key="editor_buttons"):
            if scan:
                st.button("New text", icon=":material/add:", key="new", on_click=new_text)
                st.button("Edit", icon=":material/edit:", key="edit", on_click=edit_text)
            else:
                st.button("Scan", icon=":material/search:", key="scan", on_click=scan_text)
            st.button("Random SIG text", icon=":material/casino:", key="random", on_click=pick_random_sig)
            st.markdown(f'<span class="wcount">{n} word{"" if n == 1 else "s"}</span>', unsafe_allow_html=True)
