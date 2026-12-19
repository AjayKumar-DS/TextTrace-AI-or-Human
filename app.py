"""TextTrace: was a text written by a human or an AI, for which writing task, and by which model?

Run:  streamlit run app.py

scan() calculates everything once; each folder in visuals/ then draws its part from that result.
"""

import streamlit as st

from calculations.scan import scan as compute_scan
from visuals.hover_links import panels as hover_links
from visuals.input_box import panels as input_box
from visuals.input_box.callbacks import known_truth
from visuals.q1_ai_or_human import panels as q1
from visuals.shared.css import page_css
from visuals.summary import panels as summary
from visuals.windows import panels as windows

st.set_page_config(page_title="TextTrace", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{page_css()}</style>", unsafe_allow_html=True)

text = st.session_state.get("scanned")  # None until Scan is pressed
scan = compute_scan(text) if text else None
truth = known_truth(text) if text else None  # only known for a Random SIG text

left, right = st.columns([1, 3], gap="small")
with left, st.container(key="left"):
    summary.render_title()
    with st.container(key="result"):
        q1.render_prediction(scan, truth)
        summary.render_answers(scan)
    input_box.render(scan)
with right, st.container(key="right"):
    windows.render(scan, truth)

hover_links.render()
