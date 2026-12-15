"""TextTrace: is a text written by a human or an AI, which writing task, and which AI model? Everything on one screen.

Run:  streamlit run app.py

How it fits together
    calculations/scan.py   runs the detector on the text and returns one `Scan` with every number the page needs
    visuals/<folder>/      each part of the page draws itself from that `Scan` (see visuals/__init__.py)
"""

import streamlit as st

from calculations.scan import scan as compute_scan
from visuals.detector_accuracy import panels as accuracy
from visuals.hover_links import panels as hover_links
from visuals.q1_ai_or_human import panels as q1
from visuals.q2_writing_task import panels as q2
from visuals.q3_which_model import panels as q3
from visuals.shared.css import page_css
from visuals.input_box import panels as input_box
from visuals.input_box.callbacks import known_truth

st.set_page_config(page_title="TextTrace", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{page_css()}</style>", unsafe_allow_html=True)

text = st.session_state.get("scanned")  # the text after pressing Scan, else None
scan = compute_scan(text) if text else None
truth = known_truth(text) if text else None  # the true labels, only for a Random SIG text

# the page layout: Question 1 and the text on the top left, the accuracy matrix on the right, Questions 2 and 3 below
top_left, accuracy_col = st.columns([2.7, 1], gap="small")
with top_left:
    prediction_col, cloud_col = st.columns([1, 2.3], gap="small")
    text_col, verdict_col = st.columns([1.05, 1], gap="small")
q2_col, q3_col = st.columns([1, 1.35], gap="small")

with text_col:
    input_box.render(scan)
with prediction_col:
    q1.render_prediction(scan, truth)
with cloud_col:
    q1.render_word_cloud(scan)
with verdict_col:
    q1.render_verdict_stream(scan)
with q2_col:
    q2.render(scan, truth)
with q3_col:
    q3.render(scan, truth)
with accuracy_col:
    accuracy.render(scan, truth)

hover_links.render()
