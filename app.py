"""TextTrace: is a text written by a human or an AI, which writing task, and which AI model? Everything on one screen.

Run:  streamlit run app.py

How it fits together
    calculations/scan.py   runs the detector on the text and returns one `Scan` with every number the page needs
    visuals/<folder>/      each part of the page draws itself from that `Scan` (see visuals/__init__.py)
"""

import streamlit as st

from calculations.scan import scan as compute_scan
from visuals.hover_links import panels as hover_links
from visuals.q1_ai_or_human import panels as q1
from visuals.shared.css import page_css
from visuals.windows import panels as windows
from visuals.input_box import panels as input_box
from visuals.input_box.callbacks import known_truth

st.set_page_config(page_title="TextTrace", layout="wide", initial_sidebar_state="collapsed")
st.markdown(f"<style>{page_css()}</style>", unsafe_allow_html=True)

text = st.session_state.get("scanned")  # the text after pressing Scan, else None
scan = compute_scan(text) if text else None
truth = known_truth(text) if text else None  # the true labels, only for a Random SIG text

# experiment: the result and the text on the left quarter; the rest is empty space where the user opens the six views
# as windows, drags them by the title bar and resizes them (visuals/windows/)
left_col, canvas_col = st.columns([1, 3], gap="small")
with left_col, st.container(key="left"):
    windows.render_title()
    q1.render_prediction(scan, truth)
    windows.render_answers(scan)
    input_box.render(scan)
with canvas_col:
    windows.render_toolbar(scan)
    windows.render_canvas(scan, truth)

hover_links.render()
