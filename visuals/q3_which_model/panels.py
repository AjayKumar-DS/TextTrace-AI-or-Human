"""Draws Question 3's panel. `scan` is None until a text has been scanned."""

import streamlit as st

from visuals.q3_which_model.hexagon_chart import hexagon_figure
from visuals.q3_which_model.html_parts import answer_header, legend
from visuals.q3_which_model.model_stream_chart import model_stream_figure
from visuals.shared.layout import PLOT


def render(scan, truth):
    """The answer (closest of the six models), the hexagon path, the stream and the legend with logos."""
    with st.container(key="q3"):
        if not scan:
            st.markdown('<div class="hhead"><b>Which AI wrote it?</b></div>'
                        '<div class="hempty q3empty">Scan a text to see which AI model it is closest to.</div>',
                        unsafe_allow_html=True)
            return
        model = max(scan.final_q3, key=scan.final_q3.get)
        st.markdown(answer_header(model, scan.final_q3, scan.final5["human"], scan.is_ai, truth),
                    unsafe_allow_html=True)
        hexagon_col, stream_col = st.columns([1, 2], gap="small")
        with hexagon_col:
            st.plotly_chart(hexagon_figure(scan.q3), key="q3_hex", **PLOT)
        with stream_col:
            st.plotly_chart(model_stream_figure(scan.q3), key="q3_stream", **PLOT)
        st.markdown(legend(scan.final_q3), unsafe_allow_html=True)


# the same two charts as separate views, for the window layout (app.py)
def render_hexagon(scan, truth):
    """The answer header and the hexagon path."""
    with st.container(key="q3hex"):
        if not scan:
            st.markdown('<div class="hempty">Scan a text to see which AI model it is closest to.</div>',
                        unsafe_allow_html=True)
            return
        model = max(scan.final_q3, key=scan.final_q3.get)
        st.markdown(answer_header(model, scan.final_q3, scan.final5["human"], scan.is_ai, truth),
                    unsafe_allow_html=True)
        fig = hexagon_figure(scan.q3)
        # keep the hexagon's shape by shrinking the drawing area, not by widening the axis range: a window can be any
        # shape, and a widened range stays stuck after the window is resized
        fig.update_xaxes(constrain="domain")
        fig.update_yaxes(constrain="domain")
        st.plotly_chart(fig, key="q3_hex", **PLOT)


def render_stream(scan):
    """How the six model shares change while the text is read, with the legend."""
    with st.container(key="q3stream"):
        if not scan:
            st.markdown('<div class="hempty">Scan a text to see the model shares while reading.</div>',
                        unsafe_allow_html=True)
            return
        st.plotly_chart(model_stream_figure(scan.q3), key="q3_stream", **PLOT)
        st.markdown(legend(scan.final_q3), unsafe_allow_html=True)
