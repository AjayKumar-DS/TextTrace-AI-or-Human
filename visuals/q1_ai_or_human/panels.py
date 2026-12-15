"""Draws Question 1's three panels. `scan` is None until a text has been scanned."""

import streamlit as st

from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C
from visuals.q1_ai_or_human.html_parts import gauge_svg
from visuals.q1_ai_or_human.verdict_chart import verdict_figure
from visuals.q1_ai_or_human.word_cloud import tug_cloud
from visuals.shared.helpers import sig_chip
from visuals.shared.layout import PLOT


def render_prediction(scan, truth):
    """The verdict pill, P(human) / P(AI) and the gauge."""
    with st.container(key="pred"):
        if scan:
            p_ai = 1 - scan.final5["human"]
            pill = (f'<span class="ppill" style="background:{AI_C if scan.is_ai else HUMAN_C}">'
                    f'{"AI-WRITTEN" if scan.is_ai else "HUMAN-WRITTEN"}</span>')
            if truth:
                real = "AI" if truth["label"] == "ai" else "human"
                pill = f'<div class="ptop">{pill}{sig_chip(f"SIG: <b>{real}</b>", (real == "AI") == scan.is_ai)}</div>'
            rows = (f'<div class="prow"><i style="background:{HUMAN_C}"></i>Human-like<b>{1 - p_ai:.0%}</b></div>'
                    f'<div class="prow"><i style="background:{AI_C}"></i>AI-like<b>{p_ai:.0%}</b></div>')
        else:
            p_ai, pill = None, '<span class="ppill" style="background:#A9B1BA">NOT SCANNED</span>'
            rows = '<div class="prow" style="color:#656D76">Scan a text to see the verdict.</div>'
        st.markdown(f'<div class="hhead"><b>Prediction</b></div><div class="pred">{gauge_svg(p_ai)}'
                    f'<div class="pside">{pill}{rows}</div></div>', unsafe_allow_html=True)


def render_word_cloud(scan):
    """The strongest words, pulling toward human (blue) or AI (orange)."""
    with st.container(key="tug"):
        svg = tug_cloud(scan.totals, scan.uses) if scan else None
        legend = (f'<div class="tlegend"><span style="color:{HUMAN_C}"><i style="background:{HUMAN_C}"></i>human'
                  f'</span><span style="color:{AI_C}"><i style="background:{AI_C}"></i>AI</span></div>' if svg else "")
        body = (f'<div class="tcloud">{svg}</div>' if svg
                else '<div class="hempty">Scan a text to see its strongest words.</div>')
        st.markdown(f'<div class="tug"><div class="hhead"><b>Word tug-of-war</b>{legend}</div>{body}</div>',
                    unsafe_allow_html=True)


def render_verdict_stream(scan):
    """How the verdict forms while the text is read."""
    with st.container(key="verdict"):
        if not scan:
            st.markdown('<div class="hhead"><b>How the verdict forms while reading</b></div>'
                        '<div class="hempty q3empty">Scan a text to see how the AI-or-human verdict forms.</div>',
                        unsafe_allow_html=True)
            return
        st.plotly_chart(verdict_figure(scan.c5), key="verdict_stream", **PLOT)
