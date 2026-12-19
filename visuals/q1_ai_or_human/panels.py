"""Draws Question 1: the prediction, the strongest words and the verdict chart."""

import streamlit as st

from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C
from visuals.q1_ai_or_human.html_parts import gauge_svg
from visuals.q1_ai_or_human.verdict_chart import verdict_figure
from visuals.q1_ai_or_human.word_bars import tug_bars_html
from visuals.q1_ai_or_human.word_cloud import tug_cloud_svg
from visuals.shared.parts import empty_box, html, legend_html, show_chart

WORD_STYLES = ["Word cloud", "Tug-of-war"]


def render_prediction(scan, truth):
    """The gauge and the verdict."""
    if scan:
        p_ai = 1 - scan.final5["human"]
        verdict, color = ("AI-WRITTEN", AI_C) if scan.is_ai else ("HUMAN-WRITTEN", HUMAN_C)
        rows = (f'<div class="prow"><i style="background:{HUMAN_C}"></i>Human-like<b>{1 - p_ai:.0%}</b></div>'
                f'<div class="prow"><i style="background:{AI_C}"></i>AI-like<b>{p_ai:.0%}</b></div>')
    else:
        p_ai, verdict, color = None, "NOT SCANNED", "#A9B1BA"
        rows = '<div class="prow muted">Scan a text to see the verdict.</div>'
    chip = ""
    if truth:  # show the true label, and whether the detector was right
        label = "AI" if truth["label"] == "ai" else "human"
        right = (label == "AI") == scan.is_ai
        chip = (f'<span class="truth {"ok" if right else "bad"}">SIG: <b>{label}</b> '
                f'{"✓" if right else "✗"}</span>')
    with st.container(key="pred"):
        html(f'<div class="pred">{gauge_svg(p_ai)}<div class="pside"><div class="ptop">'
             f'<span class="ppill" style="background:{color}">{verdict}</span>{chip}</div>{rows}</div></div>')


def render_words(scan):
    """The strongest words, as a cloud or as bars."""
    if not any(scan.totals.values()):
        empty_box("This text has no words to weigh.")
    elif _word_style() == "Tug-of-war":
        html(tug_bars_html(scan))
    else:
        html(f'<div class="tlegend"><span style="color:{HUMAN_C}"><i></i>human</span>'
             f'<span style="color:{AI_C}"><i></i>AI</span></div>{tug_cloud_svg(scan)}')


def _word_style():
    """The switch between cloud and bars. Streamlit forgets it when the window closes, so we keep a copy."""
    st.session_state.setdefault("word_switch", st.session_state.get("word_style", WORD_STYLES[0]))
    st.session_state["word_style"] = st.segmented_control(
        "Show the words as", WORD_STYLES, key="word_switch", required=True, label_visibility="collapsed")
    return st.session_state["word_style"]


def render_verdict(scan):
    """P(human) and P(AI) while the text is read."""
    p_human = scan.final5["human"]
    html(legend_html([("human", HUMAN_C, p_human, ""), ("AI", AI_C, 1 - p_human, "")]))
    show_chart(verdict_figure(scan.c5), "verdict_chart")
