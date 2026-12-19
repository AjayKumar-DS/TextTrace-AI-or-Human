"""Draws the dataset explorer: two filters and the chart."""

from dataclasses import replace

import streamlit as st

from calculations.accuracy import AI_OR_HUMAN, MODELS, SOURCES, Subset, mistakes
from visuals.dataset_explorer.explore_chart import explore_figure
from visuals.shared.parts import empty_box, html, show_chart


def _question():
    """The question chosen in the confusion matrix window."""
    return st.session_state.get("conf_view") or AI_OR_HUMAN


def _filters():
    state = st.session_state
    return state.get("explore_source") or "", state.get("explore_writer") or ""


def _chart_key():
    """A new filter gives a new chart, so an old selection does not stay active."""
    return "_".join(["explore", _question(), *_filters()])


def chosen_subset():
    """The texts chosen in this window; all texts when it is closed."""
    if "explore" not in st.session_state["windows"]:
        return Subset()
    selection = st.session_state.get(_chart_key(), {}).get("selection", {})
    picked = {p["customdata"] for p in selection.get("points", []) if "customdata" in p}
    return Subset(*_filters(), tuple(sorted(picked)))


def render_explorer():
    with st.container(horizontal=True, key="explore_filters"):
        st.selectbox("Texts from", SOURCES, index=None, placeholder="All sources", key="explore_source",
                     label_visibility="collapsed")
        st.selectbox("Written by", ["human", *MODELS], index=None, placeholder="All writers", key="explore_writer",
                     label_visibility="collapsed")
    question, subset = _question(), chosen_subset()
    # the chart still shows the points that are not selected, only faded
    by_source = mistakes(question, replace(subset, source="", picked=()), ["source"])
    by_year = mistakes(question, replace(subset, picked=()), ["source", "year"])
    chosen = mistakes(question, subset, ["writer"])
    texts, wrong = chosen["texts"].sum(), chosen["wrong"].sum()
    if not texts:
        return empty_box(f"“{question}” has no texts for these filters.")
    html(f'<div class="chosen"><b>{texts:,} texts</b> · <b>{wrong / texts:.1%} wrong</b> ({question}) '
         f'{", ".join(subset.picked)}</div>')
    show_chart(explore_figure(by_source, by_year, subset.source), _chart_key(), select=True)
