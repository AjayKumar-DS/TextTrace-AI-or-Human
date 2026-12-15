"""Draws the accuracy panel. `scan` is None until a text has been scanned."""

import streamlit as st

from calculations.accuracy import VIEWS, confusion, load_test_predictions, text_in_matrix
from visuals.detector_accuracy.html_parts import stat_chip
from visuals.detector_accuracy.matrix_chart import confusion_figure, mark_matrix
from visuals.shared.layout import CONF_H, PLOT

test_predictions = st.cache_data(show_spinner=False)(load_test_predictions)


def render(scan, truth):
    """The question switch, the stat chips and the matrix; after a scan the text's own column is marked."""
    with st.container(key="conf"):
        view = st.session_state.get("conf_view") or VIEWS[0]
        d = test_predictions()
        counts, rows, cols, acc = confusion(d, view)
        fig = confusion_figure(counts, rows, cols, view, CONF_H)
        n = len(d) if view == VIEWS[0] else int((d["label"] != "human").sum())
        chips = stat_chip(acc, "overall accuracy", f"{n:,} {'test texts' if view == VIEWS[0] else 'AI test texts'}")
        if scan:
            col, row, called, prec, n_called = text_in_matrix(d, view, scan.final5, scan.final_q3, truth)
            mark_matrix(fig, col, row, len(rows), len(cols))
            chips += stat_chip(prec, f"right when it says <b>{called}</b>",
                               f"Your text was called {called}. Over {n_called:,} test texts called {called}, this "
                               "share was correct." + (" The ringed cell is your text's true answer."
                                                       if row is not None else ""), True)
        with st.container(key="conf_head"):
            st.markdown('<div class="q3head"><b>How often the detector is right</b></div>', unsafe_allow_html=True)
            st.segmented_control("Question", VIEWS, default=VIEWS[0], key="conf_view", label_visibility="collapsed")
            st.markdown(f'<div class="cchips">{chips}</div>', unsafe_allow_html=True)
        st.plotly_chart(fig, key="conf_fig", **PLOT)
