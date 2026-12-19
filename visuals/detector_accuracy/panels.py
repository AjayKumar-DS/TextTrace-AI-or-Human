"""Draws the confusion matrix. After a scan it also marks the column of your text."""

import streamlit as st

from calculations.accuracy import AI_OR_HUMAN, MODEL, TASK, VIEWS, Subset, confusion, detector_answer, true_answer
from visuals.dataset_explorer.panels import chosen_subset
from visuals.detector_accuracy.html_parts import stat_chip
from visuals.detector_accuracy.matrix_chart import confusion_figure, mark_text
from visuals.shared.parts import empty_box, html, show_chart

KINDS = {AI_OR_HUMAN: "verdict", TASK: "task", MODEL: "model"}


def render_accuracy(scan, truth):
    with st.container(key="conf_head"):
        view = st.segmented_control("Question", VIEWS, default=VIEWS[0], key="conf_view", required=True,
                                    label_visibility="collapsed")
        subset = chosen_subset()
        counts, correct, rows, cols = confusion(view, subset)
        if not counts.sum():
            return empty_box("No texts for this question in your selection.")
        right = counts * correct
        fig = confusion_figure(counts, correct, rows, cols, KINDS[view])
        n = counts.sum()
        label = "overall accuracy" if subset == Subset() else f"accuracy on your {n:,} texts"
        chips = stat_chip(right.sum() / n, label, f"{n:,} {'' if view == AI_OR_HUMAN else 'AI '}test texts")
        if scan:
            called, true = detector_answer(view, scan), true_answer(view, truth)
            col, row = cols.index(called), rows.index(true) if true in rows else None
            mark_text(fig, col, row, len(rows), len(cols))
            n_called = counts[:, col].sum()
            chips += stat_chip(right[:, col].sum() / max(n_called, 1), f"right when it says <b>{called}</b>",
                               f"Your text was called {called}. Over {n_called:,} test texts called {called}, this "
                               f"share was correct.{'' if row is None else ' The ringed cell is the true answer.'}",
                               dark=True)
        html(f'<div class="cchips">{chips}</div>')
    show_chart(fig, "conf_chart")
