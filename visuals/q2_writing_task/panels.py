"""Draws Question 2's panel. `scan` is None until a text has been scanned."""

import streamlit as st

from visuals.q2_writing_task.colours import RULER, RULER_C
from visuals.q2_writing_task.ruler_chart import ruler_figure
from visuals.shared.colours import INK
from visuals.shared.helpers import sig_chip
from visuals.shared.layout import PLOT


def render(scan, truth):
    """The answer (best of the four AI tasks) and the ruler."""
    with st.container(key="space"):
        head = '<div class="q3head"><b>Which writing task?</b>'
        if not scan:
            st.markdown(head + '</div><div class="hempty q3empty">Scan a text to see how much AI was involved: '
                        "human → polish → rewrite → generate → scratch.</div>", unsafe_allow_html=True)
            return
        final5 = scan.final5
        task = max(RULER[1:], key=final5.get)  # the best of the four AI tasks
        dark = task in ("generate", "scratch")  # light oranges need dark text to stay readable (WCAG)
        head += (f'<span class="q3ans" style="--m:{RULER_C[task]};color:{RULER_C[task] if dark else INK}">{task}'
                 f'<i style="color:{"white" if dark else INK}">{final5[task]:.0%}</i></span>')
        if not scan.is_ai:
            head += f'<span class="q3note">looks human ({final5["human"]:.0%}): read as "closest AI task"</span>'
        if truth and truth["task"] != "human":
            head += sig_chip(f'SIG label: <b>{truth["task"]}</b>', truth["task"] == task)
        st.markdown(head + "</div>", unsafe_allow_html=True)
        st.plotly_chart(ruler_figure(scan.c5), key="space_fig", **PLOT)
