"""Draws Question 2: the closest writing task and the ruler."""

from visuals.q2_writing_task.colours import RULER_C
from visuals.q2_writing_task.ruler_chart import ruler_figure
from visuals.shared.parts import answer_html, html, show_chart


def render_task(scan):
    html(answer_html(scan.task, scan.final5[scan.task], RULER_C[scan.task]))
    show_chart(ruler_figure(scan.c5), "task_chart")
