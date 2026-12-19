"""Draws Question 3: the hexagon and the six models' shares."""

from functools import lru_cache

from visuals.q3_which_model.colours import MODEL_COLORS, logo
from visuals.q3_which_model.hexagon_chart import hexagon_figure
from visuals.shared.parts import answer_html, html, legend_html, show_chart
from visuals.shared.stream_chart import stream_figure


@lru_cache(maxsize=8)
def models_figure(q3):
    return stream_figure(q3, MODEL_COLORS)


def render_hexagon(scan):
    html(answer_html(scan.model, scan.final_q3[scan.model], MODEL_COLORS[scan.model], logo(scan.model)))
    show_chart(hexagon_figure(scan.q3), "hexagon_chart")


def render_models(scan):
    ranked = sorted(MODEL_COLORS, key=scan.final_q3.get, reverse=True)
    html(legend_html([(m, MODEL_COLORS[m], scan.final_q3[m], logo(m)) for m in ranked]))
    show_chart(models_figure(scan.q3), "models_chart")
