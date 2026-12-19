"""P(human) and P(AI) after every word."""

from functools import lru_cache

from models.reading_path import human_vs_ai
from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C
from visuals.shared.stream_chart import stream_figure


@lru_cache(maxsize=8)
def verdict_figure(c5):
    fig = stream_figure(human_vs_ai(c5), {"human": HUMAN_C, "AI": AI_C}, soft=True)
    fig.data[0].hovertemplate = "<b>after word %{x}</b> (marked in the text)<extra></extra>"
    return fig
