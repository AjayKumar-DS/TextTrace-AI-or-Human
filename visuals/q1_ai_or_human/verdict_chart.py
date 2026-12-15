"""Question 1 chart: how P(human) and P(AI) change while the text is read, word by word."""

from models.reading_path import human_vs_ai
from visuals.q1_ai_or_human.colours import HUMAN_AI_COLORS
from visuals.shared.layout import V_H, compact
from visuals.shared.stream_chart import stream_figure


def verdict_figure(c5):
    fig = compact(stream_figure(human_vs_ai(c5), ["human", "AI"], HUMAN_AI_COLORS, soft=True), V_H)
    fig.update_layout(margin=dict(l=30, r=2, t=4, b=30), xaxis_title_standoff=2, yaxis_title_text="%",
                      yaxis_title_standoff=4, legend=dict(orientation="h", y=1, yanchor="top", x=1,
                                                          xanchor="right", font_size=10.5, bgcolor="rgba(0,0,0,0)"))
    fig.data[0].hovertemplate = "<b>after word %{x}</b> (marked in the text)<extra></extra>"
    return fig
