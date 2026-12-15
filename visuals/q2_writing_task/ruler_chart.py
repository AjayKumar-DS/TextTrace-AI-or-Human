"""Question 2 chart: the ruler of AI involvement."""

from html import escape

import numpy as np
from plotly.subplots import make_subplots

from visuals.q2_writing_task.colours import RULER, RULER_C, RULER_NOTE
from visuals.shared.colours import INK, MUTED, PAGE


def ruler_figure(c5):
    """Top: the final probability of each stop, human -> scratch. Bottom: the reading trail, one dot per word read,
    at the probability-weighted stop and coloured by the stop leading then; the diamond is the final answer. The word
    number is in customdata, so hovering a dot marks that word in the text."""
    P = c5.proba[:, [list(c5.classes).index(t) for t in RULER]]
    pos = P @ np.arange(len(RULER))  # expected stop on the ruler after every word
    lead = [RULER[i] for i in P.argmax(1)]
    n, final = len(pos), P[-1]
    stops = list(range(len(RULER)))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.36, 0.64], vertical_spacing=0.1)
    fig.add_bar(x=stops, y=final, marker=dict(color=[RULER_C[t] for t in RULER], line_width=0),
                text=[f"{p:.0%}" for p in final], textposition="outside", cliponaxis=False,
                textfont=dict(size=11, color=INK), customdata=[RULER_NOTE[t] for t in RULER], width=0.62,
                hovertemplate="<b>%{y:.0%}</b> · %{customdata}<extra></extra>", row=1, col=1)
    hover = [f"<b>after word {i + 1}</b> · leading: <b>{lead[i]}</b> {P[i].max():.0%}<br>"
             f"<i>…{escape(' '.join(c5.words[max(0, i - 6): i + 1]))}</i>" for i in range(n)]
    fig.add_scatter(x=pos, y=np.arange(1, n + 1), mode="lines", line=dict(color="#9AA3AD", width=1.2),
                    hoverinfo="skip", row=2, col=1)
    fig.add_scatter(x=pos, y=np.arange(1, n + 1), mode="markers", customdata=np.arange(1, n + 1), text=hover,
                    hovertemplate="%{text}<extra></extra>",
                    marker=dict(size=5, color=[RULER_C[t] for t in lead], line=dict(color="white", width=0.5)),
                    row=2, col=1)
    fig.add_scatter(x=[pos[-1]], y=[n], mode="markers+text", text=["your text"], textposition="middle right",
                    textfont=dict(size=11, color=INK), customdata=[n], hovertext=[hover[-1]], hoverinfo="text",
                    marker=dict(size=13, symbol="diamond", color=RULER_C[lead[-1]], line=dict(color=INK, width=1.5)),
                    row=2, col=1)
    fig.update_layout(showlegend=False, paper_bgcolor=PAGE, plot_bgcolor=PAGE, font=dict(size=10.5, color=INK),
                      margin=dict(l=34, r=10, t=14, b=24), hovermode="closest", bargap=0,
                      hoverlabel=dict(bgcolor="white", font_size=11.5))
    axis = dict(range=[-0.5, len(RULER) - 0.5], tickvals=stops, showticklabels=True, showgrid=True,
                gridcolor="#DADDE2", zeroline=False)
    fig.update_xaxes(**axis, ticktext=[f"<b>{t}</b>" for t in RULER], tickfont=dict(size=11, color=INK), row=1, col=1)
    fig.update_xaxes(**axis, ticktext=["no AI"] + [""] * (len(RULER) - 2) + ["all AI"],
                     tickfont=dict(size=9.5, color=MUTED), row=2, col=1)
    fig.update_yaxes(range=[0, max(final.max() * 1.3, 0.3)], visible=False, row=1, col=1)
    fig.update_yaxes(autorange="reversed", title=dict(text="words read ↓", font=dict(size=10, color=MUTED),
                     standoff=2), tickfont=dict(size=9, color=MUTED), showgrid=False, zeroline=False, row=2, col=1)
    return fig
