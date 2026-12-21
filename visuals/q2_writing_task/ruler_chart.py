"""The ruler from no AI to all AI."""

from functools import lru_cache
from html import escape

import numpy as np
from plotly.subplots import make_subplots

from visuals.q2_writing_task.colours import RULER, RULER_C, RULER_NOTE
from visuals.shared.colours import CARD, FONT, INK, MUTED, readable


@lru_cache(maxsize=8)
def ruler_figure(c5):
    """Top: the final probabilities. Bottom: one dot per word read, the diamond is the end.
    customdata links the points to the other views (see hover_links.js)."""
    P = c5.ordered(RULER)
    pos = P @ np.arange(len(RULER))  # average place on the ruler after every word
    lead = [RULER[i] for i in P.argmax(1)]
    n, final = len(pos), P[-1]
    read = np.arange(1, n + 1)
    stops = list(range(len(RULER)))

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.36, 0.64], vertical_spacing=0.15)

    # top: the bars
    fig.add_bar(x=stops, y=final, marker=dict(color=[RULER_C[t] for t in RULER],
                line=dict(color=[readable(RULER_C[t]) for t in RULER], width=1)),  # outline: light bars stay visible
                text=[f"{p:.0%}" for p in final], textposition="outside", cliponaxis=False,
                textfont=dict(size=12, color=INK), width=0.62, hoverinfo="skip", row=1, col=1)
    # invisible full-height bars, so that a 0% bar can be pointed at too
    top = max(final.max() * 1.3, 0.3)
    fig.add_bar(x=stops, y=[top] * len(stops), opacity=0, customdata=[f"task:{t}" for t in RULER], hoverinfo="text",
                hovertext=[f"<b>{p:.0%}</b> · {RULER_NOTE[t]}<br>{c5.lead_note(t)}" for t, p in zip(RULER, final)],
                row=1, col=1)

    # bottom: the reading trail
    hover = [f"<b>after word {i + 1}</b> · leading: <b>{lead[i]}</b> {P[i].max():.0%}<br>"
             f"<i>…{escape(' '.join(c5.words[max(0, i - 6): i + 1]))}</i>" for i in range(n)]
    fig.add_scatter(x=pos, y=read, mode="lines", line=dict(color="#9AA3AD", width=1.2),
                    hoverinfo="skip", row=2, col=1)
    fig.add_scatter(x=pos, y=read, mode="markers", customdata=read, text=hover,
                    hovertemplate="%{text}<extra></extra>",
                    marker=dict(size=5, color=[RULER_C[t] for t in lead], line=dict(color="white", width=0.5)),
                    row=2, col=1)
    fig.add_scatter(x=[pos[-1]], y=[n], mode="markers+text", text=["your text"], textposition="middle right",
                    textfont=dict(size=12, color=INK), customdata=[n], hovertext=[hover[-1]], hoverinfo="text",
                    marker=dict(size=13, symbol="diamond", color=RULER_C[lead[-1]], line=dict(color=INK, width=1.5)),
                    row=2, col=1)

    fig.update_layout(showlegend=False, paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(FONT, color=INK),
                      margin=dict(l=34, r=10, t=14, b=24), hovermode="closest", bargap=0, barmode="overlay",
                      hoverlabel=dict(bgcolor="white", font_size=13))
    axis = dict(range=[-0.5, len(RULER) - 0.5], tickvals=stops, showticklabels=True, showgrid=True,
                gridcolor="#E6EAF0", zeroline=False, ticklabeloverflow="allow")
    fig.update_xaxes(**axis, ticktext=[f"<b>{t}</b>" for t in RULER], tickfont=dict(size=12, color=INK), row=1, col=1)
    fig.update_xaxes(**axis, ticktext=["no AI"] + [""] * (len(RULER) - 2) + ["all AI"],
                     tickfont=dict(size=12, color=MUTED), row=2, col=1)
    fig.update_yaxes(range=[0, top], visible=False, row=1, col=1)
    fig.update_yaxes(autorange="reversed", title=dict(text="words read ↓", font=dict(size=12, color=MUTED),
                     standoff=2), tickfont=dict(size=12, color=MUTED), showgrid=False, zeroline=False, row=2, col=1)
    return fig
