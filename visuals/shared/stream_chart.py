"""The answer after every word read, as a stacked stream. Used by Question 1 (two classes) and Question 3 (six models)."""

import numpy as np
import plotly.graph_objects as go

from models.reading_path import ReadingPath, fragment, stable_turning_points
from visuals.shared.colours import CARD, FONT, GRID, HOVER, WARM_INK
from visuals.shared.helpers import blend, ordered


def stream_figure(
    path: ReadingPath, order: list[str], colors: dict, height: int = 470, icons: dict | None = None,
    soft: bool = False,
) -> go.Figure:
    """`icons` (class -> image URI): the plotly legend is hidden because the app draws one with logos under the
    chart. `soft`: pale fills with a full-colour edge line, for two-class charts where solid blocks would dominate."""
    P = ordered(path, order)
    x = np.arange(1, len(P) + 1)
    fig = go.Figure()
    # invisible line that carries the text fragment in the shared hover box
    fig.add_trace(
        go.Scatter(
            x=x,
            y=np.full(len(x), 100),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            customdata=[fragment(path.words, i) for i in range(len(x))],
            hovertemplate="<b>after word %{x}</b><br><i>%{customdata}</i><extra></extra>",
        )
    )
    for j, c in enumerate(order):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=100 * P[:, j],
                name=c,
                stackgroup="one",
                mode="lines",
                # soft: only the bottom band keeps an edge line; the top band's edge is always at 100 %
                line=dict(width=(2.5 if j < len(order) - 1 else 0) if soft else 0.5, color=colors[c]),
                fillcolor=blend(colors[c], CARD, 0.35) if soft else colors[c],
                hovertemplate=f"<span style='color:{colors[c]}'>■</span> {c}  <b>%{{y:.0f}}%</b><extra></extra>",
            )
        )
    # long texts: shade every other 150-word part and label it
    if path.spans and len(path.spans) > 1:
        for k, (a, b) in enumerate(path.spans):
            if k:
                fig.add_shape(
                    type="line", x0=a + 0.5, x1=a + 0.5, y0=0, y1=100, line=dict(color=WARM_INK, width=1.5, dash="dash"),
                    opacity=0.45,
                )
            if k % 2:
                fig.add_vrect(
                    x0=a + 0.5, x1=b + 0.5, y0=0, y1=100, yref="y", fillcolor=WARM_INK, opacity=0.07, line_width=0,
                    layer="above",
                )
            fig.add_annotation(
                x=a + 1, y=2, text=f"part {k + 1}", showarrow=False, xanchor="left", yanchor="bottom",
                font=dict(size=11, color="white"), bgcolor="rgba(47,42,35,.45)", borderpad=2,
            )
    sub = ReadingPath(path.detector, order, path.words, P)
    last_x = -1e9
    for i, cls in stable_turning_points(sub)[1:8]:
        # 0-100 only: the strip above 100 holds the labels, the line stays on the chart
        fig.add_shape(type="line", x0=i + 1, x1=i + 1, y0=0, y1=100,
                      line=dict(color=CARD, width=2, dash="dot"))  # white on both charts
        if i + 1 - last_x < 0.08 * len(x):  # too close to the previous label: line only, no text
            continue
        last_x = i + 1
        fig.add_annotation(
            x=i + 1, y=101, text=f"<b>→ {cls}</b>", showarrow=False, yanchor="bottom",
            xanchor="left", font=dict(size=12, color=colors[cls]),
        )
    fig.update_layout(
        height=height,
        margin=dict(l=64, r=20, t=44, b=70),
        plot_bgcolor=CARD,
        paper_bgcolor=CARD,
        font=FONT,
        hovermode="x unified",
        showlegend=not icons,
        hoverlabel=HOVER,
        legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center", yanchor="top", traceorder="normal"),
        xaxis=dict(title=dict(text="words read", standoff=6), range=[1, max(len(x), 2)], gridcolor=GRID),
        yaxis=dict(
            title=dict(text="probability (%)", standoff=12),
            range=[0, 110],
            tickvals=[0, 25, 50, 75, 100],
            gridcolor=GRID,
        ),
    )
    return fig
