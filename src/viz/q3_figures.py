"""
Q3 figures for one new text. Both take a ReadingPath, so they work for any detector.

- hexagon_figure: the six models sit on the corners; the text's position is the probability-weighted
  average of the corners. The line is the path the answer takes while the text is read (Play animates it).
- stream_figure: the six probabilities, stacked to 100 %, after every word that was read.
"""

import numpy as np
import plotly.graph_objects as go

from src.ml.reading_path import ReadingPath, fragment, turning_points

COLORS = {
    "claude": "#D97757",
    "deepseek": "#4D6BFE",
    "gemini": "#8E75B2",
    "gpt_4o": "#10A37F",
    "llama": "#F2B705",
    "qwen": "#E03E8C",
}
ORDER = ["claude", "deepseek", "gemini", "gpt_4o", "llama", "qwen"]
FONT = dict(family="Source Sans Pro, sans-serif", color="#253544")


def _ordered(path: ReadingPath) -> np.ndarray:
    """Probabilities in ORDER, whatever order the detector uses."""
    return path.proba[:, [path.classes.index(c) for c in ORDER]]


def _hover(path: ReadingPath, P: np.ndarray) -> list[str]:
    lead = P.argmax(1)
    return [
        f"<b>after word {i + 1}</b><br>{fragment(path.words, i)}<br>"
        f"leading: <b>{ORDER[lead[i]]}</b> {P[i, lead[i]]:.0%}"
        for i in range(len(P))
    ]


def hexagon_figure(path: ReadingPath, max_frames: int = 60) -> go.Figure:
    P = _ordered(path)
    angle = np.pi / 2 - np.arange(6) * np.pi / 3  # first model on top, then clockwise
    V = np.c_[np.cos(angle), np.sin(angle)]
    xy = P @ V
    lead = P.argmax(1)
    hover = _hover(path, P)
    final = ORDER[lead[-1]]

    fig = go.Figure()
    ring = np.r_[V, V[:1]]
    fig.add_trace(
        go.Scatter(
            x=ring[:, 0],
            y=ring[:, 1],
            mode="lines",
            fill="toself",
            fillcolor="#f4f7fa",
            line=dict(color="#d5dde4", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for (x, y), c in zip(V, ORDER):
        fig.add_trace(
            go.Scatter(
                x=[0, x],
                y=[0, y],
                mode="lines",
                line=dict(color="#e1e7ec", dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                text=[f"<b>{c}</b>"],
                textposition="top center"
                if y > 0.1
                else "bottom center"
                if y < -0.1
                else ("middle right" if x > 0 else "middle left"),
                marker=dict(
                    size=26, color=COLORS[c], line=dict(color="white", width=3)
                ),
                textfont=dict(size=14, color=COLORS[c]),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # traces that the animation redraws: path line, path dots, current position
    def moving(k):
        return [
            go.Scatter(
                x=xy[:k, 0],
                y=xy[:k, 1],
                mode="lines",
                line=dict(color="#9aa8b4", width=2),
                hoverinfo="skip",
                showlegend=False,
            ),
            go.Scatter(
                x=xy[:k, 0],
                y=xy[:k, 1],
                mode="markers",
                text=hover[:k],
                hoverinfo="text",
                marker=dict(
                    size=8,
                    color=[COLORS[ORDER[j]] for j in lead[:k]],
                    line=dict(color="white", width=1),
                ),
                showlegend=False,
            ),
            go.Scatter(
                x=[xy[k - 1, 0]],
                y=[xy[k - 1, 1]],
                mode="markers",
                text=[hover[k - 1]],
                hoverinfo="text",
                marker=dict(
                    size=22,
                    symbol="star",
                    color=COLORS[ORDER[lead[k - 1]]],
                    line=dict(color="#253544", width=1.5),
                ),
                showlegend=False,
            ),
        ]

    n = len(xy)
    first_moving = len(fig.data)
    for t in moving(n):
        fig.add_trace(t)
    steps = sorted(set(np.linspace(1, n, min(max_frames, n)).round().astype(int)))
    fig.frames = [
        go.Frame(
            data=moving(k),
            traces=list(range(first_moving, first_moving + 3)),
            name=str(k),
        )
        for k in steps
    ]

    fig.add_annotation(
        x=xy[0, 0],
        y=xy[0, 1],
        text="start",
        showarrow=True,
        arrowhead=0,
        ax=-30,
        ay=-25,
        font=dict(size=11, color="#5c6f7a"),
    )
    fig.update_layout(
        height=470,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        xaxis=dict(visible=False, range=[-1.35, 1.35]),
        yaxis=dict(visible=False, range=[-1.3, 1.3], scaleanchor="x"),
        hoverlabel=dict(bgcolor="white", font_size=13),
        updatemenus=[
            dict(
                type="buttons",
                x=0.0,
                y=0.02,
                xanchor="left",
                yanchor="bottom",
                showactive=False,
                buttons=[
                    dict(
                        label="▶ Play reading",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=80, redraw=False),
                                transition=dict(duration=0),
                                fromcurrent=False,
                                mode="immediate",
                            ),
                        ],
                    )
                ],
            )
        ],
    )
    fig.add_annotation(
        x=1.0,
        y=0.02,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        text=f"final: <span style='color:{COLORS[final]}'><b>{final}</b></span> "
        f"{P[-1, lead[-1]]:.0%}",
        font=dict(size=14),
    )
    return fig


def stream_figure(path: ReadingPath) -> go.Figure:
    P = _ordered(path)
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
            hovertemplate="<b>after word %{x}</b><br>%{customdata}<extra></extra>",
        )
    )
    for j, c in enumerate(ORDER):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=100 * P[:, j],
                name=c,
                stackgroup="one",
                mode="lines",
                line=dict(width=0.5, color=COLORS[c]),
                fillcolor=COLORS[c],
                hovertemplate=f"{c}: %{{y:.0f}}%<extra></extra>",
            )
        )
    for i, model in turning_points(path)[1:8]:
        fig.add_vline(x=i + 1, line=dict(color="white", width=2, dash="dot"))
        fig.add_annotation(
            x=i + 1,
            y=104,
            text=f"→ {model}",
            showarrow=False,
            yanchor="bottom",
            font=dict(size=12, color=COLORS[model]),
        )
    fig.update_layout(
        height=470,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=FONT,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_size=13),
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
        xaxis=dict(title="words read", range=[1, max(len(x), 2)], gridcolor="#eef2f5"),
        yaxis=dict(
            title="probability (%)",
            range=[0, 112],
            tickvals=[0, 25, 50, 75, 100],
            gridcolor="#eef2f5",
        ),
    )
    return fig
