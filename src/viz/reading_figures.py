"""
Figures for one new text. They only need a ReadingPath (classes + probabilities after every word), so they work
for any detector, today's and future ones.

- polygon_figure: the classes sit on the corners of a polygon (6 models for Q3, 5 writing classes for Q2); the
  text's position is the probability-weighted average of the corners. The line is the path the answer takes while
  the text is read (Play animates it).
- stream_figure: the class probabilities, stacked to 100 %, after every word that was read (used for Q1 and Q3).
"""

import base64
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from src.ml.reading_path import ReadingPath, fragment, stable_turning_points

# Question 3: the six AI models
MODEL_ORDER = ["claude", "deepseek", "gemini", "gpt_4o", "llama", "qwen"]
MODEL_COLORS = {
    "claude": "#D97757",
    "deepseek": "#4D6BFE",
    "gemini": "#8E75B2",
    "gpt_4o": "#10A37F",
    "llama": "#F2B705",
    "qwen": "#E03E8C",
}
# Logos for the six models (lobe-icons, MIT; see assets/model_icons/SOURCE.txt), as data URIs for <img> and plotly
_ICON_DIR = Path(__file__).resolve().parents[2] / "assets" / "model_icons"
MODEL_ICONS = {
    m: "data:image/svg+xml;base64," + base64.b64encode((_ICON_DIR / f"{m}.svg").read_bytes()).decode()
    for m in MODEL_ORDER
}
# Question 2: human plus the four AI writing tasks, ordered from no AI to all AI around the pentagon
TASK_ORDER = ["human", "polish", "rewrite", "generate", "scratch"]
TASK_COLORS = {
    "human": "#2f9e77",
    "polish": "#4f8fd8",
    "rewrite": "#d9922e",
    "generate": "#7c5cc4",
    "scratch": "#e0675a",
}
# Question 1
HUMAN_AI_COLORS = {"human": "#2F6CA8", "AI": "#A9501B"}  # blue / orange, same as the corpus views

# beige palette shared with app.py
CARD = "#FBF8F2"  # figure background (same as the cards around it)
FILL = "#F2ECE1"  # polygon inside
GRID = "#E7DFD1"
INK = "#2F2A23"
FONT = dict(family="Source Sans Pro, sans-serif", color=INK)
HOVER = dict(
    bgcolor=CARD,
    bordercolor="#d9cfbe",
    font=dict(color=INK, size=13),
    align="left",
)


def _blend(color: str, base: str, t: float) -> str:
    """`color` mixed `t` of the way from `base` (0 = base, 1 = color), as a solid hex."""
    rgb = [round(int(base[i : i + 2], 16) * (1 - t) + int(color[i : i + 2], 16) * t) for i in (1, 3, 5)]
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _ordered(path: ReadingPath, order: list[str]) -> np.ndarray:
    """Probabilities in `order`, whatever order the detector uses."""
    return path.proba[:, [path.classes.index(c) for c in order]]


def _hover(
    path: ReadingPath, P: np.ndarray, order: list[str], colors: dict
) -> list[str]:
    """Hover label: words read so far, then the top 3 classes with coloured squares and bold percentages."""
    out = []
    for i in range(len(P)):
        top = np.argsort(-P[i])[:3]
        rows = "<br>".join(
            f"<span style='color:{colors[order[j]]}'>■</span> {order[j]}  <b>{P[i, j]:.0%}</b>"
            for j in top
        )
        out.append(
            f"<b>after word {i + 1}</b><br><i>{fragment(path.words, i)}</i><br>{rows}"
        )
    return out


def _label_position(x: float, y: float) -> str:
    if y > 0.3:
        return "top center"
    if y < -0.3:
        return "bottom center"
    return "middle right" if x > 0 else "middle left"


def polygon_figure(
    path: ReadingPath,
    order: list[str],
    colors: dict,
    height: int = 470,
    max_frames: int = 60,
    icons: dict | None = None,
) -> go.Figure:
    """`icons` (class -> image URI): each corner shows the class logo in place of the coloured dot; the name stays."""
    P = _ordered(path, order)
    n_class = len(order)
    angle = (
        np.pi / 2 - np.arange(n_class) * 2 * np.pi / n_class
    )  # first class on top, then clockwise
    V = np.c_[np.cos(angle), np.sin(angle)]
    xy = P @ V
    lead = P.argmax(1)
    hover = _hover(path, P, order, colors)
    final = order[lead[-1]]

    fig = go.Figure()
    ring = np.r_[V, V[:1]]
    fig.add_trace(
        go.Scatter(
            x=ring[:, 0],
            y=ring[:, 1],
            mode="lines",
            fill="toself",
            fillcolor=FILL,
            line=dict(color="#d6cfc2", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for (x, y), c in zip(V, order):
        fig.add_trace(
            go.Scatter(
                x=[0, x],
                y=[0, y],
                mode="lines",
                line=dict(color="#e2dbcf", dash="dot"),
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
                textposition=_label_position(x, y),
                marker=dict(
                    size=26, color=CARD if icons else colors[c], line=dict(color=CARD, width=3),
                    opacity=0 if icons else 1,
                ),
                textfont=dict(size=14, color=colors[c]),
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
                    color=[colors[order[j]] for j in lead[:k]],
                    line=dict(color=CARD, width=1),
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
                    color=colors[order[lead[k - 1]]],
                    line=dict(color=INK, width=1.5),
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

    x0, y0 = xy[0]
    away = (x0 * x0 + y0 * y0) ** 0.5 > 0.15  # start near a corner: put the label on the centre side
    fig.add_annotation(
        x=x0, y=y0, text="start", showarrow=True, arrowhead=0, arrowcolor="#9aa8b4",
        ax=-60 * x0 if away else -30, ay=60 * y0 if away else -25,
        font=dict(size=11, color="#5c6f7a"), bgcolor=CARD,
    )
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=24, b=20),
        plot_bgcolor=CARD,
        paper_bgcolor=CARD,
        font=FONT,
        hoverlabel=HOVER,
        xaxis=dict(visible=False, range=[-1.4, 1.4]),
        yaxis=dict(visible=False, range=[-1.3, 1.3], scaleanchor="x"),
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
    if icons:
        # the logo sits on the corner, where the coloured dot was; the name stays beside it
        for (x, y), c in zip(V, order):
            fig.add_layout_image(
                source=icons[c], xref="x", yref="y", x=x, y=y, sizex=0.17, sizey=0.17,
                xanchor="center", yanchor="middle", layer="above",
            )
    label = f"final  <span style='color:{colors[final]}'><b>{final.upper()}  {P[-1, lead[-1]]:.0%}</b></span>"
    fig.add_annotation(
        x=1.0,
        y=0.02,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        text=label,
        font=dict(size=18),
    )
    return fig


def stream_figure(
    path: ReadingPath, order: list[str], colors: dict, height: int = 470, icons: dict | None = None,
    soft: bool = False,
) -> go.Figure:
    """`icons` (class -> image URI): the plotly legend is hidden because the app draws one with logos under the
    chart. `soft`: pale fills with a full-colour edge line, for two-class charts where solid blocks would dominate."""
    P = _ordered(path, order)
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
                fillcolor=_blend(colors[c], CARD, 0.35) if soft else colors[c],
                hovertemplate=f"<span style='color:{colors[c]}'>■</span> {c}  <b>%{{y:.0f}}%</b><extra></extra>",
            )
        )
    # long texts: shade every other 150-word part and label it
    if path.spans and len(path.spans) > 1:
        for k, (a, b) in enumerate(path.spans):
            if k:
                fig.add_shape(
                    type="line", x0=a + 0.5, x1=a + 0.5, y0=0, y1=100, line=dict(color=INK, width=1.5, dash="dash"),
                    opacity=0.45,
                )
            if k % 2:
                fig.add_vrect(
                    x0=a + 0.5, x1=b + 0.5, y0=0, y1=100, yref="y", fillcolor=INK, opacity=0.07, line_width=0,
                    layer="above",
                )
            fig.add_annotation(
                x=a + 1, y=2, text=f"part {k + 1}", showarrow=False, xanchor="left", yanchor="bottom",
                font=dict(size=11, color="white"), bgcolor="rgba(47,42,35,.45)", borderpad=2,
            )
    sub = ReadingPath(path.detector, order, path.words, P)
    last_x = -1e9
    for i, cls in stable_turning_points(sub)[1:8]:
        fig.add_vline(x=i + 1, line=dict(color=INK if soft else CARD, width=1.5 if soft else 2, dash="dot"))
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
