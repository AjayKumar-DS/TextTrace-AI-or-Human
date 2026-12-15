"""Question 3 chart: the answer after every word read, as a path across a hexagon with the six models in the corners."""

import numpy as np
import plotly.graph_objects as go

from models.reading_path import ReadingPath, fragment
from visuals.q3_which_model.colours import MODEL_COLORS, MODEL_ICONS, MODEL_ORDER
from visuals.shared.colours import CARD, FILL, FONT, HOVER, WARM_INK
from visuals.shared.helpers import ordered
from visuals.shared.layout import Q3_H, compact


def _hover(path: ReadingPath, P: np.ndarray, order: list[str], colors: dict) -> list[str]:
    """Hover label: words read so far, then the top 3 classes with coloured squares and bold percentages."""
    out = []
    for i in range(len(P)):
        top = np.argsort(-P[i])[:3]
        rows = "<br>".join(
            f"<span style='color:{colors[order[j]]}'>■</span> {order[j]}  <b>{P[i, j]:.0%}</b>"
            for j in top
        )
        out.append(f"<b>after word {i + 1}</b><br><i>{fragment(path.words, i)}</i><br>{rows}")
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
    P = ordered(path, order)
    n_class = len(order)
    angle = (
        np.pi / 2 - np.arange(n_class) * 2 * np.pi / n_class
    )  # first class on top, then clockwise
    V = np.c_[np.cos(angle), np.sin(angle)]
    xy = P @ V
    lead = P.argmax(1)
    hover = _hover(path, P, order, colors)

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
                customdata=list(range(1, k + 1)),  # word numbers, so hovering a dot marks the word in the text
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
                customdata=[k],
                hoverinfo="text",
                marker=dict(
                    size=22,
                    symbol="star",
                    color=colors[order[lead[k - 1]]],
                    line=dict(color=WARM_INK, width=1.5),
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
    return fig


def hexagon_figure(q3: ReadingPath) -> go.Figure:
    """The hexagon as the page shows it: compact, grey hexagon, room for the corner labels, small play button."""
    fig = compact(polygon_figure(q3, MODEL_ORDER, MODEL_COLORS, icons=MODEL_ICONS), Q3_H)
    fig.update_traces(selector=dict(fill="toself"), fillcolor="#F4F5F7", line_color="#D5D9DE")
    fig.update_yaxes(range=[-1.62, 1.55])  # room for the top and bottom corner labels
    fig.update_layout(updatemenus=[dict(fig.layout.updatemenus[0].to_plotly_json(), font=dict(size=9.5),
                                        pad=dict(t=0, l=0))])
    return fig
