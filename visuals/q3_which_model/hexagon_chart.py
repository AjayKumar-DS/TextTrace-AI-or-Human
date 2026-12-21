"""The answer after every word as a path in a hexagon, with one model in each corner."""

from functools import lru_cache

import numpy as np
import plotly.graph_objects as go

from models.reading_path import fragment
from visuals.q3_which_model.colours import MODEL_COLORS, MODEL_ICONS
from visuals.shared.colours import CARD, FONT, HOVER, INK, readable

MODELS, COLORS = list(MODEL_COLORS), list(MODEL_COLORS.values())
ANGLES = np.pi / 2 - np.arange(6) * np.pi / 3  # first model on top, then clockwise
CORNERS = np.c_[np.cos(ANGLES), np.sin(ANGLES)]
LABEL_SIDE = ["top center" if y > 0.3 else "bottom center" for _, y in CORNERS]
MAX_FRAMES = 60


@lru_cache(maxsize=8)
def hexagon_figure(q3):
    P = q3.ordered(MODELS)
    n, path = len(P), P @ CORNERS  # likely models pull the dot to their corner
    lead = [COLORS[j] for j in P.argmax(1)]
    hover = [_hover(q3.words, i, p) for i, p in enumerate(P)]

    # the hexagon with a logo in each corner
    fig = go.Figure()
    fig.add_scatter(x=np.r_[CORNERS[:, 0], 0], y=np.r_[CORNERS[:, 1], 1], mode="lines", fill="toself",
                    fillcolor="#F8FAFC", line=dict(color="#D8DEE7", width=1.5), hoverinfo="skip")
    for (x, y), model, side, share in zip(CORNERS, MODELS, LABEL_SIDE, P[-1]):
        fig.add_scatter(x=[0, x], y=[0, y], mode="lines", line=dict(color="#D8DEE7", dash="dot"), hoverinfo="skip")
        fig.add_scatter(x=[x], y=[y], mode="markers+text", text=f"<b>{model}</b>", textposition=side,
                        customdata=[f"model:{model}"], hoverinfo="text",
                        hovertext=f"<b>{model}</b> {share:.0%}<br>{q3.lead_note(model)}",
                        marker=dict(size=26, opacity=0), textfont=dict(size=14, color=readable(MODEL_COLORS[model])))
        fig.add_layout_image(source=MODEL_ICONS[model], xref="x", yref="y", x=x, y=y, sizex=0.17, sizey=0.17,
                             xanchor="center", yanchor="middle", layer="above")

    # the reading path: line, dots and a star at the end; customdata links them to the other views
    fig.add_scatter(x=path[:, 0], y=path[:, 1], mode="lines", line=dict(color="#9aa8b4", width=2), hoverinfo="skip")
    fig.add_scatter(x=path[:, 0], y=path[:, 1], mode="markers", text=hover, customdata=list(range(1, n + 1)),
                    hoverinfo="text", marker=dict(size=8, color=lead, line=dict(color="rgba(23,32,51,.45)", width=0.8)))  # outline for light colours
    fig.add_scatter(x=path[-1:, 0], y=path[-1:, 1], mode="markers", text=hover[-1:], customdata=[n], hoverinfo="text",
                    marker=dict(size=22, symbol="star", color=lead[-1], line=dict(color=INK, width=1.5)))

    # Play: draw the line, dots and star again step by step
    steps = np.unique(np.linspace(1, n, min(MAX_FRAMES, n)).round().astype(int))
    line, dots, star = range(len(fig.data) - 3, len(fig.data))
    fig.frames = [go.Frame(name=str(k), traces=[line, dots, star], data=[
        dict(type="scatter", x=path[:k, 0], y=path[:k, 1]),
        dict(type="scatter", x=path[:k, 0], y=path[:k, 1]),
        dict(type="scatter", x=path[k - 1 : k, 0], y=path[k - 1 : k, 1], marker_color=lead[k - 1]),
    ]) for k in steps.tolist()]
    play = dict(label="▶ Play reading", method="animate", args=[None, dict(
        frame=dict(duration=80, redraw=False), transition=dict(duration=0), mode="immediate")])

    x, y = path[0]
    off_centre = np.hypot(x, y) > 0.15  # then the label goes on the inner side
    fig.add_annotation(x=x, y=y, text="start", arrowhead=0, arrowcolor="#9aa8b4", bgcolor=CARD,
                       ax=-60 * x if off_centre else -30, ay=60 * y if off_centre else -25,
                       font=dict(size=12, color="#4c5d67"))
    # constrain + scaleanchor: the hexagon is never stretched
    fig.update_layout(
        margin=dict(l=8, r=8, t=8, b=8), plot_bgcolor=CARD, paper_bgcolor=CARD, font=FONT, hoverlabel=HOVER,
        showlegend=False, xaxis=dict(visible=False, range=[-1.4, 1.4], constrain="domain"),
        yaxis=dict(visible=False, range=[-1.62, 1.55], constrain="domain", scaleanchor="x"),
        updatemenus=[dict(type="buttons", buttons=[play], showactive=False, font_size=12, pad=dict(t=0, l=0),
                          x=0, y=0.02, xanchor="left", yanchor="bottom")])
    return fig


def _hover(words, i, p):
    """Hover text: the words just read and the top 3 models."""
    top = "<br>".join(f"<span style='color:{COLORS[j]}'>■</span> {MODELS[j]}  <b>{p[j]:.0%}</b>"
                      for j in np.argsort(-p)[:3])
    return f"<b>after word {i + 1}</b><br><i>{fragment(words, i)}</i><br>{top}"
