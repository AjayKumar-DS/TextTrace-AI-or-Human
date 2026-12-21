"""Stacked area chart of the answer after every word. Used for human vs AI and for the six models."""

import numpy as np
import plotly.graph_objects as go

from models.reading_path import ReadingPath, fragment, turning_points
from visuals.shared.colours import CARD, FONT, GRID, HOVER, INK, blend, luminance, readable


def stream_figure(path: ReadingPath, colors: dict, soft=False):
    """colors: class -> colour, bottom to top. soft: pale bands, for a chart with only two."""
    n = len(path.words)
    x = np.arange(1, n + 1)
    fig = go.Figure()
    # invisible line: it only adds the words just read to the hover box
    fig.add_scatter(x=x, y=np.full(n, 100), mode="lines", line_width=0,
                    customdata=[fragment(path.words, i) for i in range(n)],
                    hovertemplate="<b>after word %{x}</b><br><i>%{customdata}</i><extra></extra>")
    top = list(colors)[-1]
    for (name, color), share in zip(colors.items(), path.ordered(colors).T):
        edge = 0 if name == top else 2.5 if soft else 1  # the top edge is always 100%, so it needs no line
        fig.add_scatter(x=x, y=100 * share, name=name, stackgroup="one", mode="lines",
                        line=dict(width=edge, color=color if soft else CARD),
                        fillcolor=blend(color, CARD, 0.22 if soft else 0.82),
                        hovertemplate=f"<span style='color:{color}'>■</span> {name}  <b>%{{y:.0f}}%</b><extra></extra>")
    if len(path.spans) > 1:
        _mark_parts(fig, path.spans)
    _mark_turning_points(fig, path, colors)
    _name_bands(fig, path, colors, soft)
    fig.update_layout(
        margin=dict(l=40, r=18, t=6, b=30), plot_bgcolor=CARD, paper_bgcolor=CARD, font=FONT, showlegend=False,
        hovermode="x unified", hoverlabel=HOVER,
        xaxis=dict(title=dict(text="words read", standoff=2), range=[1, max(n, 2)], showgrid=False),
        yaxis=dict(title=dict(text="%", standoff=4), range=[0, 110], tickvals=[0, 25, 50, 75, 100], gridcolor=GRID))
    return fig


def _mark_parts(fig, spans):
    """Long texts: show where each 150-word part starts."""
    for k, (start, end) in enumerate(spans):
        if k:
            fig.add_shape(type="line", x0=start + 0.5, x1=start + 0.5, y0=0, y1=100, opacity=0.45,
                          line=dict(color=INK, width=1.5, dash="dash"))
        if k % 2:
            fig.add_shape(type="rect", x0=start + 0.5, x1=end + 0.5, y0=0, y1=100, fillcolor=INK, opacity=0.07,
                          line_width=0)
        if end - start < 0.1 * spans[-1][1]:
            continue  # too short for its label
        fig.add_annotation(x=start + 1, y=2, text=f"part {k + 1}", showarrow=False, xanchor="left", yanchor="bottom",
                           font=dict(size=12, color="white"), bgcolor="rgba(23,32,51,.72)", borderpad=2)


def _name_bands(fig, path, colors, soft):
    """Write each band's name at its end, so the chart can be read without telling the colours apart."""
    final = path.ordered(colors)[-1]
    bottom = 0
    for (name, color), share in zip(colors.items(), final):
        if share >= 0.1:  # smaller bands have no room; the legend still names them
            fill = blend(color, CARD, 0.22 if soft else 0.82)
            fig.add_annotation(x=len(path.words), y=100 * (bottom + share / 2), text=f"<b>{name}</b>",
                               showarrow=False, xanchor="right", xshift=-4,
                               font=dict(size=12, color="white" if luminance(fill) < 0.3 else INK))
        bottom += share


def _mark_turning_points(fig, path, colors):
    """A dotted line where a new class takes the lead, and its name if there is room."""
    free = 0  # where the last name ends
    for i, name in turning_points(path)[:7]:
        x = i + 1
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=100, line=dict(color=CARD, width=2, dash="dot"))
        if x >= free:
            free = x + (0.05 + 0.03 * len(name)) * len(path.words)  # roughly how wide the name is
            fig.add_annotation(x=x, y=101, text=f"<b>→ {name}</b>", showarrow=False, xanchor="left", yanchor="bottom",
                               font=dict(size=12, color=readable(colors[name])))
