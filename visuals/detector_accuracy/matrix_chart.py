"""The confusion matrix as tinted squares, and the marker that shows where the scanned text falls."""

import plotly.graph_objects as go

from calculations.accuracy import LABEL_NAME, VIEWS, is_correct
from visuals.q1_ai_or_human.colours import LABEL_COLOR
from visuals.q2_writing_task.colours import TASK_COLOR
from visuals.q3_which_model.colours import MODEL_COLORS
from visuals.shared.colours import CARD, INK, PAGE, WARM_INK, WARM_LINE
from visuals.shared.helpers import blend

MATRIX_FONT = dict(family="Source Sans Pro, Source Sans 3, sans-serif", size=14, color=WARM_INK)
CELL_FONT = "Source Sans Pro, Segoe UI, sans-serif"


def _dark(hex_color):
    """True when white text reads better than ink on this fill (relative luminance below ~0.35)."""
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.35


def confusion_figure(counts, rows, cols, view, height):
    """Confusion matrix as tinted squares: rows = truth, columns = answer. Each cell is tinted in its row's colour by
    its share of the row (a strong diagonal = a good detector) and shows that share with the number of texts."""
    big = view == VIEWS[0]
    colors = [LABEL_COLOR[r] for r in rows] if big else [
        (TASK_COLOR if view == VIEWS[1] else MODEL_COLORS)[r] for r in rows]
    row_names = [LABEL_NAME[r] for r in rows] if big else rows
    col_names = ["Called human", "Called AI"] if big else cols
    fig = go.Figure()
    hx, hy, ht = [], [], []
    for r in range(len(rows)):
        n_row = int(counts[r].sum())
        for c in range(len(cols)):
            n = int(counts[r, c])
            share = n / n_row if n_row else 0.0
            fill = blend(colors[r], CARD, 0.1 + 0.9 * share)
            fig.add_shape(type="rect", x0=c - 0.47, x1=c + 0.47, y0=r - 0.46, y1=r + 0.46, fillcolor=fill,
                          line=dict(color=WARM_LINE if share < 0.5 else fill, width=1), layer="below")
            pct = f"{share:.0%}" if n else "–"
            fig.add_annotation(x=c, y=r, showarrow=False, align="center",
                               text=f"<b>{pct}</b><br><span style='font-size:{13 if big else 9}px;font-weight:600'>"
                                    f"{n:,}</span>",
                               font=dict(size=24 if big else 12.5, color="white" if _dark(fill) else WARM_INK,
                                         family=CELL_FONT))
            hx.append(c)
            hy.append(r)
            ht.append(f"really <b>{row_names[r]}</b> · answer <b>{col_names[c]}</b><br>{n:,} of {n_row:,} "
                      f"({share:.1%})<br>{'correct' if is_correct(view, r, c) else 'wrong'}")
    # invisible squares carry the hover text
    fig.add_scatter(x=hx, y=hy, mode="markers", marker=dict(size=50 if big else 22, symbol="square", opacity=0),
                    hovertext=ht, hoverinfo="text")
    fig.update_layout(height=height, font=MATRIX_FONT, paper_bgcolor=PAGE, plot_bgcolor=PAGE, showlegend=False,
                      margin=dict(l=92 if big else 66, r=4, t=4, b=4), hoverlabel=dict(font=MATRIX_FONT, bgcolor=CARD))
    tick = dict(showgrid=False, gridcolor=WARM_LINE, zeroline=False, linecolor=WARM_LINE, automargin=True,
                showline=False, tickfont=dict(family=CELL_FONT))
    fig.update_xaxes(**tick, tickvals=list(range(len(cols))), ticktext=col_names, side="top", tickangle=0,
                     range=[-0.55, len(cols) - 0.45], tickfont_size=9 if view == VIEWS[2] else 10.5)
    fig.update_yaxes(**tick, tickvals=list(range(len(rows))), ticktext=[f"<b>{n}</b>" for n in row_names],
                     range=[len(rows) - 0.45, -0.55], tickfont_size=10.5, ticksuffix=" ")
    return fig


def _rounded(x0, x1, y0, y1, r=0.09):
    """SVG path of a rounded rectangle in data coordinates (plotly rect shapes have square corners)."""
    return (f"M{x0 + r},{y0} L{x1 - r},{y0} Q{x1},{y0} {x1},{y0 + r} L{x1},{y1 - r} Q{x1},{y1} {x1 - r},{y1} "
            f"L{x0 + r},{y1} Q{x0},{y1} {x0},{y1 - r} L{x0},{y0 + r} Q{x0},{y0} {x0 + r},{y0} Z")


def mark_matrix(fig, col, row, n_rows, n_cols):
    """Focus on the scanned text: the other columns fade back, a rounded ring sits on the text's own cell (true row x
    predicted column) when the truth is known, and in the 2-column view a "● you" tag marks it (not colour alone)."""
    for c in range(n_cols):
        if c != col:
            fig.add_shape(type="rect", x0=c - 0.5, x1=c + 0.5, y0=-0.55, y1=n_rows - 0.45, layer="above",
                          line_width=0, fillcolor=PAGE, opacity=0.62)
    for a in fig.layout.annotations:
        if round(a.x) != col:
            a.opacity = 0.45
    if row is not None:
        fig.add_shape(type="path", path=_rounded(col - 0.47, col + 0.47, row - 0.46, row + 0.46, 0.05), layer="above",
                      line=dict(color=INK, width=2.5), fillcolor="rgba(0,0,0,0)")
    if n_cols <= 3:  # in the 4x4 / 6x6 views the cells are too small for the tag
        fig.add_annotation(x=col + 0.45, y=row - 0.44 if row is not None else -0.47, xanchor="right", yanchor="top",
                           text="● you", showarrow=False, font=dict(size=9.5, color="white"),
                           bgcolor=INK, borderpad=1.5, opacity=1)
    return fig
