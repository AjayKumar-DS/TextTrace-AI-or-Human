"""The confusion matrix as coloured squares."""

import plotly.graph_objects as go

from visuals.q1_ai_or_human.colours import LABEL_COLOR
from visuals.q2_writing_task.colours import TASK_COLOR
from visuals.q3_which_model.colours import MODEL_COLORS
from visuals.shared.colours import CARD, INK, LINE, blend, luminance

ROW_COLOR = {**LABEL_COLOR, **TASK_COLOR, **MODEL_COLORS}
NAMES = {"human": "Human", "ai_modified": "AI-modified", "ai_generated": "AI-generated"}
FONT = dict(family="Source Sans, Segoe UI, sans-serif", size=14, color=INK)


def confusion_figure(counts, correct, rows, cols, kind):
    """Rows = true answer, columns = the detector's answer. The stronger the colour, the larger the share of
    the row. `kind` (verdict, task or model) links the columns to the other views."""
    big, small = len(cols) == 2, len(cols) == 6  # 2 columns: larger text; 6 columns: counts only on hover
    row_names = [NAMES.get(r, r) for r in rows]
    col_names = ["Called human", "Called AI"] if big else cols
    cells = [(r, c) for r in range(len(rows)) for c in range(len(cols))]
    fig, hover = go.Figure(), []
    for r, c in cells:
        n, n_row = counts[r, c], counts[r].sum()
        share = n / max(n_row, 1)
        fill = blend(ROW_COLOR[rows[r]], CARD, 0.1 + 0.9 * share)
        fig.add_shape(type="rect", x0=c - 0.47, x1=c + 0.47, y0=r - 0.46, y1=r + 0.46, fillcolor=fill, layer="below",
                      line=dict(color=LINE if share < 0.5 else fill, width=1))
        label = f"<b>{share:.0%}</b>" if n else "<b>–</b>"
        if not small:
            label += f"<br><span style='font-size:{13 if big else 12}px'>{n:,}</span>"
        fig.add_annotation(x=c, y=r, showarrow=False, text=label,
                           font=dict(size=20 if big else 12.5, color="white" if luminance(fill) < 0.18 else INK))
        hover.append(f"really <b>{row_names[r]}</b> · answer <b>{col_names[c]}</b><br>{n:,} of {n_row:,} ({share:.1%})"
                     f"<br>{'correct' if correct[r, c] else 'wrong'}")
    # invisible squares, only for the hover text
    fig.add_scatter(x=[c for _, c in cells], y=[r for r, _ in cells], mode="markers", hovertext=hover, hoverinfo="text",
                    customdata=[f"{kind}:{cols[c]}" for _, c in cells],
                    marker=dict(size=50 if big else 22, symbol="square", opacity=0))
    fig.update_layout(font=FONT, paper_bgcolor=CARD, plot_bgcolor=CARD,
                      margin=dict(l=92 if big else 66, r=30 if small else 4, t=4, b=4), hoverlabel=dict(font=FONT, bgcolor=CARD))
    axis = dict(showgrid=False, zeroline=False, automargin=True)
    fig.update_xaxes(**axis, tickvals=list(range(len(cols))), ticktext=col_names, side="top",
                     ticklabeloverflow="allow", tickangle=-35 if small else 0, range=[-0.55, len(cols) - 0.45], tickfont_size=12)
    fig.update_yaxes(**axis, tickvals=list(range(len(rows))), ticktext=[f"<b>{n}</b>" for n in row_names],
                     range=[len(rows) - 0.45, -0.55], tickfont_size=12, ticksuffix=" ")
    return fig


def mark_text(fig, col, row, n_rows, n_cols):
    """Show where your text is: fade the other columns, and ring its cell if the true answer is known."""
    for c in set(range(n_cols)) - {col}:
        fig.add_shape(type="rect", x0=c - 0.5, x1=c + 0.5, y0=-0.55, y1=n_rows - 0.45, layer="above", line_width=0,
                      fillcolor=CARD, opacity=0.62)
        fig.update_annotations(selector=dict(x=c), font_color=INK, opacity=0.85)
    if row is not None:
        fig.add_shape(type="path", path=_rounded_cell(col, row), layer="above", line=dict(color=INK, width=2.5))
    if n_cols == 2:  # the other matrices have no room for the tag
        fig.add_annotation(x=col + 0.47, y=-0.47 if row is None else row - 0.44, xanchor="right", yanchor="top",
                           text="you", showarrow=False, font=dict(size=12, color="white"), bgcolor=INK, borderpad=1.5)


def _rounded_cell(col, row, r=0.05):
    """A rounded square around one cell; plotly only draws sharp corners."""
    x0, x1, y0, y1 = col - 0.47, col + 0.47, row - 0.46, row + 0.46
    return (f"M{x0 + r},{y0} L{x1 - r},{y0} Q{x1},{y0} {x1},{y0 + r} L{x1},{y1 - r} Q{x1},{y1} {x1 - r},{y1} "
            f"L{x0 + r},{y1} Q{x0},{y1} {x0},{y1 - r} L{x0},{y0 + r} Q{x0},{y0} {x0 + r},{y0} Z")
