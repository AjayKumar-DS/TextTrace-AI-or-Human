"""Question 3 chart: the six models' answers after every word read, as a stacked stream."""

from models.reading_path import ReadingPath
from visuals.q3_which_model.colours import MODEL_COLORS, MODEL_ICONS, MODEL_ORDER
from visuals.shared.layout import Q3_H, compact
from visuals.shared.stream_chart import stream_figure


def model_stream_figure(q3: ReadingPath):
    fig = compact(stream_figure(q3, MODEL_ORDER, MODEL_COLORS, icons=MODEL_ICONS), Q3_H)
    fig.update_layout(margin=dict(l=40, r=6, t=16, b=30), xaxis_title_standoff=2, yaxis_title_text="%")
    return fig
