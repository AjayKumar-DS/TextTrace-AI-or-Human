"""Reusable chart builders (Plotly) used by the app."""
from __future__ import annotations

import plotly.graph_objects as go


def confidence_gauge(confidence: float, title: str = "Confidence") -> go.Figure:
    """Gauge chart for a 0-1 confidence value."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            title={"text": title},
            number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}},
        )
    )
    return fig
