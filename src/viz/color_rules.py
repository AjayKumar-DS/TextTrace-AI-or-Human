"""Colour rules for showing AI vs Human text in the app."""
from __future__ import annotations

AI_COLOR = "#e45756"
HUMAN_COLOR = "#4c78a8"


def color_for_ai_share(ai_pct: float) -> str:
    """Return a colour based on the AI percentage (0-100)."""
    return AI_COLOR if ai_pct >= 50 else HUMAN_COLOR
