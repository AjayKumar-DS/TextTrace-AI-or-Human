"""Step 3: for AI-modified text, estimate the AI vs Human share per segment."""
from __future__ import annotations


def ai_modified_score(text: str) -> list[dict]:
    """Return per-segment AI/Human percentages, e.g. [{"segment": "...", "ai_pct": 72.0}]. To be implemented."""
    raise NotImplementedError("Step 3 (AI-modified scoring) is not implemented yet.")
