"""Question 3 colours and logos: one of each per AI model."""

import base64
from pathlib import Path

MODEL_ORDER = ["claude", "deepseek", "gemini", "gpt_4o", "llama", "qwen"]
MODEL_COLORS = {
    "claude": "#D97757",
    "deepseek": "#4D6BFE",
    "gemini": "#8E75B2",
    "gpt_4o": "#10A37F",
    "llama": "#F2B705",
    "qwen": "#E03E8C",
}
# Logos for the six models (lobe-icons, MIT; see visuals/icons/SOURCE.txt), as data URIs for <img> and plotly
ICON_DIR = Path(__file__).parents[1] / "icons"
MODEL_ICONS = {
    m: "data:image/svg+xml;base64," + base64.b64encode((ICON_DIR / f"{m}.svg").read_bytes()).decode()
    for m in MODEL_ORDER
}
