"""Question 3: one colour and one logo per AI model."""

import base64
from pathlib import Path

MODEL_COLORS = {"claude": "#D97757", "deepseek": "#4D6BFE", "gemini": "#8E75B2", "gpt_4o": "#10A37F",
                "llama": "#F2B705", "qwen": "#E03E8C"}
# logos from lobe-icons (MIT, see icons/SOURCE.txt), stored in the page itself
ICON_DIR = Path(__file__).parents[1] / "icons"
MODEL_ICONS = {m: "data:image/svg+xml;base64," + base64.b64encode((ICON_DIR / f"{m}.svg").read_bytes()).decode()
               for m in MODEL_COLORS}


def logo(model):
    return f'<img class="logo" src="{MODEL_ICONS[model]}" alt="{model}">'
