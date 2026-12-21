"""Question 3: one colour and one logo per AI model."""

import base64
from pathlib import Path

# Okabe-Ito colours: every pair stays apart for the three common kinds of colour blindness
MODEL_COLORS = {"claude": "#D55E00", "deepseek": "#0072B2", "gemini": "#56B4E9", "gpt_4o": "#009E73",
                "llama": "#F0E442", "qwen": "#E69F00"}
# logos from lobe-icons (MIT, see icons/SOURCE.txt), stored in the page itself
ICON_DIR = Path(__file__).parents[1] / "icons"
MODEL_ICONS = {m: "data:image/svg+xml;base64," + base64.b64encode((ICON_DIR / f"{m}.svg").read_bytes()).decode()
               for m in MODEL_COLORS}


def logo(model):
    return f'<img class="logo" src="{MODEL_ICONS[model]}" alt="{model}">'
