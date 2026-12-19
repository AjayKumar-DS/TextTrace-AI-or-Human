"""The list of windows. To add one, add it here and in descriptions.py."""

from dataclasses import dataclass
from typing import Callable

from visuals.dataset_explorer.panels import render_explorer
from visuals.detector_accuracy.panels import render_accuracy
from visuals.q1_ai_or_human.panels import render_verdict, render_words
from visuals.q2_writing_task.panels import render_task
from visuals.q3_which_model.panels import render_hexagon, render_models


@dataclass
class View:
    title: str
    short: str  # its name in the toolbar
    icon: str
    draw: Callable
    empty: str = ""  # shown before the first scan
    ai_only: bool = False  # closed when the text reads as human


VIEWS = {
    "words": View("Most Notable Words", "Words", ":material/cloud:", render_words,
                  "Scan a text to see its key words."),
    "task": View("Which writing task is it fitting?", "Writing task", ":material/straighten:", render_task,
                 "Scan a text to see the writing task.", ai_only=True),
    "hexagon": View("Hexagon: which LLM wrote the task?", "Model hexagon", ":material/hexagon:", render_hexagon,
                    "Scan a text to see the closest model.", ai_only=True),
    "verdict": View("Stacked Area Chart: Human vs AI", "Human vs AI", ":material/show_chart:", render_verdict,
                    "Scan a text to see the verdict form."),
    "models": View("Stacked Area Chart: Model Distribution", "Model shares", ":material/stacked_line_chart:",
                   render_models, "Scan a text to see the model shares.", ai_only=True),
    "accuracy": View("Confusion Matrix", "Accuracy", ":material/grid_on:", render_accuracy),
    "explore": View("Explore the Dataset", "Dataset", ":material/travel_explore:", render_explorer),
}
OPEN_AT_START = ["words", "task", "hexagon", "verdict", "models"]
