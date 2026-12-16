"""Builds the page style: the shared colours and sizes as CSS variables, then every folder's style.css."""

from pathlib import Path

from visuals.shared.colours import ACCENT, ACCENT_D, INK, LINE, MUTED, PAGE
from visuals.shared.layout import R1, R2, R3

FOLDERS = ["shared", "input_box", "q1_ai_or_human", "q2_writing_task", "q3_which_model", "detector_accuracy",
           "windows"]


def page_css():
    """One <style> body: :root variables (so the .css files never repeat a colour), then each folder's style.css."""
    root = (f":root{{--page:{PAGE};--ink:{INK};--muted:{MUTED};--line:{LINE};--accent:{ACCENT};--accent-d:{ACCENT_D};"
            f"--r1:{R1};--r2:{R2};--r3:{R3}}}")
    here = Path(__file__).parents[1]
    return "\n".join([root] + [(here / f / "style.css").read_text(encoding="utf-8") for f in FOLDERS])
