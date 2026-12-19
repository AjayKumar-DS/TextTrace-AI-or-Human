"""Adds the linking script to the page."""

from pathlib import Path

from visuals.shared.parts import run_script


def render():
    run_script(Path(__file__).parent / "hover_links.js", "hover")
