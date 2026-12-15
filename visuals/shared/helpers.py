"""Small helpers used by more than one question."""

import numpy as np

from models.reading_path import ReadingPath


def blend(color: str, base: str, t: float) -> str:
    """`color` mixed `t` of the way from `base` (0 = base, 1 = color), as a solid hex."""
    rgb = [round(int(base[i : i + 2], 16) * (1 - t) + int(color[i : i + 2], 16) * t) for i in (1, 3, 5)]
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def ordered(path: ReadingPath, order: list[str]) -> np.ndarray:
    """Probabilities in `order`, whatever order the detector uses."""
    return path.proba[:, [path.classes.index(c) for c in order]]


def sig_chip(label, ok, cls="truth"):
    """The true SIG label of a Random SIG text, with a tick when the detector got it right."""
    return f'<span class="{cls} {"ok" if ok else "bad"}">{label} {"✓" if ok else "✗"}</span>'
