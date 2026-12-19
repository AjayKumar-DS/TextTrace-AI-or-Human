"""Puts the colours and every style.css together into one page style."""

from pathlib import Path

from visuals.shared.colours import ACCENT, ACCENT_D, CARD, INK, LINE, MUTED, PAGE

TITLE_FONT = "https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,800&display=swap"


def page_css():
    colours = {"page": PAGE, "card": CARD, "ink": INK, "muted": MUTED, "line": LINE, "accent": ACCENT,
               "accent-d": ACCENT_D}
    root = ":root{" + "".join(f"--{name}:{value};" for name, value in colours.items()) + "}"
    files = sorted(Path(__file__).parents[1].glob("*/style.css"))
    return "\n".join([f'@import url("{TITLE_FONT}");', root] + [f.read_text(encoding="utf-8") for f in files])
