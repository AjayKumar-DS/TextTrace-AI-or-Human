"""Page colours and colour helpers."""

PAGE, CARD, INK, MUTED = "#F3F5F9", "#FFFFFF", "#172033", "#586274"
LINE, GRID, ACCENT, ACCENT_D = "#E1E6EE", "#EAEEF4", "#24324A", "#172033"
FONT = dict(family="Source Sans, sans-serif", color=INK, size=12.5)
HOVER = dict(bgcolor=CARD, bordercolor=LINE, font=dict(color=INK, size=13), align="left")


def blend(color, base, t):
    """Mix two colours: t = 0 gives base, t = 1 gives color."""
    rgb = [round(int(base[i : i + 2], 16) * (1 - t) + int(color[i : i + 2], 16) * t) for i in (1, 3, 5)]
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def luminance(color):
    """How light a colour looks: 0 = black, 1 = white (WCAG formula)."""
    r, g, b = ((v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4)
               for v in (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def readable(color):
    """Darken a colour until text in it is easy to read (contrast 4.5, WCAG AA)."""
    for t in range(100, 0, -4):
        shade = blend(color, INK, t / 100)
        if (luminance(PAGE) + 0.05) / (luminance(shade) + 0.05) >= 4.5:
            return shade
    return INK
