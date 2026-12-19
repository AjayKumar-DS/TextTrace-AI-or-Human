"""The gauge, and the text coloured word by word."""

from html import escape

from models.reading_path import human_vs_ai
from visuals.q1_ai_or_human.colours import AI_C, AI_LIGHT, HUMAN_C, HUMAN_LIGHT, TEXT_TOP, VOTE_NEUTRAL
from visuals.shared.colours import blend


def gauge_svg(p_ai):
    """Half ring: orange = P(AI), blue = P(human). None = not scanned yet."""
    arc = "M10 62 A50 50 0 0 1 110 62"
    ai = (f'<path d="{arc}" pathLength="100" fill="none" stroke="{AI_C}" stroke-width="13" '
          f'stroke-dasharray="{100 * p_ai:.1f} 100"/>' if p_ai is not None else "")
    num = f"{p_ai:.0%}" if p_ai is not None else "–"
    return (f'<svg viewBox="0 0 120 72" role="img" aria-label="AI probability {num}">'
            f'<path d="{arc}" fill="none" stroke="#CFDFF1" stroke-width="13"/>{ai}'
            f'<text x="60" y="52" text-anchor="middle" class="gnum">{num}</text>'
            f'<text x="60" y="66" text-anchor="middle" class="glab">AI probability</text></svg>')


def push_colour(strength):
    """Colour of a push from -1 (human) to 1 (AI). The light tint in between keeps weak pushes visible."""
    light, full = (HUMAN_LIGHT, HUMAN_C) if strength < 0 else (AI_LIGHT, AI_C)
    t = TEXT_TOP * abs(strength)
    return blend(light, VOTE_NEUTRAL, t / 0.4) if t < 0.4 else blend(full, light, (t - 0.4) / 0.6)


def scale_html(n):
    """Above the text: the number of words and the colour scale."""
    lo, lo_mid, hi_mid, hi = (push_colour(s) for s in (-1, -0.4, 0.4, 1))
    return (f'<div class="texthead"><b>Your text</b><em>{n} word{"" if n == 1 else "s"}</em>'
            f'<button class="picked" title="Clear the selection (Esc)" hidden></button>'
            f'<span class="spoken" aria-live="polite"></span></div>'
            f'<div class="textscale"><span style="color:{HUMAN_C}">Human</span>'
            f'<i style="background:linear-gradient(90deg,{lo},{lo_mid} 30%,{VOTE_NEUTRAL},{hi_mid} 70%,{hi})"></i>'
            f'<span style="color:{AI_C}">AI</span></div>')


def _links(scan):
    """For hover_links.js: which answers are first after each word (ahead), and which answers that are never
    first are strongest there (peak)."""
    ahead, peak = [[] for _ in scan.c5.words], [[] for _ in scan.c5.words]
    for kind, path in (("verdict", human_vs_ai(scan.c5)), ("task", scan.c5), ("model", scan.q3)):
        for i, j in enumerate(path.proba.argmax(1)):
            ahead[i].append(f"{kind}:{path.classes[j]}")
        for name, i in path.never_ahead().items():
            peak[i].append(f"{kind}:{name}")
    return [f'data-ahead="{" ".join(a)}" data-peak="{" ".join(p)}"' for a, p in zip(ahead, peak)]


def coloured_text_html(scan):
    """The text with every word coloured by its push. "/" = new line, "¶" = new paragraph, grey = not read."""
    strongest = max(map(abs, scan.pushes)) or 1
    out, end = "", 0
    for m, push, links in zip(scan.matches, scan.pushes, _links(scan)):
        space = scan.text[end : m.start()]
        if end:
            out += ' <b class="br">¶</b> ' if "\n\n" in space else ' <b class="br">/</b> ' if "\n" in space else " "
        side, strength = "AI" if push > 0 else "human", push / strongest
        out += (f'<span style="background:{push_colour(strength)}" {links} '
                f'title="Leans {side} · strength {abs(strength):.0%}">{escape(m.group())}</span>')
        end = m.end()
    rest = " ".join(scan.text[end:].split())
    if rest:
        out += f' <span class="unread">{escape(rest)}</span>'
    return f'<div class="heat-text">{out}</div>'
