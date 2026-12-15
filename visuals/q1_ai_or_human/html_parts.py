"""Question 1 HTML / SVG: the prediction gauge, and the scanned text coloured word by word."""

from html import escape

from visuals.q1_ai_or_human.colours import AI_C, AI_LIGHT, HUMAN_C, HUMAN_LIGHT, TEXT_TOP, VOTE_NEUTRAL
from visuals.shared.helpers import blend


def gauge_svg(p_ai):
    """Half-ring gauge: the orange part is P(AI), the light blue rest is P(human). None = not scanned yet."""
    arc = "M10 62 A50 50 0 0 1 110 62"
    ai = (f'<path d="{arc}" pathLength="100" fill="none" stroke="{AI_C}" stroke-width="13" '
          f'stroke-dasharray="{100 * p_ai:.1f} 100"/>' if p_ai is not None else "")
    num = f"{p_ai:.0%}" if p_ai is not None else "–"
    return (f'<svg viewBox="0 0 120 72" role="img" aria-label="AI probability {num}">'
            f'<path d="{arc}" fill="none" stroke="#BCD0E6" stroke-width="13"/>{ai}'
            f'<text x="60" y="52" text-anchor="middle" class="gnum">{num}</text>'
            f'<text x="60" y="66" text-anchor="middle" class="glab">AI probability</text></svg>')


def vote_colour(score, peak, top=1.0):
    """Point on the human <-> AI scale: neutral beige -> light tint -> full blue / orange by the word's strength
    (|score| / peak), up to `top` of the way. The light tint keeps weak pushes visibly blue or orange."""
    light, end = (HUMAN_LIGHT, HUMAN_C) if score < 0 else (AI_LIGHT, AI_C)
    t = top * min(abs(score) / (peak or 1), 1)
    a, b, u = (VOTE_NEUTRAL, light, t / 0.4) if t < 0.4 else (light, end, (t - 0.4) / 0.6)
    return blend(b, a, u)


def scale_html(top=1.0):
    """Gradient legend for the human <-> AI scale, ending where the coloured marks end."""
    lo, hi = vote_colour(-1, 1, top), vote_colour(1, 1, top)
    lo_mid, hi_mid = vote_colour(-1, 1, top * 0.4), vote_colour(1, 1, top * 0.4)
    return (
        f'<div class="scale"><span style="color:{HUMAN_C}">Human-like</span>'
        f'<i style="background:linear-gradient(90deg,{lo},{lo_mid} 30%,{VOTE_NEUTRAL},{hi_mid} 70%,{hi})"></i>'
        f'<span style="color:{AI_C}">AI-like</span></div>'
    )


def heat_html(text, chunks, scores):
    """The text as one flowing block, each scanned word highlighted by its push; "/" marks a line break and "¶" a
    paragraph break, and words past the scanned limit are greyed out."""
    peak = max(map(abs, scores), default=0) or 1

    def gap(space):
        return ' <b class="br">¶</b> ' if "\n\n" in space else ' <b class="br">/</b> ' if "\n" in space else " "

    parts, end = [], 0
    for m, s in zip(chunks, scores):
        parts.append(gap(text[end : m.start()]) if end else "")
        parts.append(
            f'<span style="background:{vote_colour(s, peak, TEXT_TOP)}" title="Leans {"AI" if s > 0 else "human"} · '
            f'strength {abs(s) / peak:.0%}">{escape(m.group())}</span>'
        )
        end = m.end()
    rest = " ".join(text[end:].split())
    if rest:
        parts.append(f' <span class="unread">{escape(rest)}</span>')
    return "".join(parts)
