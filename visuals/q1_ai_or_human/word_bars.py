"""The word tug-of-war as bars: the strongest words pull left (human) or right (AI) from a centre line."""

from html import escape

from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C


def tug_bars_html(totals, uses, per_side=8):
    """Strongest words per side, longest bar first. Both sides share one scale, so their lengths can be compared.
    HTML instead of SVG, so the words stay readable when the window is small. None = no word pushes either way."""
    human = sorted(((w, -s) for w, s in totals.items() if s < 0), key=lambda x: -x[1])[:per_side]
    ai = sorted(((w, s) for w, s in totals.items() if s > 0), key=lambda x: -x[1])[:per_side]
    if not human and not ai:
        return None
    peak = max(push for _, push in human + ai)
    # room kept beside the longest bar for its word; very long words are cut with "…" (the hover text has them whole)
    label = 0.45 * min(max(len(w) for w, _ in human + ai), 14) + 0.6

    def side(words, cls, name, color):
        rows = "".join(
            f'<div class="w" data-word="{escape(word)}" title="{escape(word)}: pushes toward {name} by {push:.2f} · '
            f'used {uses[word]}×"><i style="--len:{push / peak:.3f};background:{color}"></i>'
            f'<span>{escape(word)}</span></div>'
            for word, push in words
        )
        rows += '<div class="pad"></div>' * (max(len(human), len(ai)) - len(words))  # keeps both sides' rows level
        head = "← Human-like" if cls == "human" else "AI-like →"
        return f'<div class="tside {cls}"><b style="color:{color}">{head}</b>{rows}</div>'

    return (f'<div class="tbars" style="--label:{label:.2f}rem">{side(human, "human", "human", HUMAN_C)}{side(ai, "ai", "AI", AI_C)}</div>'
            '<div class="tnote">Total push of each word across the text. Longer bar = stronger signal.</div>')
