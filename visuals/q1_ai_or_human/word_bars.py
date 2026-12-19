"""The strongest words as bars: human pulls left, AI pulls right."""

from html import escape

from calculations.word_evidence import strongest_words
from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C


def tug_bars_html(scan, per_side=8):
    """Both sides use the same scale, so the bars can be compared."""
    human, ai = strongest_words(scan.totals, per_side)
    peak = max(push for _, push in human + ai)
    n_rows = max(len(human), len(ai))
    # room for the word beside the longest bar; longer words are cut
    label = 0.45 * min(max(len(word) for word, _ in human + ai), 14) + 0.6

    def side(name, heading, color, words):
        rows = "".join(
            f'<div class="w" data-word="{escape(word)}" title="{escape(word)}: pushes toward {name} by {push:.2f} · '
            f'used {scan.uses[word]}×"><i style="--len:{push / peak:.3f};background:{color}"></i>'
            f'<span>{escape(word)}</span></div>' for word, push in words)
        rows += '<div class="pad"></div>' * (n_rows - len(words))  # so both sides line up
        return f'<div class="tside {name}"><b style="color:{color}">{heading}</b>{rows}</div>'

    return (f'<div class="tbars" style="--label:{label:.2f}rem">{side("human", "← Human-like", HUMAN_C, human)}'
            f'{side("AI", "AI-like →", AI_C, ai)}</div>')
