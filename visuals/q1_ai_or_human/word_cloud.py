"""The strongest words as a word cloud. The harder a word pushes, the larger it is."""

import base64
import io
import logging
from functools import lru_cache
from html import escape
from pathlib import Path

from fontTools import subset
from PIL import ImageFont
from wordcloud import WordCloud

from calculations.word_evidence import strongest_words
from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C

logging.getLogger("fontTools").setLevel(logging.ERROR)  # hide its harmless messages

FONT = str(Path(__file__).parent / "SourceSans-Bold.ttf")  # by Adobe, SIL Open Font License
WIDTH, HEIGHT = 440, 290
CARD_W, CARD_H = 262, 68


@lru_cache(maxsize=8)
def tug_cloud_svg(scan, per_side=16):
    """`wordcloud` finds a place for each word; we draw them as SVG, so each word can have a hover card."""
    human, ai = strongest_words(scan.totals, per_side)
    pushes = dict(ai + human)
    layout = WordCloud(width=WIDTH, height=HEIGHT, font_path=FONT, prefer_horizontal=1.0, relative_scaling=0.5,
                       min_font_size=15, max_font_size=56, margin=8, random_state=7,
                       ).generate_from_frequencies(pushes).layout_
    words, cards, show_card = "", "", []
    for i, ((word, push), size, (top, left), _, _) in enumerate(layout):
        side, color = ("AI", AI_C) if scan.totals[word] > 0 else ("human", HUMAN_C)
        # `wordcloud` gives the top left of the letters, SVG needs the baseline
        font = ImageFont.truetype(FONT, size)
        ink_left, ink_top, _, _ = font.getbbox(word)
        width, baseline = font.getlength(word), top + font.getmetrics()[0] - ink_top
        words += (f'<g class="w" id="w{i}" data-word="{escape(word)}"><text x="{left - ink_left:.1f}" y="{baseline:.1f}" '
                  f'font-size="{size}" fill="{color}" textLength="{width:.0f}" lengthAdjust="spacingAndGlyphs">'
                  f'{escape(word)}</text></g>')
        lines = (escape(word), f"pushes toward {side}: {push:.2f}",
                 f"{push / sum(pushes.values()):.0%} of the shown push · used {scan.uses[word]}×")
        cards += _card(i, lines, color, left, left + width, top + size / 2)
        show_card.append(f".tsvg:has(#w{i}:is(:hover, .current)) #t{i}")
    return (f'<style>@font-face{{font-family:CloudFace;src:url(data:font/ttf;base64,{_small_font("".join(pushes))})}}'
            f'{",".join(show_card)}{{display:inline}}</style>'
            f'<svg class="tsvg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="Word cloud of the words that push '
            f'the text most toward human (blue) or AI (orange)">{words}{cards}</svg>')


def _card(i, lines, color, left, right, middle):
    """The hover card of word i: right of the word, or left of it if there is no room."""
    x = right + 8 if right + 8 + CARD_W <= WIDTH - 2 else left - CARD_W - 8
    x = min(max(x, 2), WIDTH - CARD_W - 2)  # never outside the picture
    y = min(max(middle - CARD_H / 2, 2), HEIGHT - CARD_H - 2)
    return (f'<g class="card" id="t{i}" transform="translate({x:.0f},{y:.0f})">'
            f'<rect class="box" width="{CARD_W}" height="{CARD_H}" rx="8"/>'
            f'<rect width="5" height="{CARD_H}" rx="2" fill="{color}"/>'
            f'<text x="14" y="22" class="c1">{lines[0]}</text>'
            f'<text x="14" y="41" class="c2">{lines[1]}</text>'
            f'<text x="14" y="59" class="c3">{lines[2]}</text></g>')


def _small_font(letters):
    """The font with only the letters we need. The browser must use the same font as `wordcloud`, or words
    would overlap."""
    font = subset.load_font(FONT, subset.Options())
    cutter = subset.Subsetter()
    cutter.populate(text=letters)
    cutter.subset(font)
    file = io.BytesIO()
    font.save(file)
    return base64.b64encode(file.getvalue()).decode()
