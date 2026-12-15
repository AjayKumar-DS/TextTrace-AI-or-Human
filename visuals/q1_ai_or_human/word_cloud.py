"""The word tug-of-war: a word cloud of the words that push the verdict most (size = push), drawn as SVG."""

import base64
import io
import logging
from html import escape
from pathlib import Path

import matplotlib
import streamlit as st
from fontTools import subset
from PIL import ImageFont
from wordcloud import WordCloud

from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C
from visuals.shared.colours import INK

logging.getLogger("fontTools").setLevel(logging.ERROR)  # notes about font tables it drops while subsetting

CLOUD_FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")


def cloud_font(chars):
    """The cloud's layout font (DejaVu Sans Bold) cut down to the letters used, as base64 TTF (~10 KB), so the browser
    draws exactly the glyphs `wordcloud` measured and no word overlaps another."""
    opts = subset.Options()
    font = subset.load_font(CLOUD_FONT, opts)
    sub = subset.Subsetter(opts)
    sub.populate(text=chars)
    sub.subset(font)
    buf = io.BytesIO()
    subset.save_font(font, buf, opts)
    return base64.b64encode(buf.getvalue()).decode()


def tug_cloud_svg(totals, uses, per_side=14, width=760, height=125):
    """Word cloud of the strongest pushes as SVG, so every word has a hover card. `wordcloud` only does the layout:
    with relative_scaling=1 a word's font size is proportional to its push. Blue = toward human, orange = toward AI."""
    ai = sorted(((w, s) for w, s in totals.items() if s > 0), key=lambda x: -x[1])[:per_side]
    human = sorted(((w, -s) for w, s in totals.items() if s < 0), key=lambda x: -x[1])[:per_side]
    freqs = dict(ai + human)
    if not freqs:
        return None
    layout = WordCloud(
        width=width, height=height, font_path=CLOUD_FONT, prefer_horizontal=1.0, relative_scaling=1.0,
        min_font_size=10, max_font_size=70, margin=12, random_state=7,
    ).generate_from_frequencies(freqs).layout_
    total_push = sum(freqs.values())
    words, cards, rules = [], [], []
    for i, ((word, push), size, (row, col), _, _) in enumerate(layout):
        font = ImageFont.truetype(CLOUD_FONT, size)
        ascent, _ = font.getmetrics()
        left, ink_top, _, _ = font.getbbox(word, anchor="la")
        w = font.getlength(word)
        toward_ai = totals[word] > 0
        color = AI_C if toward_ai else HUMAN_C
        # `wordcloud` puts the word's ink box at (col, row); SVG places the baseline, so shift by the ink offsets
        words.append(
            f'<g class="w" id="w{i}" data-word="{escape(word)}"><text x="{col - left:.1f}" '
            f'y="{row + ascent - ink_top:.1f}" font-size="{size}" fill="{color}" '
            f'textLength="{w:.0f}" lengthAdjust="spacingAndGlyphs">{escape(word)}</text></g>'
        )
        # hover card beside the word (right, or left if no room), always fully inside the picture
        cw, ch = 210, 54
        cx = col + w + 8 if col + w + 8 + cw <= width - 2 else col - cw - 8
        cx = min(max(cx, 2), width - cw - 2)
        cy = min(max(row + size / 2 - ch / 2, 2), height - ch - 2)
        cards.append(
            f'<g class="card" id="t{i}" transform="translate({cx:.0f},{cy:.0f})">'
            f'<rect width="{cw}" height="{ch}" rx="8" fill="{INK}" opacity=".94"/>'
            f'<rect width="5" height="{ch}" rx="2" fill="{color}"/>'
            f'<text x="14" y="19" class="c1">{escape(word)}</text>'
            f'<text x="14" y="34" class="c2">pushes toward {"AI" if toward_ai else "human"}: {push:.2f}</text>'
            f'<text x="14" y="47" class="c3">{100 * push / total_push:.0f}% of the shown push · used {uses[word]}×</text>'
            "</g>"
        )
        rules.append(f".tsvg:has(#w{i}:hover) #t{i}")
    style = (
        f"<style>@font-face{{font-family:CloudFace;font-weight:700;src:url(data:font/ttf;base64,{cloud_font(''.join(freqs))})"
        " format('truetype')}"
        ".tsvg .w text{font-family:CloudFace,'DejaVu Sans',Verdana,sans-serif;font-weight:700;cursor:default;"
        "transition:opacity .15s} .tsvg:has(.w:hover) .w:not(:hover) text{opacity:.18}"
        ".tsvg .card{display:none;pointer-events:none} .tsvg .card text{font-family:'Source Sans Pro',sans-serif;"
        "fill:white} .tsvg .c1{font-size:15px;font-weight:700} .tsvg .c2{font-size:12.5px;font-weight:600}"
        ".tsvg .c3{font-size:11.5px;opacity:.75}" + ",".join(rules) + "{display:inline}</style>"
    )
    return (
        f'{style}<svg class="tsvg" viewBox="0 0 {width} {height}" role="img" aria-label="Word cloud of the words that '
        f'push the text most toward human (blue) or AI (orange)">{"".join(words)}{"".join(cards)}</svg>'
    )


tug_cloud = st.cache_data(show_spinner=False)(tug_cloud_svg)
