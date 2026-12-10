import re
from collections import Counter
from html import escape
from statistics import mean, pstdev

import numpy as np
import streamlit as st

from src.ml.classifier import TextClassifier
from src.ml.reading_path import NNProbeQ3, tfidf_reading_path, turning_points
from src.viz.q3_figures import COLORS as MODEL_COLORS, hexagon_figure, stream_figure

WORD = r"[^\W_]+(?:['\u2019-][^\W_]+)*"
STOPWORDS = set(
    """a an the and or but if so of to in on at by for with from as is are was were be been
being it its this that these those i you he she we they me him her us them my your his our their not no
do does did have has had will would can could should may might must there here than then also just very
into over under about up down out more most such what which who whom when where why how all any each
some own same too only through while upon within""".split()
)
GREEN, AMBER, CORAL, VIOLET, GREY = (
    "#2f9e77",
    "#d9922e",
    "#e0675a",
    "#7c5cc4",
    "#8a96a3",
)


@st.cache_resource
def load_classifier():
    return TextClassifier()


@st.cache_resource(show_spinner="Loading SmolLM2-360M (first time only)…")
def load_nn_probe():
    return NNProbeQ3()


# Q3 detectors: each returns a ReadingPath, so the figures stay the same when you switch.
# macro-F1 on held-out test sets (RESULTS/probe_smollm2_360m_summary.csv, RESULTS/lr_baseline_summary.csv).
DETECTORS = {
    "NN probe · SmolLM2 layer 22": (
        lambda text: load_nn_probe().reading_path(text),
        "B-test 0.88 · SIG 0.58",
    ),
    "TF-IDF LR": (
        lambda text: tfidf_reading_path(load_classifier(), text),
        "B-test 0.92 · SIG 0.53",
    ),
}


@st.cache_data(max_entries=32, show_spinner=False)
def q3_path(detector, text):
    return DETECTORS[detector][0](text)


def q3_section(text, q1_is_ai):
    """Question 3 for one text: hexagon path (left) and probability stream (right)."""
    with st.container(key="q3"):
        st.markdown(
            '<div class="kicker">Question 3 · Which AI?</div>', unsafe_allow_html=True
        )
        detector = (
            st.segmented_control(
                "Detector",
                list(DETECTORS),
                default=list(DETECTORS)[0],
                key="q3_detector",
                label_visibility="collapsed",
            )
            or list(DETECTORS)[0]
        )
        try:
            with st.spinner("Reading the text…"):
                path = q3_path(detector, text)
        except Exception as err:  # e.g. torch / transformers not installed, or the model cannot be downloaded
            st.warning(f"{detector} is not available here: {err}")
            return
        if not path.words:
            st.info("Nothing to read.")
            return

        final = path.proba[-1]
        k = int(final.argmax())
        model = path.classes[k]
        changes = " → ".join(
            f'<b style="color:{MODEL_COLORS[m]}">{m}</b> (word {i + 1})'
            for i, m in turning_points(path)
        )
        note = (
            ""
            if q1_is_ai
            else " Question 1 says this looks human-written, so read this as "
            "“if an AI wrote it, which one is it closest to?”"
        )
        st.markdown(
            f'<div class="q3-head"><span class="big" style="color:{MODEL_COLORS[model]}">{model.upper()}</span>'
            f'<span class="pct">{final[k]:.0%}</span></div>'
            f"<small>Answer while reading: {changes}. Read {len(path.words)} words. "
            f"Probabilities are often over-confident; macro-F1 of this detector: {DETECTORS[detector][1]}."
            f"{note}</small>",
            unsafe_allow_html=True,
        )

        left_col, right_col = st.columns([2, 3], gap="medium")
        with left_col:
            st.markdown("<h3>Where the text lands</h3>", unsafe_allow_html=True)
            st.plotly_chart(
                hexagon_figure(path),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                "Each corner is a model; the closer the star, the more the detector leans that way. "
                "The line is the path while reading. Hover a dot for the words read so far."
            )
        with right_col:
            st.markdown(
                "<h3>How the answer forms, word by word</h3>", unsafe_allow_html=True
            )
            st.plotly_chart(
                stream_figure(path),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                "Each colour band is one model's probability after reading that many words. "
                "Dotted lines mark where the leading model changes."
            )


def grade(value, high, low, labels):
    """Pick (label, colour) for value: >= high, >= low, or below."""
    return labels[0] if value >= high else labels[1] if value >= low else labels[2]


def word_evidence(clf, text):
    """Score each whitespace-separated word by how far it pushes the 5-class model toward AI (+) or human (-)."""
    chunks = list(re.finditer(r"\S+", text))[
        :150
    ]  # same truncation as TextClassifier.preprocess
    X = clf.vectorizer.transform([" ".join(m.group() for m in chunks)]).tocsr()
    model = clf.model_5class
    proba = model.predict_proba(X)[0]
    h = list(model.classes_).index("human")
    ai = [i for i in range(len(proba)) if i != h]
    mix = proba[ai] / proba[ai].sum()
    # Each active feature's pull on log(P(AI) / P(human)), using the AI classes weighted by their probability.
    pull = dict(
        zip(
            X.indices,
            X.data * (mix @ model.coef_[ai][:, X.indices] - model.coef_[h, X.indices]),
        )
    )

    word_vec, char_vec = (t for _, t in clf.vectorizer.transformer_list)
    prep, tokenize = word_vec.build_preprocessor(), word_vec.build_tokenizer()
    tokens = [(i, t) for i, m in enumerate(chunks) for t in tokenize(prep(m.group()))]
    hits = [((i,), word_vec.vocabulary_.get(t)) for i, t in tokens]
    hits += [
        ((i, j), word_vec.vocabulary_.get(f"{a} {b}"))
        for (i, a), (j, b) in zip(tokens, tokens[1:])
    ]
    grams, offset = char_vec.build_analyzer(), len(word_vec.vocabulary_)
    hits += [
        ((i,), None if (k := char_vec.vocabulary_.get(g)) is None else k + offset)
        for i, m in enumerate(chunks)
        for g in grams(m.group())
    ]

    # Split every feature's pull evenly over its occurrences, and bigrams over both words.
    seen = Counter(f for _, f in hits if f is not None)
    scores = [0.0] * len(chunks)
    for ids, f in hits:
        if f in pull:
            for i in ids:
                scores[i] += pull[f] / seen[f] / len(ids)
    # Spread the model's starting bias evenly so the word scores add up to the real AI-vs-human log-odds.
    p_human = float(proba[h])
    p = min(max(p_human, 1e-9), 1 - 1e-9)
    bias = (sum(scores) - np.log((1 - p) / p)) / max(len(chunks), 1)
    return chunks, [float(s - bias) for s in scores], p_human


def tint(score, peak, floor=0.08):
    """Green (human) or coral (AI) background whose strength grows with |score|."""
    rgb = "224,103,90" if score > 0 else "47,158,119"
    return f"rgba({rgb},{floor + (0.7 - floor) * abs(score) / (peak or 1):.2f})"


def sentence_rows(text, chunks):
    """Group word indices into sentences: a row ends at . ! ? (before closing quotes/brackets) or a line break."""
    rows, row = [], []
    for k, m in enumerate(chunks):
        row.append(k)
        after = text[m.end() : chunks[k + 1].start()] if k + 1 < len(chunks) else ""
        if re.search(r"[.!?][\"'\u2019\u201d)\]]*$", m.group()) or "\n" in after:
            rows.append(row)
            row = []
    return rows + [row] if row else rows


def sentence_heatmap(chunks, scores, text, peak):
    rows = sentence_rows(text, chunks)
    means = [sum(scores[k] for k in row) / len(row) for row in rows]
    mean_peak = max(map(abs, means), default=0)
    width = min(max(map(len, rows), default=1), 40)

    def words(row):
        return " ".join(chunks[k].group() for k in row)

    lines = "".join(
        f'<div class="hrow"><span class="hnum">{n}</span><div class="cells">'
        + "".join(
            f'<i style="background:{tint(scores[k], peak, 0.12)}" title="{escape(chunks[k].group())}"></i>'
            for k in row[:40]
        )
        + f'</div><span class="hmean" style="background:{tint(mu, mean_peak, 0.12)}" '
        f'title="Sentence average"></span><span class="hsnip">{escape(words(row))}</span></div>'
        for n, (row, mu) in enumerate(zip(rows, means), 1)
    )
    picks = ""
    if len(rows) > 1:
        for kind, label, n in (
            (
                "ai",
                "Most AI-like sentence",
                max(range(len(rows)), key=means.__getitem__),
            ),
            (
                "human",
                "Most human-like sentence",
                min(range(len(rows)), key=means.__getitem__),
            ),
        ):
            if (means[n] > 0) == (kind == "ai") and means[n]:
                sentence = words(rows[n])
                sentence = (
                    sentence
                    if len(sentence) <= 220
                    else sentence[:220].rsplit(" ", 1)[0] + "…"
                )
                picks += (
                    f'<div class="pick {kind}"><div class="kicker">{label} · #{n + 1}</div>'
                    f'<div class="quote">{escape(sentence)}</div></div>'
                )
    return f"""
  <div class="sheat"><div><h3>Sentence heatmap</h3>
    <div class="scale"><span>Human-like</span><i></i><span>AI-like</span></div>
    <div class="hgrid" style="--n:{width}">{lines}</div>
    <small>Each row is a sentence or line; each cell is one word in order (first 40 shown). The square after the
    cells is the sentence average.</small></div>
    <div class="picks">{picks or "<small>Add more sentences to compare them.</small>"}</div></div>"""


def q1_html(text, chunks, scores, p_human, is_ai):
    p_ai = 1 - p_human
    color = CORAL if is_ai else GREEN
    verdict = "Likely AI-written" if is_ai else "Likely human-written"
    peak = max(map(abs, scores), default=0) or 1
    calm = 0.15 * peak  # words below this strength are treated as neutral

    # Highlighted text flows in one block; "/" marks a line break and "¶" a paragraph break.
    def gap(space):
        return (
            ' <b class="br">¶</b> '
            if "\n\n" in space
            else ' <b class="br">/</b> '
            if "\n" in space
            else " "
        )

    parts, end = [], 0
    for m, s in zip(chunks, scores):
        parts.append(gap(text[end : m.start()]) if end else "")
        parts.append(
            f'<span style="background:{tint(s, peak)}" title="Leans {"AI" if s > 0 else "human"} · '
            f'strength {abs(s) / peak:.0%}">{escape(m.group())}</span>'
        )
        end = m.end()
    rest = " ".join(text[end:].split())
    if rest:
        parts.append(f' <span class="unread">{escape(rest)}</span>')

    totals = Counter()
    for m, s in zip(chunks, scores):
        if key := re.sub(r"^\W+|\W+$", "", m.group().casefold()):
            totals[key] += s
    ai_words = [(w, s) for w, s in totals.most_common() if s > 0][:8]
    human_words = [
        (w, -s) for w, s in sorted(totals.items(), key=lambda x: x[1]) if s < 0
    ][:8]
    top = max([s for _, s in ai_words + human_words], default=1)

    def side(item, kind):
        if not item:
            return f'<div class="side {kind}"></div>'
        bar, label = (
            f'<i style="width:{80 * item[1] / top:.1f}%"></i>',
            f"<span>{escape(item[0])}</span>",
        )
        return f'<div class="side {kind}">{label + bar if kind == "human" else bar + label}</div>'

    rows = "".join(
        f'<div class="duel-row">{side(hw, "human")}{side(aw, "ai")}</div>'
        for hw, aw in zip(human_words + [None] * 8, ai_words + [None] * 8)
        if hw or aw
    )

    # Word vote: one dot per scanned word, grouped AI-like, human-like, then little effect.
    votes = Counter(
        "ai" if s > calm else "human" if s < -calm else "calm" for s in scores
    )
    dots = "".join(f'<i class="{k}"></i>' * votes[k] for k in ("ai", "human", "calm"))
    weight_ai = sum(s for s in scores if s > 0)
    weight_human = -sum(s for s in scores if s < 0)
    share_ai = 100 * weight_ai / ((weight_ai + weight_human) or 1)
    chips = "".join(f'<span class="tag ai">{escape(w)}</span>' for w, _ in ai_words[:3])
    chips += "".join(
        f'<span class="tag human">{escape(w)}</span>' for w, _ in human_words[:3]
    )
    notes = []
    if is_ai and p_human >= 0.5 or not is_ai and p_ai > 0.5:
        notes.append(
            "Close call: the verdict uses the single most likely writing class."
        )
    if rest:
        notes.append(
            f"Only the first {len(chunks)} words were scanned (grey text was not read)."
        )

    return f"""
<div class="q1">
  <div class="verdict" style="--c:{color}">
    <div class="head"><div class="vring" style="--p:{100 * p_ai:.1f}%"><b>{p_ai:.0%}<span>AI</span></b></div>
      <div><div class="kicker">Question 1 · AI or human?</div><div class="big">{verdict}</div>
      <div class="kicker"><span style="color:{GREEN}">Human {p_human:.0%}</span> ·
      <span style="color:{CORAL}">AI {p_ai:.0%}</span></div></div></div>
    <h3>How the words voted</h3><div class="waffle">{dots}</div>
    <div class="key"><span><i class="ai"></i>{votes["ai"]} AI-like</span><span><i class="human"></i>
      {votes["human"]} human-like</span><span><i class="calm"></i>{votes["calm"]} little effect</span></div>
    <h3>Evidence weight</h3><div class="tug thin"><i style="width:{100 - share_ai:.1f}%;background:{GREEN}"></i>
      <i style="width:{share_ai:.1f}%;background:{CORAL}"></i></div>
    <div class="key"><span style="color:{GREEN}">Human {100 - share_ai:.0f}%</span>
      <span style="color:{CORAL}">AI {share_ai:.0f}%</span></div>
    <h3>Strongest signals</h3><div class="tags">{chips or "<small>None</small>"}</div>
    {"".join(f"<small>{n}</small>" for n in notes)}</div>
  <div class="heat"><h3>Your text, word by word</h3>
    <div class="scale"><span>Human-like</span><i></i><span>AI-like</span></div>
    <div class="heat-text">{"".join(parts)}</div>
    <small>Stronger colour = stronger push. Hover a word for its strength. / = line break, ¶ = new paragraph.</small></div>
  <div class="duel"><h3>Word tug-of-war</h3>
    <div class="duel-row head"><div class="side human">&larr; Human-like</div><div class="side ai">AI-like &rarr;</div></div>
    {rows or "<small>No clear signals.</small>"}
    <small>Total push of each word across the text. Longer bar = stronger signal.</small></div>
{sentence_heatmap(chunks, scores, text, peak)}
</div>"""


def details_html(text):
    words = re.findall(WORD, text.casefold())
    if not words:
        return (
            '<p class="empty">Paste a paragraph on the left to see how it is built.</p>'
        )
    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    # Sentence ends or line breaks both close a unit, so poems and lists are measured per line.
    units = re.split(r"[!?]+|(?<!\d)\.+|\.+(?!\d)|\n", text)
    lengths = [n for part in units if (n := len(re.findall(WORD, part)))]
    content = [w for w in words if w not in STOPWORDS and len(w) > 1]

    chips = "".join(
        f'<div class="chip"><b>{n}</b>{label}</div>'
        for n, label in [
            (len(paragraphs), "paragraphs"),
            (len(lengths), "sentences / lines"),
            (len(words), "words"),
            (len(set(words)), "unique words"),
        ]
    )

    richness = 100 * len(set(content)) / len(content) if content else 0
    r_label, r_color = grade(
        richness,
        70,
        50,
        [("Varied", GREEN), ("Balanced", AMBER), ("Repetitive", CORAL)],
    )

    top = Counter(content).most_common(12)
    cloud = (
        "".join(
            f'<span style="font-size:{0.85 + 0.95 * n / top[0][1]:.2f}rem">{escape(w)}<sup>{n}</sup></span>'
            for w, n in top
        )
        or "<small>No key words yet.</small>"
    )

    groups = Counter(
        "short" if len(w) <= 3 else "medium" if len(w) <= 6 else "long" for w in words
    )
    shares = {k: 100 * groups[k] / len(words) for k in ("short", "medium", "long")}
    mix = "".join(
        f'<i class="{k}" style="width:{v:.2f}%"></i>' for k, v in shares.items()
    )
    legend = "".join(
        f'<span><i class="{k}"></i>{k.title()} ({span}) <b>{shares[k]:.0f}%</b></span>'
        for k, span in (("short", "1–3 letters"), ("medium", "4–6"), ("long", "7+"))
    )

    avg = mean(lengths)
    spread = pstdev(lengths) / avg
    if len(lengths) < 3:
        v_label, v_color = "Too short to judge", GREY
    else:
        v_label, v_color = grade(
            spread,
            0.5,
            0.25,
            [
                ("Varied rhythm", GREEN),
                ("Moderate rhythm", AMBER),
                ("Even rhythm", CORAL),
            ],
        )
    shown = lengths[:40]
    peak = max(max(shown), avg)
    bars = "".join(
        f'<i style="height:{100 * n / peak:.1f}%" title="#{i}: {n} words"></i>'
        for i, n in enumerate(shown, 1)
    )
    more = f" (first 40 of {len(lengths)} shown)" if len(lengths) > 40 else ""

    sizes = [
        ("Short", "1–8 words", "#f2b880", sum(n <= 8 for n in lengths)),
        ("Medium", "9–20 words", "#e0675a", sum(8 < n <= 20 for n in lengths)),
        ("Long", "21+ words", "#8e2c48", sum(n > 20 for n in lengths)),
    ]
    stops, start = [], 0.0
    for _, _, color, count in sizes:
        end = start + 100 * count / len(lengths)
        stops.append(f"{color} {start:.2f}% {end:.2f}%")
        start = end
    donut_legend = "".join(
        f'<span><i style="background:{color}"></i>{name} ({span}) <b>{count}</b></span>'
        for name, span, color, count in sizes
    )

    return f"""
<div class="chips">{chips}</div>
<div class="cards">
  <div class="card"><h3>Vocabulary richness</h3>
    <div class="ring" style="--p:{richness:.1f}%;--c:{r_color}"><b>{richness:.0f}%</b></div>
    <span class="pill" style="background:{r_color}">{r_label}</span>
    <small>Share of meaningful words (no "the", "and"…) used only once or for the first time.</small></div>
  <div class="card"><h3>Key words</h3><div class="cloud">{cloud}</div>
    <small>Bigger word = used more often. Common filler words are ignored.</small></div>
  <div class="card"><h3>Word length mix</h3><div class="mix">{mix}</div>
    <div class="legend">{legend}</div>
    <small>More long words usually means more formal or technical writing.</small></div>
  <div class="card"><h3>Sentence sizes</h3>
    <div class="donut" style="background:conic-gradient({", ".join(stops)})"><b>{len(lengths)}<br>
    <span>sentences</span></b></div><div class="legend">{donut_legend}</div>
    <small>How many sentences or lines fall in each length group.</small></div>
  <div class="card wide"><h3>Sentence rhythm <span class="pill" style="background:{v_color}">{v_label}</span></h3>
    <div class="rhythm">{bars}<em style="bottom:{100 * avg / peak:.1f}%"></em></div>
    <small>Each bar is one sentence or line, in order{more}. Dashed line = average of {avg:.1f} words.
    People often mix short and long sentences; very even lengths can be a sign of generated text.</small></div>
</div>"""


def result_card(title, answer, score, color):
    if answer is None:
        return (
            f'<div class="result"><h4>{title}</h4><p class="answer muted">Not applicable</p>'
            "<small>Only checked when the text looks AI-written.</small></div>"
        )
    return (
        f'<div class="result"><h4>{title}</h4><p class="answer" style="color:{color}">'
        f'{escape(str(answer)).upper()}</p><div class="bar"><i style="width:{100 * score:.1f}%;'
        f'background:{color}"></i></div><small>Model score {score:.0%}</small></div>'
    )


st.set_page_config(page_title="AI Scanner", layout="wide")
st.markdown(
    f"""
<style>
header, footer {{visibility:hidden}}
.stApp {{background:linear-gradient(120deg,#f3faf6,#eff5ff 60%,#f6efff);color:#253544}}
.stMainBlockContainer {{max-width:none!important;padding:clamp(2rem,6vh,4rem) clamp(.85rem,1.6vw,2rem)!important}}
h1, h2, h3, h4 {{color:#233b47!important}}
.st-key-editor, .panel, .results {{border-radius:1.5rem;padding:1.3rem;box-shadow:0 12px 40px #324b6612}}
.st-key-editor {{background:linear-gradient(140deg,#fff4d6,#ffe2d2);border:1px solid #efcfae}}
.st-key-editor [data-baseweb="textarea"], .st-key-editor textarea {{background:#fffdf8!important;
    border-color:#f0d8bd!important;color:#2b2a33!important;border-radius:1rem}}
.st-key-editor textarea {{font-size:1.02rem;line-height:1.6}}
.st-key-editor button {{border:0;border-radius:999px;padding:.35rem 1.6rem;color:white;
    background:linear-gradient(110deg,#b32379,#d6414f);box-shadow:0 6px 16px #b3237944}}
.st-key-editor button:hover {{color:white;filter:brightness(.93)}}
.panel, .results {{background:#ffffffe6;border:1px solid #dde7ee}}
.panel h2 {{font-size:1.3rem;margin:0 0 .8rem;padding:0}}
.empty {{color:#5c6f7a;padding:3rem 0;text-align:center}}
small {{color:#55686f;font-size:.8rem;line-height:1.4;display:block;margin-top:.6rem}}
.chips {{display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin-bottom:1rem}}
.chip {{background:#eef5f8;border-radius:1rem;padding:.7rem .9rem;color:#4d6470;font-size:.82rem}}
.chip b {{display:block;font-size:1.6rem;color:#1f3d4c;line-height:1.2}}
.cards {{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.9rem}}
.card {{border:1px solid #e2eaef;border-radius:1rem;padding:1rem;background:white}}
.card.wide {{grid-column:1/-1}}
.card h3 {{font-size:1rem;margin:0 0 .8rem;padding:0;display:flex;gap:.6rem;align-items:center}}
@media (max-width:1400px) {{.cards {{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media (max-width:900px) {{.cards {{grid-template-columns:1fr}} .chips {{grid-template-columns:repeat(2,1fr)}}}}
.donut {{width:6.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;margin:0 auto .8rem}}
.donut b {{width:62%;aspect-ratio:1;border-radius:50%;background:white;display:grid;place-content:center;
    text-align:center;font-size:1.25rem;line-height:1;color:#1f3d4c}}
.donut span {{font-size:.62rem;font-weight:400;color:#5c6f7a}}
.pill {{color:white;font-size:.72rem;font-weight:600;padding:.15rem .6rem;border-radius:999px}}
.ring {{width:6.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;margin:0 auto .7rem;
    background:conic-gradient(var(--c) var(--p),#e8edf1 0)}}
.ring b {{width:72%;aspect-ratio:1;border-radius:50%;background:white;display:grid;place-items:center;
    font-size:1.35rem;color:#1f3d4c}}
.card:first-child {{text-align:center}}
.cloud {{display:flex;flex-wrap:wrap;gap:.25rem .7rem;align-items:baseline;line-height:1.25}}
.cloud span {{color:#1f6f8b;font-weight:600}}
.cloud sup {{color:#8a96a3;font-size:.6rem;margin-left:.1rem}}
.mix {{display:flex;height:1.4rem;border-radius:999px;overflow:hidden;margin:.4rem 0 .8rem}}
.short {{background:#9fd3c7}} .medium {{background:{VIOLET}}} .long {{background:#2b2d6e}}
.legend {{display:grid;gap:.35rem;font-size:.82rem;color:#3d4f58}}
.legend span {{display:flex;align-items:center;gap:.4rem}}
.legend i {{width:.75rem;height:.75rem;border-radius:3px;display:inline-block}}
.legend b {{margin-left:auto}}
.rhythm {{position:relative;height:7rem;display:flex;align-items:end;gap:4px;border-bottom:2px solid #c9cfe0}}
.rhythm i {{flex:1;max-width:2.2rem;min-height:2px;border-radius:4px 4px 0 0;
    background:linear-gradient(#9b7fe0,{VIOLET})}}
.rhythm em {{position:absolute;left:0;right:0;border-top:2px dashed #333a5c;pointer-events:none}}
.results h2 {{font-size:1.3rem;margin:0 0 1rem;padding:0}}
.results-grid {{display:grid;grid-template-columns:repeat(2,1fr);gap:1rem;margin-top:1rem}}
.q1 {{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1.5fr) minmax(0,1.05fr);gap:1rem;align-items:stretch}}
.q1 > div {{background:white;border:1px solid #e2eaef;border-radius:1rem;padding:1.1rem}}
.q1 h3 {{font-size:.85rem;margin:1rem 0 .45rem;padding:0;color:#3a4d57!important}}
.q1 .heat h3, .q1 .duel h3 {{margin-top:0}}
@media (max-width:1200px) {{.q1, .results-grid {{grid-template-columns:1fr}}}}
.kicker {{font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;color:#5c6f7a}}
.verdict {{border-top:6px solid var(--c)!important}}
.verdict .head {{display:flex;align-items:center;gap:1rem}}
.verdict .big {{font-size:clamp(1.4rem,1.9vw,2rem);font-weight:800;color:var(--c);margin:.15rem 0;line-height:1.1}}
.vring {{flex:none;width:5.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;
    background:conic-gradient({CORAL} var(--p),{GREEN} 0)}}
.vring b {{width:74%;aspect-ratio:1;border-radius:50%;background:white;display:grid;place-content:center;
    text-align:center;font-size:1.2rem;line-height:1;color:#1f3d4c}}
.vring span {{font-size:.6rem;font-weight:600;color:#5c6f7a}}
.waffle {{display:flex;flex-wrap:wrap;gap:3px}}
.waffle i, .key i {{width:.6rem;height:.6rem;border-radius:2px;display:inline-block}}
.waffle .ai, .key .ai, .tag.ai {{background:{CORAL}}} .waffle .human, .key .human, .tag.human {{background:{GREEN}}}
.waffle .calm, .key .calm {{background:#dfe5ea}}
.key {{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.3rem .8rem;font-size:.78rem;
    color:#3d4f58;margin-top:.4rem;font-weight:600}}
.key span {{display:flex;align-items:center;gap:.3rem}}
.tug {{display:flex;height:1.3rem;border-radius:999px;overflow:hidden;gap:3px}}
.tug.thin {{height:.6rem}}
.tags {{display:flex;flex-wrap:wrap;gap:.35rem}}
.tag {{color:white;font-size:.8rem;font-weight:600;padding:.15rem .65rem;border-radius:999px}}
.scale {{display:flex;align-items:center;gap:.6rem;font-size:.75rem;color:#5c6f7a;margin-bottom:.6rem}}
.scale i {{flex:0 1 12rem;height:.5rem;border-radius:999px;
    background:linear-gradient(90deg,rgba(47,158,119,.7),#f1f3f5,rgba(224,103,90,.7))}}
.heat-text {{line-height:1.95;font-size:.93rem;color:#24323a;max-height:22rem;overflow-y:auto;padding-right:.4rem}}
.heat-text span {{border-radius:.35rem;padding:.1rem .18rem}}
.heat-text .br {{color:#b3bcc4;font-weight:400}}
.heat-text .unread {{color:#a5adb5;background:none}}
.q1 .sheat {{grid-column:1/-1;display:grid;grid-template-columns:minmax(0,3fr) minmax(0,1fr);gap:1.2rem}}
.sheat h3 {{margin-top:0!important}}
.hgrid {{max-height:19rem;overflow-y:auto;display:grid;gap:3px;padding-right:.4rem}}
.hrow {{display:grid;grid-template-columns:1.6rem calc(var(--n) * (.8rem + 2px)) 1.1rem minmax(0,1fr);
    gap:.6rem;align-items:center}}
.hnum {{font-size:.7rem;color:#8a96a3;text-align:right}}
.cells {{display:flex;gap:2px}}
.cells i {{flex:none;width:.8rem;height:1rem;border-radius:2px}}
.hmean {{width:1.1rem;height:1.1rem;border-radius:4px;outline:1px solid #ffffff}}
.hsnip {{font-size:.8rem;color:#4b5d66;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.picks {{display:flex;flex-direction:column;gap:.8rem;justify-content:center}}
.pick {{border-radius:.8rem;padding:.8rem 1rem;border-left:5px solid}}
.pick.ai {{background:#fdeeec;border-color:{CORAL}}} .pick.human {{background:#e8f6f0;border-color:{GREEN}}}
.pick .quote {{font-size:.92rem;color:#24323a;margin-top:.3rem;font-style:italic}}
@media (max-width:1200px) {{.q1 .sheat {{grid-template-columns:1fr}}}}
.duel-row {{display:grid;grid-template-columns:1fr 1fr;align-items:center}}
.duel-row.head {{font-size:.75rem;font-weight:700;margin-bottom:.4rem}}
.duel-row.head .human {{color:{GREEN}}} .duel-row.head .ai {{color:{CORAL}}}
.side {{display:flex;align-items:center;gap:.45rem;min-height:1.7rem;font-size:.88rem}}
.side.human {{justify-content:flex-end;border-right:2px solid #cfd6dc;padding-right:.5rem}}
.side.ai {{padding-left:.5rem}}
.side i {{height:.8rem;border-radius:999px;display:block}}
.side.human i {{background:{GREEN}}} .side.ai i {{background:{CORAL}}}
.result {{background:white;border:1px solid #e2eaef;border-radius:1rem;padding:1rem}}
.result h4 {{font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;color:#5c6f7a!important;margin:0;padding:0}}
.results .answer {{font-size:1.7rem!important;font-weight:700;margin:.3rem 0 .6rem;line-height:1.2}}
.results .answer.muted {{color:{GREY};font-size:1.2rem!important}}
.bar {{height:.55rem;background:#e8edf1;border-radius:999px;overflow:hidden}}
.bar i {{display:block;height:100%;border-radius:999px}}
.st-key-q3 {{background:#ffffffe6;border:1px solid #dde7ee;border-radius:1.5rem;padding:1.3rem;
    box-shadow:0 12px 40px #324b6612;margin-top:1rem}}
.st-key-q3 h3 {{font-size:.95rem;margin:.4rem 0 0;padding:0}}
.q3-head {{display:flex;align-items:baseline;gap:.8rem;margin:.6rem 0 0}}
.q3-head .big {{font-size:clamp(1.6rem,2.2vw,2.3rem);font-weight:800;line-height:1.1}}
.q3-head .pct {{font-size:1.3rem;font-weight:700;color:#5c6f7a}}
</style>
""",
    unsafe_allow_html=True,
)

st.title("AI Scanner")
left, right = st.columns([3, 7], gap="medium")
with left, st.container(key="editor"):
    text = st.text_area(
        "Paragraph to scan",
        height=380,
        label_visibility="collapsed",
        placeholder="Paste or write your paragraph here…",
    )
    scan = st.button("Scan")
with right:
    st.markdown(
        f'<section class="panel"><h2>Paragraph details</h2>{details_html(text)}</section>',
        unsafe_allow_html=True,
    )

if scan and not text.strip():
    left.warning("Enter a paragraph before scanning.")
elif scan:
    st.session_state["scanned"] = (
        text  # keep the results when another widget (Q3 detector) reruns the page
    )

scanned = st.session_state.get("scanned")
if scanned:
    with st.spinner("Scanning…"):
        clf = load_classifier()
        result = clf.predict(scanned)
        chunks, scores, p_human = word_evidence(clf, scanned)
    is_ai = result["q1_answer"] == "ai"
    cards = [
        result_card(
            "Question 2 · Writing task",
            result["q2_answer"],
            result["q2_confidence"],
            VIOLET,
        ),
    ]  # Question 3 has its own section below
    st.markdown(
        f'<section class="results"><h2>Scan results</h2>{q1_html(scanned, chunks, scores, p_human, is_ai)}'
        f'<div class="results-grid" style="grid-template-columns:1fr">{"".join(cards)}</div></section>',
        unsafe_allow_html=True,
    )
    q3_section(scanned, is_ai)
