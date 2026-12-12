import base64
import hashlib
import io
import re
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd
import matplotlib
import streamlit as st
from wordcloud import WordCloud

from src.ml.classifier import TextClassifier
from src.ml.reading_path import (
    MAX_PARTS,
    N_WORDS,
    NNProbes,
    human_vs_ai,
    stable_turning_points,
    tfidf_reading_paths,
)
from src.viz.reading_figures import (
    HUMAN_AI_COLORS,
    MODEL_COLORS,
    MODEL_ICONS,
    MODEL_ORDER,
    TASK_COLORS,
    TASK_ORDER,
    polygon_figure,
    stream_figure,
)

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
# beige palette: page (deeper), section panels, inner boxes, hairlines, text, muted text, umber accent for buttons
PAGE, PAPER, CARD, LINE = "#E6DFD2", "#F4EFE6", "#FBF8F2", "#DDD3C2"
INK, MUTED, ACCENT, ACCENT_D = "#2F2A23", "#6E6457", "#7A5C3E", "#5F4730"


@st.cache_resource
def load_classifier():
    return TextClassifier()


# Fingerprint of the detector code. It is passed to the cached functions below, so editing src/ml/reading_path.py
# while the app runs starts fresh caches instead of reusing objects built from the old code.
CODE_VERSION = hashlib.md5(Path("src/ml/reading_path.py").read_bytes()).hexdigest()


@st.cache_resource(show_spinner="Loading SmolLM2-360M (first time only)…")
def load_nn_probes(code_version):
    return NNProbes()


@st.cache_data(show_spinner=False)
def load_sig_sample():
    """240 SIG test texts (never used in training), built by demo/make_sig_sample.py."""
    return pd.read_parquet("demo/sig_sample.parquet")


# Detectors: each returns {"c5": ReadingPath, "q3": ReadingPath} for one text, so every figure stays the same when
# you switch. A future model only needs an entry here. The first entry is the default: the TF-IDF baseline is fast,
# slower models come after it. macro-F1 on held-out test sets
# (RESULTS/lr_baseline_summary.csv, RESULTS/probe_smollm2_360m_summary.csv).
DETECTORS = {
    "TF-IDF LR": dict(
        run=lambda text: tfidf_reading_paths(load_classifier(), text),
        icon=":material/text_fields:",
        tag="Baseline · instant",
        note="Baseline. Counts which words and letter patterns appear, then weighs them.",
        scores={
            "Q1": "B-test 0.98 · SIG 0.90",
            "Q2": "B-test 0.73 · SIG 0.66",
            "Q3": "B-test 0.92 · SIG 0.53",
        },
    ),
    "NN probe · SmolLM2": dict(
        run=lambda text: load_nn_probes(CODE_VERSION).reading_paths(text),
        icon=":material/neurology:",
        tag="Neural · ~5 s first time",
        note="Reads the text with a frozen small language model (SmolLM2-360M) and checks what layer 22 is thinking. "
        "Slower: the model loads on first use.",
        scores={
            "Q1": "B-test 0.98 · SIG 0.93",
            "Q2": "B-test 0.77 · SIG 0.70",
            "Q3": "B-test 0.88 · SIG 0.58",
        },
    ),
}


# cache_resource keeps the result object as is (no pickling); code_version drops old results after a code change.
@st.cache_resource(max_entries=32, show_spinner=False)
def reading_paths(detector, text, code_version):
    return DETECTORS[detector]["run"](text)


def remember(text):
    """Add a scanned text to this session's history (newest first, no duplicates, at most 20)."""
    history = [h for h in st.session_state.get("history", []) if h["text"] != text]
    st.session_state["history"] = [dict(text=text, time=datetime.now().strftime("%H:%M"), verdict="")] + history[:19]


def history_label(i):
    h = st.session_state["history"][i]
    words = h["text"].split()
    preview = " ".join(words[:9]) + ("…" if len(words) > 9 else "")
    return f"{h['time']}  ·  {len(words)} words  ·  {h['verdict'] or 'scanned'}  —  {preview}"


def load_history():
    """History menu callback: put the chosen text back in the box and show its results again."""
    i = st.session_state.get("history_pick")
    if i is not None:
        text = st.session_state["history"][i]["text"]
        st.session_state["input_text"] = text
        st.session_state["scanned"] = text
        st.session_state["history_pick"] = None


def pick_random_sig():
    """Button callback: put a random SIG text in the box, remember its true labels, and scan it."""
    row = load_sig_sample().sample(1).iloc[0]
    st.session_state["input_text"] = row["text"]
    st.session_state["scanned"] = row["text"]
    remember(row["text"])
    st.session_state["truth"] = dict(
        text=row["text"], label=row["label"], task=row["task"], model=row["model"]
    )


def sliding_switch_css(key, tags):
    """Detector switch: one card per option (name + a short tag under it). The umber highlight slides to the chosen
    card (pure CSS, one rule per option); unchosen cards darken on hover so they read as buttons. While the bar floats
    at the bottom (class .floating, see FLOAT_JS) the tags are hidden to keep it small."""
    n = len(tags)
    group = f'.st-key-{key} [data-testid="stButtonGroup"] > div:has(> button)'
    chosen = ':is([data-selected],[aria-checked="true"],[aria-pressed="true"],[kind="segmented_controlActive"])'
    slide = "".join(
        f"{group}:has(> button:nth-of-type({i + 1}){chosen})::before {{transform:translateX(calc({i} * (100% + .5rem)))}}"
        for i in range(n)
    )
    tag_rules = "".join(
        f'{group} > button:nth-of-type({i + 1})::after {{content:"{t}"}}' for i, t in enumerate(tags)
    )
    return f"""<style>
{group} {{position:relative;display:grid!important;grid-template-columns:repeat({n},minmax(0,1fr));gap:.5rem;
    padding:.3rem;width:min(100%,38rem);background:#EAE3D6;border-radius:12px}}
{group}::before {{content:"";position:absolute;top:.3rem;bottom:.3rem;left:.3rem;
    width:calc((100% - .6rem - {n - 1} * .5rem) / {n});border-radius:9px;background:{ACCENT};
    box-shadow:0 2px 6px #3b2a1a33;transition:transform .4s cubic-bezier(.65,0,.35,1);z-index:0}}
{slide}
{group} > button {{position:relative;z-index:1;margin:0!important;display:flex!important;flex-direction:column;
    align-items:center;justify-content:center;gap:.1rem;min-height:3.8rem;padding:.5rem 1rem .5rem 2.3rem!important;
    border:0!important;border-radius:9px!important;background:transparent!important;color:{INK}!important;
    font-weight:700;font-size:1rem;cursor:pointer;box-shadow:none!important;
    transition:background .25s ease,color .25s ease}}
{group} > button::after {{display:block;font-size:.74rem;font-weight:600;opacity:.75}}
{tag_rules}
{group} > button:not({chosen}):hover {{background:#DED5C5!important}}
{group} > button:focus-visible {{outline:2px solid {ACCENT_D}!important;outline-offset:2px}}
{group} > button{chosen} {{color:white!important;cursor:default}}
{group} > button{chosen}::before {{content:"✓";position:absolute;left:.8rem;top:50%;transform:translateY(-50%);
    width:1.2rem;height:1.2rem;border-radius:50%;background:white;color:{ACCENT};font-size:.75rem;font-weight:900;
    display:grid;place-items:center}}
{group} > button:not({chosen})::before {{content:"";position:absolute;left:.8rem;top:50%;transform:translateY(-50%);
    width:1rem;height:1rem;border-radius:50%;border:2px solid #B9AC97}}
.st-key-detector_bar {group} > button {{transition:background .25s ease,color .25s ease,min-height .35s ease}}
.st-key-detector_bar.floating {group} > button {{min-height:2.6rem}}
.st-key-detector_bar.floating {group} > button::after {{display:none}}
@media (prefers-reduced-motion:reduce) {{{group}::before {{transition:none}}}}
</style>"""


def section_head(number, title, color, right="", flag=""):
    """Numbered title shared by the three question sections; the likely-human `flag` and the SIG label chip
    (`right`) sit at the right end of the row."""
    return (
        f'<div class="qtitle"><span class="qnum" style="background:{color}">{number}</span>'
        f'<h2>{title}</h2><div class="qright">{flag}{right}</div></div>'
    )


def human_flag(p_human, note):
    """Amber badge beside the Q2/Q3 title when Q1 already says the text is likely human."""
    return (
        f'<div class="hflag"><span class="hdot"></span><div><b>Likely human-written · human {p_human:.0%}</b>'
        f"<small>{note}</small></div></div>"
    )


class _Shifted:
    """A regex match moved by `offset` characters, so a part's word matches point into the full text."""

    def __init__(self, match, offset):
        self.match, self.offset = match, offset

    def group(self):
        return self.match.group()

    def start(self):
        return self.match.start() + self.offset

    def end(self):
        return self.match.end() + self.offset


def word_evidence_parts(clf, text, n_words=N_WORDS, max_parts=MAX_PARTS):
    """The classmate's word_evidence, run on every 150-word part, so every word gets a colour (not only the first 150).
    p_human is the word-weighted average over parts, the same rule the detectors use."""
    matches = list(re.finditer(r"\S+", text))[: n_words * max_parts]
    chunks, scores, p_humans, sizes = [], [], [], []
    for k in range(0, len(matches), n_words):
        part = matches[k : k + n_words]
        start = part[0].start()
        c, sc, ph = word_evidence(clf, text[start : part[-1].end()])
        chunks += [_Shifted(m, start) for m in c]
        scores += sc
        p_humans.append(ph)
        sizes.append(len(c))
    return chunks, scores, float(np.average(p_humans, weights=sizes))


def logo(model, size="1.1rem"):
    """A model's logo as an <img>; the name stays in the tooltip and alt text."""
    return (
        f'<img class="logo" src="{MODEL_ICONS[model]}" alt="{model}" title="{model}" '
        f'style="width:{size};height:{size}">'
    )


def answer_banner(answer, pct, color, final, order, colors, extra="", icons=False):
    """Big answer with its probability, then every class as a small chip, highest first. With icons=True (Q3) each
    model's logo stands in front of its name in place of the colour dot."""
    chips = "".join(
        f'<span class="mchip" style="--m:{colors[c]}">{logo(c) if icons else "<i></i>"}{c}<b>{final[c]:.0%}</b></span>'
        for c in sorted(order, key=lambda c: -final[c])
    )
    big = (logo(answer, "2.4rem") if icons else "") + escape(answer.upper())
    return (
        f'<div class="answer-bar"><div class="ans-head" style="--m:{color}"><span class="big">{big}'
        f'</span><span class="pct">{pct:.0%}</span></div><div class="mchips">{chips}</div>{extra}</div>'
    )


def truth_chip(question, predicted, scanned):
    """For a Random SIG text: its real label, ticked when the detector agrees."""
    truth = st.session_state.get("truth")
    if not truth or truth["text"] != scanned:
        return ""
    real = {
        1: "AI" if truth["label"] == "ai" else "human",
        2: truth["task"],
        3: truth["model"] or "human-written",
    }[question]
    ok = real == predicted
    shown = (logo(real) if question == 3 and real in MODEL_ICONS else "") + f"<b>{real}</b>"
    return f'<span class="truth {"ok" if ok else "bad"}">SIG label: {shown} {"✓" if ok else "✗"}</span>'


# Makes the detector bar stick to the top of the window as soon as its own place reaches the top edge, where CSS
# shrinks it into a small frosted-glass bar.
# Runs in a 1-pixel st.iframe (same origin as the app, hidden by CSS) and works on the parent page: it toggles
# .floating on the bar and .dbar-float on <body> (the fade layer), and keeps the bar's place with min-height so the
# page does not jump. Each new copy of the script removes the listeners of the previous one.
FLOAT_JS = """<script>
(function () {
  const P = window.parent, doc = P.document;
  if (P.__dbarOff) { try { P.__dbarOff(); } catch (e) {} }
  function sync() {
    const wrap = doc.querySelector('.st-key-dbar_wrap');
    const bar = wrap && wrap.querySelector('.st-key-detector_bar');
    if (!bar) { doc.body.classList.remove('dbar-float'); return; }
    const floating = bar.classList.contains('floating');
    if (!floating) wrap.dataset.h = wrap.offsetHeight;
    const box = wrap.getBoundingClientRect();
    // the floating bar keeps the exact width and centre of its place, so nothing moves sideways
    bar.style.setProperty('--dbar-cx', (box.left + box.width / 2) + 'px');
    bar.style.setProperty('--dbar-w', box.width + 'px');
    const past = box.top < 13;  // 13px = the bar's fixed top (.8rem)
    if (past !== floating) {
      wrap.style.minHeight = past ? wrap.dataset.h + 'px' : '';
      bar.classList.toggle('floating', past);
    }
    doc.body.classList.toggle('dbar-float', past);
  }
  doc.addEventListener('scroll', sync, {capture: true, passive: true});
  P.addEventListener('resize', sync);
  const timer = setInterval(sync, 700);
  P.__dbarOff = function () {
    doc.removeEventListener('scroll', sync, {capture: true});
    P.removeEventListener('resize', sync);
    clearInterval(timer);
  };
  sync();
})();
</script>"""


def detector_bar(scanned):
    """Bar above the results: one switch for all three questions. It sits in place first and floats at the top of
    the window after it scrolls away (FLOAT_JS)."""
    names = list(DETECTORS)
    st.markdown(sliding_switch_css("detector", [DETECTORS[d]["tag"] for d in names]), unsafe_allow_html=True)
    truth = st.session_state.get("truth")
    sig = (
        '<span class="sigtag">SIG test text · never seen in training</span>'
        if truth and truth["text"] == scanned
        else ""
    )
    with st.container(key="dbar_wrap"), st.container(key="detector_bar"):
        st.markdown(
            '<div class="dkicker"><b>Choose a detector</b> — every answer below updates</div>',
            unsafe_allow_html=True,
        )
        detector = (
            st.segmented_control(
                "Detector",
                names,
                default=names[0],
                key="detector",
                format_func=lambda d: f"{DETECTORS[d]['icon']} {d}",
                label_visibility="collapsed",
            )
            or names[0]
        )
        st.markdown(
            f'<div class="dnote"><p>{DETECTORS[detector]["note"]}</p>{sig}</div>',
            unsafe_allow_html=True,
        )
    return detector


def nn_verdict_html(p_human, is_ai):
    """Question 1 verdict card for detectors without word-level evidence (same look as the TF-IDF card)."""
    p_ai = 1 - p_human
    color = CORAL if is_ai else GREEN
    verdict = "Likely AI-written" if is_ai else "Likely human-written"
    return f"""
<div class="q1 single"><div class="verdict" style="--c:{color}">
  <div class="head"><div class="vring" style="--p:{100 * p_ai:.1f}%"><b>{p_ai:.0%}<span>AI</span></b></div>
    <div><div class="big">{verdict}</div>
    <div class="kicker"><span style="color:{GREEN}">Human {p_human:.0%}</span> ·
    <span style="color:{CORAL}">AI {p_ai:.0%}</span></div></div></div>
  <small>The verdict is AI when any of the four AI writing tasks is more likely than "human" (same rule as the
  evaluation). Word-by-word colouring is only shown for TF-IDF: single tokens inside the language model are too
  noisy to colour honestly, so the reading path on the right shows how the verdict forms instead.</small>
</div></div>"""


def q1_section(detector, scanned, c5, is_ai):
    p_human = c5.final()["human"]
    with st.container(key="q1"):
        st.markdown(
            section_head(
                1,
                "AI or human?",
                CORAL if is_ai else GREEN,
                right=truth_chip(1, "AI" if is_ai else "human", scanned),
            ),
            unsafe_allow_html=True,
        )
        stream = stream_figure(
            human_vs_ai(c5), ["human", "AI"], HUMAN_AI_COLORS, height=330
        )
        if detector == "TF-IDF LR":
            clf = load_classifier()
            chunks, scores, p_human_words = word_evidence_parts(clf, scanned)
            st.markdown(
                q1_html(scanned, chunks, scores, p_human_words, is_ai),
                unsafe_allow_html=True,
            )
            with st.container(key="card_q1_stream"):
                st.markdown(
                    "<h3>How the verdict forms while reading</h3>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    stream,
                    width="stretch",
                    theme=None,
                    config={"displayModeBar": False},
                )
        else:
            left_col, right_col = st.columns([1, 1.4], gap="medium")
            with left_col:
                st.markdown(nn_verdict_html(p_human, is_ai), unsafe_allow_html=True)
            with right_col, st.container(key="card_q1_stream"):
                st.markdown(
                    "<h3>How the verdict forms while reading</h3>",
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    stream,
                    width="stretch",
                    theme=None,
                    config={"displayModeBar": False},
                )


def q2_section(detector, scanned, c5, is_ai):
    final = c5.final()
    tasks = [t for t in TASK_ORDER if t != "human"]
    answer = max(
        tasks, key=final.get
    )  # same rule as the evaluation: best of the four AI tasks
    with st.container(key="q2"):
        st.markdown(
            section_head(
                2,
                "Which writing task?",
                VIOLET,
                right=truth_chip(2, answer, scanned),
                flag="" if is_ai else human_flag(final["human"], "The task below is the most likely AI task, for reference only."),
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            answer_banner(
                answer,
                final[answer],
                TASK_COLORS[answer],
                final,
                TASK_ORDER,
                TASK_COLORS,
            ),
            unsafe_allow_html=True,
        )
        left_col, right_col = st.columns([1, 1], gap="medium")
        with left_col, st.container(key="card_q2_poly"):
            st.markdown(
                "<h3>Where the text lands among the five classes</h3>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                polygon_figure(c5, TASK_ORDER, TASK_COLORS, height=420),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            st.caption(
                "Corners go from no AI (human) to all AI (scratch). The line is the path while reading."
            )
        with right_col, st.container(key="card_q2_bars"):
            bars = "".join(
                f'<div class="tbar"><span style="color:{TASK_COLORS[t]}">{t}</span><div class="bar"><i style="width:'
                f'{100 * final[t]:.1f}%;background:{TASK_COLORS[t]}"></i></div><b>{final[t]:.0%}</b></div>'
                for t in TASK_ORDER
            )
            st.markdown(
                f"<h3>All five classes</h3>{bars}<small>Probabilities of the 5-class model (human plus the four AI "
                f"tasks); they add up to 100%. The task answer ignores the human bar.</small>",
                unsafe_allow_html=True,
            )


def q3_section(detector, scanned, q3, is_ai, c5_human=0.0):
    final = q3.final()
    model = max(final, key=final.get)
    changes = " → ".join(
        f'{logo(m, "1.05rem")}<b style="color:{MODEL_COLORS[m]}">{m}</b> (word {i + 1})'
        for i, m in stable_turning_points(q3)
    )
    legend = "".join(
        f'<span style="color:{MODEL_COLORS[m]}">{logo(m, "1.15rem")}{m}</span>' for m in MODEL_ORDER
    )
    with st.container(key="q3"):
        st.markdown(
            section_head(
                3,
                "Which AI wrote it?",
                ACCENT,
                right=truth_chip(3, model, scanned),
                flag="" if is_ai else human_flag(c5_human, "Read the answer as “if an AI wrote it, which one is it closest to?”"),
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            answer_banner(
                model,
                final[model],
                MODEL_COLORS[model],
                final,
                MODEL_ORDER,
                MODEL_COLORS,
                icons=True,
            )
            + f"<small class=\"path\">Answer while reading: {changes}. Read {len(q3.words)} words. Probabilities are often "
            f"over-confident.</small>",
            unsafe_allow_html=True,
        )
        left_col, right_col = st.columns([1, 1], gap="medium")
        with left_col, st.container(key="card_q3_hex"):
            st.markdown("<h3>Where the text lands</h3>", unsafe_allow_html=True)
            st.plotly_chart(
                polygon_figure(q3, MODEL_ORDER, MODEL_COLORS, icons=MODEL_ICONS),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            st.caption(
                "Each corner is a model; the closer the star, the more the detector leans that way. "
                "The line is the path while reading. Hover a dot for the words read so far."
            )
        with right_col, st.container(key="card_q3_stream"):
            st.markdown(
                "<h3>How the answer forms, word by word</h3>", unsafe_allow_html=True
            )
            st.plotly_chart(
                stream_figure(q3, MODEL_ORDER, MODEL_COLORS, icons=MODEL_ICONS),
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )
            st.markdown(f'<div class="ilegend">{legend}</div>', unsafe_allow_html=True)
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
    # one square per word, in the order the words appear in the text; hover shows the word
    dots = "".join(
        f'<i class="{"ai" if s > calm else "human" if s < -calm else "calm"}" title="{escape(m.group())}"></i>'
        for m, s in zip(chunks, scores)
    )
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
    <small class="wnote">One square per word, in reading order (left to right, row by row). Hover a square to see the word.</small>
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


CLOUD_FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
CLOUD_SHADES = ["#4E3A27", "#6B5038", "#8A6A4B", "#A88A68", "#C2A988"]  # umber family, darkest = most used


@st.cache_data(show_spinner=False, max_entries=64)
def word_cloud_uri(freqs):
    """Word cloud picture (the `wordcloud` package) for ((word, count), ...), as a PNG data URI. Bigger = used
    more; the five most used words get the darkest shade."""
    rank = {w: r for r, (w, _) in enumerate(freqs)}
    cloud = WordCloud(
        width=760, height=300, scale=2, mode="RGBA", background_color=None, font_path=CLOUD_FONT,
        prefer_horizontal=0.85, relative_scaling=0.45, min_font_size=9, margin=4, random_state=7,
        color_func=lambda word, **_: CLOUD_SHADES[min(rank[word] // 5, len(CLOUD_SHADES) - 1)],
    ).generate_from_frequencies(dict(freqs))
    buf = io.BytesIO()
    cloud.to_image().save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def glance_html(text):
    """'All at a glance' panel beside the text box: counts, a key-word cloud and four small measures of how the text is
    built. Before anything is typed every figure is a dash."""
    labels = ("paragraphs", "sentences / lines", "words", "unique words")
    titles = ("Vocabulary richness", "Sentence rhythm", "Word length mix", "Sentence sizes")
    words = re.findall(WORD, text.casefold())

    def panel(counts, cloud, blocks):
        stats = "".join(f'<div class="stat"><b>{n}</b>{label}</div>' for n, label in zip(counts, labels))
        cards = "".join(f'<div class="gcard"><h3>{t}</h3>{b}</div>' for t, b in zip(titles, blocks))
        return (
            f'<section class="glance"><h2>All at a glance</h2><div class="stats">{stats}</div>'
            f'<div class="gcard cloudcard"><h3>Key words</h3><div class="cloud">{cloud}</div></div>'
            f'<div class="ggrid">{cards}</div></section>'
        )

    if not words:
        dash = '<span class="dash">–</span>'
        return panel(["–"] * 4, dash, [dash] * 4)

    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    # Sentence ends or line breaks both close a unit, so poems and lists are measured per line.
    units = re.split(r"[!?]+|(?<!\d)\.+|\.+(?!\d)|\n", text)
    lengths = [n for part in units if (n := len(re.findall(WORD, part)))]
    content = [w for w in words if w not in STOPWORDS and len(w) > 1]
    counts = [len(paragraphs), len(lengths), len(words), len(set(words))]

    # Word cloud of the 60 most used meaningful words (filler words like "the" are left out).
    top = tuple(Counter(content).most_common(60))
    cloud = (
        f'<img class="wcloud" src="{word_cloud_uri(top)}" alt="Word cloud of the most used words">'
        if top
        else '<span class="dash">–</span>'
    )

    richness = 100 * len(set(content)) / len(content) if content else 0
    r_label, r_color = grade(
        richness, 70, 50, [("Varied", GREEN), ("Balanced", AMBER), ("Repetitive", CORAL)]
    )
    rich = (
        f'<div class="gnum"><b>{richness:.0f}%</b><span class="pill" style="background:{r_color}">{r_label}</span>'
        f'</div><div class="bar"><i style="width:{richness:.1f}%;background:{r_color}"></i></div>'
        "<small>meaningful words used once</small>"
    )

    avg = mean(lengths)
    spread = pstdev(lengths) / avg
    if len(lengths) < 3:
        v_label, v_color = "Too short to judge", GREY
    else:
        v_label, v_color = grade(
            spread, 0.5, 0.25, [("Varied", GREEN), ("Moderate", AMBER), ("Even", CORAL)]
        )
    shown = lengths[:40]
    peak = max(max(shown), avg)
    bars = "".join(
        f'<i style="height:{100 * n / peak:.1f}%" title="#{i}: {n} words"></i>' for i, n in enumerate(shown, 1)
    )
    rhythm = (
        f'<div class="gnum"><span class="pill" style="background:{v_color}">{v_label}</span>'
        f'<small>avg {avg:.1f} words</small></div>'
        f'<div class="rhythm">{bars}<em style="bottom:{100 * avg / peak:.1f}%"></em></div>'
    )

    groups = Counter("short" if len(w) <= 3 else "medium" if len(w) <= 6 else "long" for w in words)
    shares = {k: 100 * groups[k] / len(words) for k in ("short", "medium", "long")}
    mix = (
        '<div class="mix">'
        + "".join(f'<i class="{k}" style="width:{v:.2f}%"></i>' for k, v in shares.items())
        + '</div><div class="legend">'
        + "".join(
            f'<span><i class="{k}"></i>{k.title()} ({span}) <b>{shares[k]:.0f}%</b></span>'
            for k, span in (("short", "1–3"), ("medium", "4–6"), ("long", "7+"))
        )
        + "</div>"
    )

    sizes = [
        ("Short", "1–8", "#f2b880", sum(n <= 8 for n in lengths)),
        ("Medium", "9–20", "#e0675a", sum(8 < n <= 20 for n in lengths)),
        ("Long", "21+", "#8e2c48", sum(n > 20 for n in lengths)),
    ]
    size_bar = (
        '<div class="mix">'
        + "".join(
            f'<i style="width:{100 * c / len(lengths):.2f}%;background:{col}"></i>' for _, _, col, c in sizes
        )
        + '</div><div class="legend">'
        + "".join(
            f'<span><i style="background:{col}"></i>{name} ({span}) <b>{c}</b></span>'
            for name, span, col, c in sizes
        )
        + "</div>"
    )
    return panel(counts, cloud, [rich, rhythm, mix, size_bar])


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
/* title font (needs internet; falls back to Source Sans Pro); @import must stay the first rule */
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,800&display=swap');
header, footer {{visibility:hidden}}
.stApp {{background:{PAGE};color:#2F2A23}}
.stMainBlockContainer {{max-width:none!important;padding:clamp(2rem,6vh,4rem) clamp(.85rem,1.6vw,2rem)!important}}
h1, h2, h3, h4 {{color:#2F2A23!important}}
small {{color:#6E6457;font-size:.8rem;line-height:1.4;display:block;margin-top:.6rem}}
.pill {{color:white;font-size:.72rem;font-weight:600;padding:.15rem .6rem;border-radius:999px}}
.short {{background:#9fd3c7}} .medium {{background:{VIOLET}}} .long {{background:#2b2d6e}}
.q1 {{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:1rem;align-items:stretch}}
.q1 > div {{background:{CARD};border:1px solid {LINE};border-radius:1rem;padding:1.4rem}}
.q1 h3 {{font-size:.85rem;margin:1rem 0 .45rem;padding:0;color:#6E6457!important}}
.q1 .heat h3, .q1 .duel h3 {{margin-top:0}}
@media (max-width:1200px) {{.q1, .results-grid {{grid-template-columns:1fr}}}}
.kicker {{font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;color:#6E6457}}
.verdict {{border-top:6px solid var(--c)!important}}
.verdict .head {{display:flex;align-items:center;gap:1rem}}
.verdict .big {{font-size:clamp(1.4rem,1.9vw,2rem);font-weight:800;color:var(--c);margin:.15rem 0;line-height:1.1}}
.vring {{flex:none;width:5.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;
    background:conic-gradient({CORAL} var(--p),{GREEN} 0)}}
.vring b {{width:74%;aspect-ratio:1;border-radius:50%;background:{CARD};display:grid;place-content:center;
    text-align:center;font-size:1.2rem;line-height:1;color:#2F2A23}}
.vring span {{font-size:.6rem;font-weight:600;color:#6E6457}}
.waffle {{display:flex;flex-wrap:wrap;gap:3px}}
.waffle i, .key i {{width:.6rem;height:.6rem;border-radius:2px;display:inline-block}}
.waffle .ai, .key .ai, .tag.ai {{background:{CORAL}}} .waffle .human, .key .human, .tag.human {{background:{GREEN}}}
.waffle .calm, .key .calm {{background:#dfe5ea}}
.key {{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.3rem .8rem;font-size:.78rem;
    color:#6E6457;margin-top:.4rem;font-weight:600}}
.key span {{display:flex;align-items:center;gap:.3rem}}
.tug {{display:flex;height:1.3rem;border-radius:999px;overflow:hidden;gap:3px}}
.tug.thin {{height:.6rem}}
.tags {{display:flex;flex-wrap:wrap;gap:.35rem}}
.tag {{color:white;font-size:.8rem;font-weight:600;padding:.15rem .65rem;border-radius:999px}}
.scale {{display:flex;align-items:center;gap:.6rem;font-size:.75rem;color:#6E6457;margin-bottom:.6rem}}
.scale i {{flex:0 1 12rem;height:.5rem;border-radius:999px;
    background:linear-gradient(90deg,rgba(47,158,119,.7),#f1f3f5,rgba(224,103,90,.7))}}
.heat-text {{line-height:1.95;font-size:.93rem;color:#2F2A23;max-height:22rem;overflow-y:auto;padding-right:.4rem}}
.heat-text span {{border-radius:.35rem;padding:.1rem .18rem}}
.heat-text .br {{color:#b3bcc4;font-weight:400}}
.heat-text .unread {{color:#a5adb5;background:none}}
.q1 .sheat {{display:grid;grid-template-columns:1fr;gap:1.2rem}}
.sheat h3 {{margin-top:0!important}}
.hgrid {{max-height:19rem;overflow-y:auto;display:grid;gap:3px;padding-right:.4rem}}
.hrow {{display:grid;grid-template-columns:1.6rem calc(var(--n) * (.8rem + 2px)) 1.1rem minmax(0,1fr);
    gap:.6rem;align-items:center}}
.hnum {{font-size:.7rem;color:#8a96a3;text-align:right}}
.cells {{display:flex;gap:2px}}
.cells i {{flex:none;width:.8rem;height:1rem;border-radius:2px}}
.hmean {{width:1.1rem;height:1.1rem;border-radius:4px;outline:1px solid {CARD}}}
.hsnip {{font-size:.8rem;color:#6E6457;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}}
.picks {{display:flex;flex-direction:column;gap:.8rem;justify-content:center}}
.pick {{border-radius:.8rem;padding:.8rem 1rem;border-left:5px solid}}
.pick.ai {{background:#fdeeec;border-color:{CORAL}}} .pick.human {{background:#e8f6f0;border-color:{GREEN}}}
.pick .quote {{font-size:.92rem;color:#2F2A23;margin-top:.3rem;font-style:italic}}
@media (max-width:1200px) {{.q1 .sheat {{grid-template-columns:1fr}}}}
.duel-row {{display:grid;grid-template-columns:1fr 1fr;align-items:center}}
.duel-row.head {{font-size:.75rem;font-weight:700;margin-bottom:.4rem}}
.duel-row.head .human {{color:{GREEN}}} .duel-row.head .ai {{color:{CORAL}}}
.side {{display:flex;align-items:center;gap:.45rem;min-height:1.7rem;font-size:.88rem}}
.side.human {{justify-content:flex-end;border-right:2px solid #D9CFBE;padding-right:.5rem}}
.side.ai {{padding-left:.5rem}}
.side i {{height:.8rem;border-radius:999px;display:block}}
.side.human i {{background:{GREEN}}} .side.ai i {{background:{CORAL}}}
.bar {{height:.55rem;background:#EAE3D6;border-radius:999px;overflow:hidden}}
.bar i {{display:block;height:100%;border-radius:999px}}
.stMainBlockContainer h1 {{font-size:clamp(2.2rem,3.2vw,3.1rem)!important;letter-spacing:-.02em}}
.truth {{display:inline-block;margin-top:.7rem;font-size:.85rem;padding:.25rem .8rem;border-radius:999px}}
.truth.ok {{background:#e3f4ec;color:#1f7a5a}} .truth.bad {{background:#fdeceb;color:#b0453a}}
.flag {{background:#fff6e5;border:1px solid #f2d39b;border-left:5px solid {AMBER};border-radius:.8rem;
    padding:.7rem 1rem;margin-bottom:.8rem;color:#5a4636;font-size:.92rem}}
.q1.single {{grid-template-columns:1fr;height:100%}}
.tbar .bar {{height:.8rem}}
.tbar b {{text-align:right;color:#2F2A23;font-size:1.05rem}}
.ans-head {{display:flex;align-items:baseline;gap:.7rem;padding-left:.8rem;border-left:6px solid var(--m)}}
.ans-head .big {{font-size:clamp(1.8rem,2.5vw,2.6rem);font-weight:800;line-height:1.05;color:var(--m)}}
.ans-head .pct {{font-size:clamp(1.4rem,1.8vw,1.9rem);font-weight:800;color:white;background:var(--m);
    padding:.05rem .6rem;border-radius:.6rem}}
.mchips {{display:flex;flex-wrap:wrap;gap:.4rem}}
.mchip {{display:inline-flex;align-items:center;gap:.4rem;font-size:.85rem;padding:.25rem .65rem;border-radius:999px;
    background:color-mix(in srgb,var(--m) 12%,{CARD});color:#2F2A23;border:1px solid color-mix(in srgb,var(--m) 35%,{CARD})}}
.mchip i {{width:.6rem;height:.6rem;border-radius:50%;background:var(--m)}}
.mchip b {{color:var(--m)}}
[class*="st-key-card_"] h3, .st-key-q1 h3 {{font-size:1rem!important;margin:.2rem 0 0!important;padding:0!important}}
/* --- layout: cream panels, roomy spacing --- */
.stMainBlockContainer {{max-width:1500px!important;margin:0 auto}}
.st-key-q1, .st-key-q2, .st-key-q3 {{background:{PAPER};border:1px solid {LINE};border-radius:1.6rem;
    padding:2rem 2.2rem;box-shadow:0 12px 40px #3a33260f;margin-top:.6rem}}
[class*="st-key-card_"] {{background:{CARD};border:1px solid {LINE};border-radius:1.1rem;padding:1.4rem 1.5rem}}
.answer-bar {{display:flex;flex-wrap:wrap;align-items:center;gap:.8rem 1.6rem;background:{CARD};
    border:1px solid {LINE};border-radius:1.1rem;padding:1.2rem 1.5rem}}
.answer-bar + small {{margin-top:.9rem}}
.tbar {{display:grid;grid-template-columns:5.5rem 1fr 3rem;align-items:center;gap:.8rem;margin:1.5rem 0;
    font-size:1rem;font-weight:700}}
.flag {{margin-bottom:1rem!important}}
.q1 {{gap:1.4rem!important}}
.mchip {{padding:.3rem .75rem!important}}
/* breathing room between the blocks inside each section (the keyed container is the flex column) */
.st-key-q1, .st-key-q2, .st-key-q3 {{gap:1.7rem!important}}
[class*="st-key-card_"] {{gap:.9rem!important}}
.flag {{margin-bottom:1.2rem!important}}
.answer-bar + small {{display:block;margin-top:1.1rem!important}}
.wnote {{margin-top:.5rem!important}}
.waffle i {{cursor:help}}
/* title: Bricolage Grotesque (Google Fonts, @import at the top of this block), centred, with room below it */
.apptitle {{display:block;width:100%;text-align:center!important;
    font-family:"Bricolage Grotesque","Source Sans Pro",sans-serif!important;font-optical-sizing:auto;
    font-size:clamp(2.8rem,4.2vw,4.2rem)!important;font-weight:800!important;line-height:1!important;
    color:#2F2A23;letter-spacing:-.035em;margin:0 0 1.6rem!important;padding:0!important}}
/* the page's scroll area (stMain, tabindex=0) drew a dark 3px focus frame around everything after a key press */
[data-testid="stMain"]:focus, [data-testid="stMain"]:focus-visible {{outline:none!important}}
/* ===== beige family: deeper page, beige boxes, umber buttons ===== */
.stApp {{background:{PAGE};color:{INK}}}
h1, h2, h3, h4 {{color:{INK}!important}}
small {{color:{MUTED}}}
.kicker {{color:{MUTED}}}
.stMainBlockContainer > div > div {{gap:1.4rem}}
/* top row: text box on the left, All at a glance on the right. The row fills the first screen (so the detector
   switch below is only seen after scrolling) and both panels are equally tall; the text box takes the spare height */
[data-testid="stHorizontalBlock"]:has(.st-key-editor) {{min-height:calc(100vh - 14rem);align-items:stretch}}
[data-testid="stColumn"]:has(.st-key-editor), [data-testid="stColumn"]:has(.glance) {{display:flex;flex-direction:column}}
[data-testid="stColumn"]:has(.st-key-editor) div:has(.st-key-editor),
[data-testid="stColumn"]:has(.glance) div:has(.glance) {{flex:1 1 auto;display:flex;flex-direction:column}}
.st-key-editor, .glance {{flex:1 1 auto}}
[data-testid="stMarkdownContainer"]:has(> .glance) {{margin-bottom:0!important}}
.glance .cloudcard {{flex:1 1 auto;display:flex;flex-direction:column}}
.glance .cloudcard .cloud {{flex:1 1 auto}}
.st-key-editor div:has(textarea) {{flex:1 1 auto;display:flex;flex-direction:column;min-height:0}}
.st-key-editor textarea {{flex:1 1 auto;height:auto!important;min-height:16rem}}
.st-key-editor, .glance {{background:{PAPER};border:1px solid {LINE};padding:1.3rem 1.4rem!important;
    box-shadow:0 1px 2px #3b2a1a0f}}
.st-key-editor {{gap:.8rem!important}}
.st-key-editor [data-testid="stTextAreaRootElement"] {{border:1px solid {LINE}!important;overflow:hidden;
    background:{CARD}!important;box-shadow:none!important;outline:none!important}}
.st-key-editor [data-testid="stTextAreaRootElement"]:focus-within {{border-color:{ACCENT}!important;
    box-shadow:0 0 0 3px #7A5C3E22!important}}
.st-key-editor [data-baseweb="textarea"], .st-key-editor [data-baseweb="textarea"] > div,
.st-key-editor textarea {{border:0!important;background:{CARD}!important;box-shadow:none!important;outline:none!important}}
.st-key-editor textarea {{color:{INK}!important;font-size:1.02rem;line-height:1.6}}
.st-key-editor_buttons {{gap:.6rem}}
.st-key-editor_buttons button {{padding:.35rem 1.2rem;font-weight:600;box-shadow:none!important}}
.st-key-scan button {{background:{ACCENT}!important;color:white!important;border:1px solid {ACCENT}!important}}
.st-key-scan button:hover {{background:{ACCENT_D}!important;border-color:{ACCENT_D}!important}}
.st-key-random button {{background:{CARD}!important;color:{ACCENT_D}!important;border:1px solid #CDBEA6!important}}
.st-key-random button:hover {{background:#F1EADD!important;border-color:{ACCENT}!important}}
.st-key-editor button:focus-visible {{outline:2px solid {ACCENT_D}!important;outline-offset:2px}}
.st-key-history_pick [data-baseweb="select"] > div {{background:{CARD};border:1px solid {LINE};font-size:.9rem}}
.glance {{display:flex;flex-direction:column;gap:.8rem}}
.glance h2 {{font-size:1.2rem!important;margin:0!important;padding:0!important}}
.stats {{display:grid;grid-template-columns:repeat(4,1fr);background:{CARD};border:1px solid {LINE};overflow:hidden}}
.stat {{padding:.55rem .9rem;font-size:.78rem;color:{MUTED}}}
.stat + .stat {{border-left:1px solid {LINE}}}
.stat b {{display:block;font-size:1.35rem;color:{INK};line-height:1.2;font-variant-numeric:tabular-nums}}
.gcard {{background:{CARD};border:1px solid {LINE};padding:.8rem 1rem}}
.gcard h3 {{font-size:.85rem!important;margin:0 0 .45rem!important;padding:0!important;color:{MUTED}!important;
    font-weight:600}}
.cloud {{display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:0 .65rem;line-height:1.15;
    min-height:7.5rem;padding:.2rem .4rem}}
.wcloud {{display:block;width:100%;height:auto;max-height:clamp(7rem,100vh - 43rem,15rem);object-fit:contain}}
.dash {{color:#B9AC97;font-size:1.4rem;font-weight:600}}
.ggrid {{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem}}
.gnum {{display:flex;align-items:center;gap:.6rem;margin-bottom:.45rem}}
.gnum b {{font-size:1.35rem;color:{INK};font-variant-numeric:tabular-nums}}
.gcard small {{margin:.35rem 0 0;font-size:.74rem}}
.gnum small {{margin:0}}
.gcard .bar {{height:.45rem;background:#EAE3D6}}
.mix {{display:flex;height:.75rem;overflow:hidden;margin:.2rem 0 .5rem;border-radius:4px}}
.short {{background:#9fd3c7}} .medium {{background:{VIOLET}}} .long {{background:#2b2d6e}}
.legend {{display:flex;flex-wrap:wrap;gap:.2rem .8rem;font-size:.74rem;color:{MUTED}}}
.legend span {{display:flex;align-items:center;gap:.3rem}}
.legend i {{width:.6rem;height:.6rem;border-radius:2px;display:inline-block}}
.legend b {{color:{INK}}}
.rhythm {{position:relative;height:3.2rem;display:flex;align-items:end;gap:2px;border-bottom:1px solid #CDBEA6}}
.rhythm i {{flex:1;max-width:1.2rem;min-height:2px;border-radius:2px 2px 0 0;background:{VIOLET}}}
.rhythm em {{position:absolute;left:0;right:0;border-top:1.5px dashed {INK};pointer-events:none}}
@media (max-width:1100px) {{.ggrid {{grid-template-columns:1fr}} .stats {{grid-template-columns:repeat(2,1fr)}}}}
/* detector bar: in place first; floats at the top with a frosted-glass look once scrolled past (FLOAT_JS) */
.st-key-dbar_js {{position:absolute!important;width:0;height:0;overflow:hidden}}
.st-key-dbar_wrap {{align-self:center;width:min(100%,44rem);margin:4rem auto 2rem}}
/* a deeper beige band with a soft shadow, so it reads as a control and not as one more panel */
.st-key-detector_bar {{width:100%;background:#D8CCB6;border:1px solid #C5B59A;padding:1rem 1.3rem;align-items:center;
    gap:.5rem!important;text-align:center;box-shadow:0 8px 22px #3b2a1a26,inset 0 1px 0 #ffffff66;
    transition:padding .35s ease,gap .35s ease,background-color .35s ease,border-color .35s ease,
    box-shadow .35s ease,border-radius .35s ease}}
.st-key-detector_bar [data-testid="stMarkdownContainer"] {{margin-bottom:0!important}}
.st-key-detector_bar [data-testid="stButtonGroup"] {{display:flex;justify-content:center}}
.st-key-detector_bar [data-testid="stButtonGroup"] > div:has(> button) {{background:#F2ECE1;
    box-shadow:inset 0 1px 2px #3b2a1a1f;transition:background-color .35s ease}}
.dkicker, .dnote {{text-align:center;max-height:6rem;overflow:hidden;transition:max-height .3s ease,opacity .25s ease}}
.dkicker {{color:#4F463B;font-size:.92rem}}
.dkicker b {{color:{INK};font-size:1.02rem}}
.dnote p {{margin:0 0 .3rem;color:#4F463B;font-size:.86rem;line-height:1.45}}
.sigtag {{display:inline-block;font-size:.75rem;font-weight:700;color:{ACCENT_D};background:#F2ECE1;padding:.15rem .7rem}}
/* floating: sticks at the top from the moment it reaches it, then shrinks into a frosted-glass pill */
.st-key-detector_bar.floating {{position:fixed;left:var(--dbar-cx,50%);top:.8rem;transform:translateX(-50%);
    z-index:1000;width:var(--dbar-w,min(94vw,44rem));margin:0;padding:.4rem .6rem;gap:0!important;background:rgba(251,248,242,.55);
    -webkit-backdrop-filter:blur(18px) saturate(1.8);backdrop-filter:blur(18px) saturate(1.8);
    border-color:rgba(255,255,255,.7);box-shadow:0 14px 34px rgba(59,42,26,.22),inset 0 1px 0 rgba(255,255,255,.85)}}
.st-key-detector_bar.floating .dkicker, .st-key-detector_bar.floating .dnote {{max-height:0;opacity:0}}
.st-key-detector_bar.floating [data-testid="stButtonGroup"] > div:has(> button) {{background:rgba(234,227,214,.5)}}
body.dbar-float::after {{content:"";position:fixed;left:0;right:0;top:0;height:7.5rem;pointer-events:none;
    z-index:999;background:linear-gradient(to top,rgba(230,223,210,0),rgba(230,223,210,.75) 40%,
    rgba(230,223,210,.97) 75%);-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);
    -webkit-mask-image:linear-gradient(to top,transparent,black 45%);mask-image:linear-gradient(to top,transparent,black 45%);
    animation:fade-in .3s ease both}}
@keyframes fade-in {{from {{opacity:0}} to {{opacity:1}}}}
.stMainBlockContainer {{padding-bottom:5rem!important}}
/* boxes side by side (Q2, Q3, Q1 with NN): both boxes as tall as the taller one */
[data-testid="stColumn"]:has([class*="st-key-card_"]) div:has(> [class*="st-key-card_"]),
[data-testid="stColumn"]:has([class*="st-key-card_"]) div:has(> div > [class*="st-key-card_"]) {{flex:1 1 auto;
    display:flex;flex-direction:column}}
[data-testid="stColumn"]:has([class*="st-key-card_"]) {{display:flex;flex-direction:column}}
[class*="st-key-card_"] {{flex:1 1 auto}}
@media (prefers-reduced-motion:reduce) {{.st-key-detector_bar, .dkicker, .dnote, body.dbar-float::after {{
    animation:none;transition:none}}}}
/* question sections: number, title, then the likely-human flag and SIG chip at the right end */
.st-key-q1, .st-key-q2, .st-key-q3 {{background:{PAPER};border:1px solid {LINE};padding:1.8rem 2rem;
    box-shadow:0 1px 2px #3b2a1a0f;margin-top:.6rem;gap:1.5rem!important}}
.qtitle {{display:flex;align-items:center;flex-wrap:wrap;gap:.8rem 1rem;padding-bottom:1.3rem;
    border-bottom:1px solid {LINE}}}
.qtitle h2 {{font-size:clamp(1.6rem,2.1vw,2.1rem)!important;margin:0!important;padding:0!important;line-height:1.15}}
.qnum {{flex:none;width:2.6rem;height:2.6rem;border-radius:50%;display:grid;place-items:center;color:white;
    font-size:1.3rem;font-weight:700}}
.qright {{margin-left:auto;display:flex;align-items:center;flex-wrap:wrap;justify-content:flex-end;gap:.6rem .8rem}}
.qright .truth {{margin-top:0}}
.hflag {{display:flex;align-items:center;gap:.7rem;padding:.5rem 1rem .5rem .8rem;background:#FBEFD9;
    border:1px solid #EBCB8F;max-width:30rem}}
.hflag b {{display:block;color:#7E5316;font-size:1rem;line-height:1.25}}
.hflag small {{display:block;color:#7A6346;font-size:.82rem;line-height:1.3;margin-top:.1rem}}
.hdot {{flex:none;width:.8rem;height:.8rem;border-radius:50%;background:{AMBER};box-shadow:0 0 0 4px #d9922e33}}
/* model logos (Q3) */
.logo {{display:inline-block;vertical-align:middle;object-fit:contain}}
.ans-head .big {{display:inline-flex;align-items:center;gap:.6rem}}
.ans-head .big .logo {{width:2.4rem!important;height:2.4rem!important;max-width:none}}
.ans-head {{align-items:center}}
.mchip .logo {{width:1rem!important;height:1rem!important}}
.mchip {{gap:.35rem}}
small.path .logo, .truth .logo {{vertical-align:-.25rem;margin:0 .1rem}}
.ilegend {{display:flex;flex-wrap:wrap;justify-content:center;gap:.5rem 1.2rem;margin-top:-.6rem}}
.ilegend span {{display:inline-flex;align-items:center;gap:.35rem;font-size:.9rem;font-weight:700}}
.waffle .calm, .key .calm {{background:#E2D9C9}}
/* corners: smaller, Mac-like radii (panels 14, boxes 12, text box 10, buttons 8, chips 6) */
.st-key-editor, .glance, .st-key-q1, .st-key-q2, .st-key-q3, .st-key-detector_bar {{border-radius:14px!important}}
.st-key-detector_bar.floating {{border-radius:18px!important}}
.q1 > div, [class*="st-key-card_"], .answer-bar, .gcard, .stats {{border-radius:12px!important}}
.st-key-editor [data-testid="stTextAreaRootElement"], .st-key-editor [data-baseweb="textarea"],
.st-key-editor [data-baseweb="textarea"] > div, .st-key-editor textarea {{border-radius:10px!important}}
.st-key-editor button, .st-key-history_pick [data-baseweb="select"] > div, .hflag {{border-radius:8px!important}}
.mchip, .truth, .sigtag, .tag, .pill, .ans-head .pct, .pick {{border-radius:6px!important}}
/* continuous (squircle) corners like macOS, in browsers that support corner-shape */
@supports (corner-shape: squircle) {{
  .st-key-editor, .glance, .st-key-q1, .st-key-q2, .st-key-q3, .st-key-detector_bar, .q1 > div,
  [class*="st-key-card_"], .answer-bar, .gcard, .stats, .st-key-editor [data-testid="stTextAreaRootElement"],
  .st-key-editor button, .hflag {{corner-shape:superellipse(1.6)}}
}}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<h1 class="apptitle">AI Scanner</h1>', unsafe_allow_html=True)
with st.container(key="dbar_js"):
    st.iframe(FLOAT_JS, height=1)


def scan_text():
    """Scan button callback: keep the text as the scanned one (the detector switch reruns the page) and log it."""
    text = st.session_state.get("input_text", "")
    st.session_state["empty_scan"] = not text.strip()
    if text.strip():
        st.session_state["scanned"] = text
        remember(text)


left, right = st.columns([1.1, 1], gap="medium")
with left, st.container(key="editor"):
    history = st.session_state.get("history", [])
    st.selectbox(
        "History",
        range(len(history)),
        index=None,
        key="history_pick",
        on_change=load_history,
        format_func=history_label,
        placeholder=f"History · {len(history)} earlier scan{'s' * (len(history) != 1)}"
        if history
        else "History · nothing scanned yet",
        disabled=not history,
        label_visibility="collapsed",
    )
    text = st.text_area(
        "Paragraph to scan",
        height=440,
        key="input_text",
        label_visibility="collapsed",
        placeholder="Paste or write your paragraph here…",
    )
    with st.container(horizontal=True, key="editor_buttons"):
        st.button("Scan", icon=":material/search:", key="scan", on_click=scan_text)
        st.button(
            "Random SIG text",
            icon=":material/casino:",
            on_click=pick_random_sig,
            key="random",
        )
with right:
    st.markdown(glance_html(text), unsafe_allow_html=True)

if st.session_state.pop("empty_scan", False):
    st.warning("Enter a paragraph before scanning.")

scanned = st.session_state.get("scanned")
if scanned:
    detector = detector_bar(scanned)
    try:
        with st.spinner("Scanning…"):
            paths = reading_paths(detector, scanned, CODE_VERSION)
    except Exception as err:  # e.g. torch / transformers not installed, or the model cannot be downloaded
        st.warning(
            f"{detector} is not available here: {err}. Switch to another detector."
        )
        st.stop()
    c5 = paths["c5"]
    final5 = c5.final()
    is_ai = max(final5, key=final5.get) != "human"  # same rule as the evaluation
    for h in st.session_state.get("history", []):
        if h["text"] == scanned:
            h["verdict"] = f"AI {1 - final5['human']:.0%}" if is_ai else f"human {final5['human']:.0%}"
    q1_section(detector, scanned, c5, is_ai)
    q2_section(detector, scanned, c5, is_ai)
    q3_section(detector, scanned, paths["q3"], is_ai, final5["human"])
