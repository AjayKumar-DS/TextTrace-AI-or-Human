import base64
import hashlib
import io
import math
import re
from collections import Counter
from html import escape
from pathlib import Path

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
from src.viz.corpus_views import GEN_C as AI_C, HUMAN_C, corpus_section, load_predictions
from src.viz.extra_views import logistic_figure, signal_cloud_html, signal_figure, space_figure
from src.viz.gallery import load_probs, triangle_figure
from src.viz.summary import cards_html, result_from_paths, said_figure, story_html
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
AMBER, VIOLET = "#d9922e", "#7c5cc4"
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
    """240 SIG test texts (never used in training), built by app_data/make_sig_sample.py."""
    return pd.read_parquet("app_data/sig_sample.parquet")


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


def pick_random_sig():
    """Button callback: put a random SIG text in the box, remember its true labels, and scan it."""
    row = load_sig_sample().sample(1).iloc[0]
    st.session_state["input_text"] = row["text"]
    st.session_state["scanned"] = row["text"]
    st.session_state["truth"] = dict(
        text=row["text"], label=row["label"], task=row["task"], model=row["model"], part="SIG"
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
    return f'<span class="truth {"ok" if ok else "bad"}">{truth.get("part", "SIG")} label: {shown} {"✓" if ok else "✗"}</span>'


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
        f'<span class="sigtag">{truth.get("part", "SIG")} test text · never seen in training</span>'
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
    color = AI_C if is_ai else HUMAN_C
    verdict = "Likely AI-written" if is_ai else "Likely human-written"
    return f"""
<div class="q1 single"><div class="verdict" style="--c:{color}">
  <div class="head"><div class="vring" style="--p:{100 * p_ai:.1f}%"><b>{p_ai:.0%}<span>AI</span></b></div>
    <div><div class="big">{verdict}</div>
    <div class="kicker"><span style="color:{HUMAN_C}">Human {p_human:.0%}</span> ·
    <span style="color:{AI_C}">AI {p_ai:.0%}</span></div></div></div>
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
                AI_C if is_ai else HUMAN_C,
                right=truth_chip(1, "AI" if is_ai else "human", scanned),
            ),
            unsafe_allow_html=True,
        )
        stream = stream_figure(
            human_vs_ai(c5), ["human", "AI"], HUMAN_AI_COLORS, height=330, soft=True
        )
        if detector == "TF-IDF LR":
            clf = load_classifier()
            chunks, scores, p_human_words = word_evidence_parts(clf, scanned)
            st.markdown(
                q1_html(scanned, chunks, scores, p_human_words, is_ai),
                unsafe_allow_html=True,
            )
            words = [m.group() for m in chunks]
            left_col, right_col = st.columns([1.6, 1], gap="medium")
            with left_col, st.container(key="card_q1_signal"):
                st.markdown("<h3>Human ↔ AI signal, word by word</h3>", unsafe_allow_html=True)
                st.plotly_chart(signal_figure(words, scores), width="stretch", theme=None,
                                config={"displayModeBar": False})
                st.caption("Above zero = the word pushes toward human, below = toward AI. Bars are single words; "
                           "the filled line averages 5 words, so stretches of human- or AI-like writing show as "
                           "hills and valleys. Hover a bar for its word.")
            with right_col, st.container(key="card_q1_tcloud"):
                st.markdown("<h3>Signal word cloud</h3>", unsafe_allow_html=True)
                st.markdown(signal_cloud_html(words, scores), unsafe_allow_html=True)
                st.caption("Size = how hard the word pushes in total over the text; darker = stronger.")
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
        with st.container(key="card_q2_space"):
            st.markdown("<h3>Your text among 240 held-out SIG texts, in 3D</h3>", unsafe_allow_html=True)
            st.plotly_chart(space_figure(load_classifier(), scanned), width="stretch", theme=None,
                            config={"displayModeBar": False, "scrollZoom": True})
            st.caption("Drag to rotate, scroll to zoom. Each dot is a SIG test text, coloured by its real writing "
                       "task; texts the TF-IDF model sees alike sit close together. The three axes are the main "
                       "directions (PCA) of the model's five class scores, with the share of variation each one "
                       "explains. Click a task in the legend to hide it."
                       + (" This map always uses the TF-IDF model." if detector != "TF-IDF LR" else ""))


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


VOTE_NEUTRAL = "#E8E1D5"
HUMAN_LIGHT, AI_LIGHT = "#BCD0E6", "#EDC4A6"


def vote_level(score, peak):
    """0-4 from strongly human to strongly AI: a push under 15% of the text's strongest word counts as little effect,
    over 50% as strong."""
    r = score / (peak or 1)
    return 0 if r <= -0.5 else 1 if r < -0.15 else 4 if r >= 0.5 else 3 if r > 0.15 else 2


def vote_colour(score, peak, top=1.0):
    """Point on the shared human <-> AI scale: neutral beige -> light tint -> full blue / orange by the word's strength
    (|score| / peak), up to `top` of the way. The light tint stop keeps weak pushes visibly blue or orange instead of
    passing through grey. Every Q1 view uses this one scale."""
    light, end = (HUMAN_LIGHT, HUMAN_C) if score < 0 else (AI_LIGHT, AI_C)
    t = top * min(abs(score) / (peak or 1), 1)
    a, b, u = (VOTE_NEUTRAL, light, t / 0.4) if t < 0.4 else (light, end, (t - 0.4) / 0.6)
    mix = [round(int(a[i : i + 2], 16) * (1 - u) + int(b[i : i + 2], 16) * u) for i in (1, 3, 5)]
    return "#{:02X}{:02X}{:02X}".format(*mix)


# Text sits on the highlights, so they stop at 70% of the scale: dark ink stays >= 4.9:1 (WCAG AA).
TEXT_TOP = 0.7


def scale_html(top=1.0, cls="scale"):
    """Gradient legend for the shared human <-> AI scale, ending where the coloured marks end."""
    lo, hi = vote_colour(-1, 1, top), vote_colour(1, 1, top)
    lo_mid, hi_mid = vote_colour(-1, 1, top * 0.4), vote_colour(1, 1, top * 0.4)
    return (
        f'<div class="{cls}"><span style="color:{HUMAN_C}">Human-like</span>'
        f'<i style="background:linear-gradient(90deg,{lo},{lo_mid} 30%,{VOTE_NEUTRAL},{hi_mid} 70%,{hi})"></i>'
        f'<span style="color:{AI_C}">AI-like</span></div>'
    )


def vote_scale():
    """Legend under the word squares: the full gradient from human-like (blue) through little effect (beige) to AI-like."""
    return scale_html(cls="vscale")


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
            f'<i style="background:{vote_colour(scores[k], peak)}" title="{escape(chunks[k].group())}"></i>'
            for k in row[:40]
        )
        + f'</div><span class="hmean" style="background:{vote_colour(mu, mean_peak)}" '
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
    {scale_html()}
    <div class="hgrid" style="--n:{width}">{lines}</div>
    <small>Each row is a sentence or line; each cell is one word in order (first 40 shown). The square after the
    cells is the sentence average.</small></div>
    <div class="picks">{picks or "<small>Add more sentences to compare them.</small>"}</div></div>"""


def highlight_parts(text, chunks, scores, peak):
    """The text as HTML spans shaded by each word's push (human blue <-> AI orange), plus the unread rest. Highlighted
    text flows in one block; "/" marks a line break and "¶" a paragraph break."""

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
            f'<span style="background:{vote_colour(s, peak, TEXT_TOP)}" title="Leans {"AI" if s > 0 else "human"} · '
            f'strength {abs(s) / peak:.0%}">{escape(m.group())}</span>'
        )
        end = m.end()
    rest = " ".join(text[end:].split())
    if rest:
        parts.append(f' <span class="unread">{escape(rest)}</span>')
    return parts, rest


def q1_html(text, chunks, scores, p_human, is_ai):
    p_ai = 1 - p_human
    color = AI_C if is_ai else HUMAN_C
    verdict = "Likely AI-written" if is_ai else "Likely human-written"
    peak = max(map(abs, scores), default=0) or 1
    parts, rest = highlight_parts(text, chunks, scores, peak)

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

    # Word vote: one square per word in reading order, shaded on the human <-> AI gradient; hover shows the word.
    levels = [vote_level(s, peak) for s in scores]
    votes = Counter(levels)
    names = ("strongly human", "human-like", "little effect", "AI-like", "strongly AI")
    dots = "".join(
        f'<i style="background:{vote_colour(s, peak)}" title="{escape(m.group())} · {names[lvl]}"></i>'
        for m, s, lvl in zip(chunks, scores, levels)
    )
    n_ai, n_human = votes[3] + votes[4], votes[0] + votes[1]
    lean = "AI" if n_ai > n_human else "human" if n_human > n_ai else None
    vote_story = (
        f"<b>{max(n_ai, n_human)} of {n_ai + n_human}</b> words that matter lean <b>{lean}</b>"
        f" ({votes[4] if lean == 'AI' else votes[0]} strongly)."
        if lean
        else "The words that matter are split evenly." if n_ai else "No word pushes clearly either way."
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
      <div class="kicker"><span style="color:{HUMAN_C}">Human {p_human:.0%}</span> ·
      <span style="color:{AI_C}">AI {p_ai:.0%}</span></div></div></div>
    <h3>How the words voted</h3><div class="waffle">{dots}</div>
    <small class="wnote">One square per word, in reading order (left to right, row by row). Hover a square to see the word.</small>
    {vote_scale()}
    <p class="vstory">{vote_story}</p>
    <h3>Evidence weight</h3><div class="tug thin"><i style="width:{100 - share_ai:.1f}%;background:{HUMAN_C}"></i>
      <i style="width:{share_ai:.1f}%;background:{AI_C}"></i></div>
    <div class="key"><span style="color:{HUMAN_C}">Human {100 - share_ai:.0f}%</span>
      <span style="color:{AI_C}">AI {share_ai:.0f}%</span></div>
    <h3>Strongest signals</h3><div class="tags">{chips or "<small>None</small>"}</div>
    {"".join(f"<small>{n}</small>" for n in notes)}</div>
  <div class="heat"><h3>Your text, word by word</h3>
    {scale_html(TEXT_TOP)}
    <div class="heat-text">{"".join(parts)}</div></div>
  <div class="duel"><h3>Word tug-of-war</h3>
    <div class="duel-row head"><div class="side human">&larr; Human-like</div><div class="side ai">AI-like &rarr;</div></div>
    {rows or "<small>No clear signals.</small>"}
    <small>Total push of each word across the text. Longer bar = stronger signal.</small></div>
{sentence_heatmap(chunks, scores, text, peak)}
</div>"""


CLOUD_FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
# viridis-like ramp (dark purple -> yellow-green), darkest = most used: hue and lightness both change, so neighbouring
# levels stay apart (simulated protan/deutan/tritan dE >= 23), every step is >= 3:1 on the card, and it avoids the
# human-blue / AI-orange
CLOUD_SHADES = ["#2E0A3F", "#6A2C8A", "#17705F", "#7A9A16"]


def count_levels(freqs):
    """Colour level per count: the most used count gets the darkest shade, lower counts lighter ones. Levels are spread
    over the whole ramp (two counts get the two ends); with more distinct counts than shades, the lowest counts share
    the lightest shade."""
    distinct = sorted({n for _, n in freqs}, reverse=True)
    last = len(CLOUD_SHADES) - 1
    if len(distinct) <= len(CLOUD_SHADES):
        step = last / max(len(distinct) - 1, 1)
        return {n: round(i * step) for i, n in enumerate(distinct)}
    return {n: min(i, last) for i, n in enumerate(distinct)}


def cloud_legend(freqs):
    """Legend below the cloud: one colour swatch per count level, drawn bigger for higher counts like the words."""
    groups = {}
    for n, lvl in count_levels(freqs).items():
        groups.setdefault(lvl, []).append(n)
    items = []
    for lvl, ns in sorted(groups.items()):
        label = f"used {ns[0]}×" if len(ns) == 1 else f"used {min(ns)}–{max(ns)}×"
        size = 1.05 - 0.1 * lvl
        items.append(f'<span><i style="background:{CLOUD_SHADES[lvl]};width:{size}rem;height:{size}rem"></i>'
                     f"{label}</span>")
    return f'<div class="clegend2">{"".join(items)}</div>'


@st.cache_data(show_spinner=False, max_entries=64)
def word_cloud_uri(freqs):
    """Word cloud picture (the `wordcloud` package) for ((word, count), ...), as a PNG data URI. Only the words are
    drawn: font size is proportional to the count (equal counts get equal size) and the colour shows the count
    level, explained by cloud_legend()."""
    levels = count_levels(freqs)
    counts = dict(freqs)
    cloud = WordCloud(
        width=760, height=300, scale=2, mode="RGBA", background_color=None, font_path=CLOUD_FONT,
        prefer_horizontal=1.0, relative_scaling=1.0, min_font_size=9, margin=4, random_state=7,
        color_func=lambda word, **_: CLOUD_SHADES[levels[counts[word]]],
    ).generate_from_frequencies(counts)
    buf = io.BytesIO()
    cloud.to_image().save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def glance_html(text):
    """'All at a glance' panel beside the text box: counts, a key-word cloud and one chart of how the text is built
    (sentence rhythm, sentence sizes and word length mix together). Before anything is typed every figure is a dash."""
    labels = ("paragraphs", "sentences / lines", "words", "unique words")
    words = re.findall(WORD, text.casefold())

    def panel(counts, cloud, shape):
        stats = "".join(f'<div class="stat"><b>{n}</b>{label}</div>' for n, label in zip(counts, labels))
        return (
            f'<section class="glance"><h2>All at a glance</h2><div class="stats">{stats}</div>'
            f'<div class="gcard cloudcard"><h3>Key words</h3><div class="cloud">{cloud}</div></div>'
            f"{shape}</section>"
        )

    if not words:
        dash = '<span class="dash">–</span>'
        return panel(["–"] * 4, dash, f'<div class="gcard"><h3>Sentence rhythm</h3>{dash}</div>')

    paragraphs = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    # Sentence ends or line breaks both close a unit, so poems and lists are measured per line.
    units = re.split(r"[!?]+|(?<!\d)\.+|\.+(?!\d)|\n", text)
    lengths = [n for part in units if (n := len(re.findall(WORD, part)))]
    content = [w for w in words if w not in STOPWORDS and len(w) > 1]
    counts = [len(paragraphs), len(lengths), len(words), len(set(words))]

    # Word cloud of the 60 most used meaningful words that repeat (filler words like "the" and one-off words are left out).
    top = tuple((w, n) for w, n in Counter(content).most_common(60) if n > 1)
    cloud = (
        f'<img class="wcloud" src="{word_cloud_uri(top)}" alt="Word cloud of the most repeated words">'
        + cloud_legend(top)
        if top
        else '<small class="cloudnote">No key word is used more than once yet.</small>'
    )

    return panel(counts, cloud, shape_chart(units))


RHYTHM_C = "#7B4FB8"  # one violet: no human-blue / AI-orange meaning


def rhythm_svg(lengths):
    """Sentence rhythm as a plain line chart: words per sentence in reading order, with the count above each marker."""
    shown = lengths[:40]
    n = len(shown)
    W, H, L, R, T, B = 600, 210, 40, 16, 18, 36
    ymax = 5 * math.ceil(max(max(shown), 8) * 1.15 / 5)
    step = (W - L - R - 20) / max(n - 1, 1)
    x = [L + 10 + step * i if n > 1 else (L + W - R) / 2 for i in range(n)]

    def yv(v):
        return T + (H - T - B) * (1 - v / ymax)

    tick = 5 if ymax <= 30 else 10
    grid = "".join(
        f'<line x1="{L}" x2="{W - R}" y1="{yv(t):.1f}" y2="{yv(t):.1f}" class="rg"/>'
        f'<text x="{L - 7}" y="{yv(t) + 3.5:.1f}" class="ry">{t}</text>'
        for t in range(0, ymax + 1, tick)
    )
    every = 1 if n <= 20 else 2
    xt = "".join(f'<text x="{x[i]:.1f}" y="{H - B + 15}" class="rx">{i + 1}</text>' for i in range(0, n, every))
    line = " ".join(f"{x[i]:.1f},{yv(v):.1f}" for i, v in enumerate(shown))
    dots = "".join(
        f'<circle cx="{x[i]:.1f}" cy="{yv(v):.1f}" r="3.8"><title>Sentence {i + 1}: {v} words</title></circle>'
        f'<text x="{x[i]:.1f}" y="{yv(v) - 8:.1f}" class="rnum">{v}</text>'
        for i, v in enumerate(shown)
    )
    return (
        f'<svg class="rsvg" viewBox="0 0 {W} {H}" role="img" aria-label="Words per sentence, in reading order">'
        f'{grid}<line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" class="raxis"/>'
        f'<polyline points="{line}" class="rline"/>{dots}{xt}'
        f'<text x="{(L + W - R) / 2}" y="{H - 4}" class="rxl">sentence</text>'
        f'<text x="11" y="{(T + H - B) / 2}" class="rxl" transform="rotate(-90 11 {(T + H - B) / 2})">'
        "words per sentence</text></svg>"
    )


def shape_chart(units):
    """Sentence rhythm card: words per sentence/line in reading order."""
    lengths = [n for part in units if (n := len(re.findall(WORD, part)))]
    note = f"<small>First 40 of {len(lengths)} sentences shown.</small>" if len(lengths) > 40 else ""
    return f'<div class="gcard shapecard"><h3>Sentence rhythm</h3>{rhythm_svg(lengths)}{note}</div>'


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
@media (max-width:1200px).q1 {{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:1rem;align-items:stretch}}
.q1 > div {{background:{CARD};border:1px solid {LINE};border-radius:1rem;padding:1.4rem}}
.q1 h3 {{font-size:.85rem;margin:1rem 0 .45rem;padding:0;color:#6E6457!important}}
.q1 .heat h3, .q1 .duel h3 {{margin-top:0}}
@media (max-width:1200px) {{.q1, .results-grid {{grid-template-columns:1fr}}}}
.kicker {{font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;color:#6E6457}}
.verdict {{border-top:6px solid var(--c)!important}}
.verdict .head {{display:flex;align-items:center;gap:1rem}}
.verdict .big {{font-size:clamp(1.4rem,1.9vw,2rem);font-weight:800;color:var(--c);margin:.15rem 0;line-height:1.1}}
.vring {{flex:none;width:5.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;
    background:conic-gradient({AI_C} var(--p),{HUMAN_C} 0)}}
.vring b {{width:74%;aspect-ratio:1;border-radius:50%;background:{CARD};display:grid;place-content:center;
    text-align:center;font-size:1.2rem;line-height:1;color:#2F2A23}}
.vring span {{font-size:.6rem;font-weight:600;color:#6E6457}}
.waffle {{display:flex;flex-wrap:wrap;gap:3px}}
.waffle i {{width:.6rem;height:.6rem;border-radius:2px;display:inline-block}}
.tag.ai {{background:{AI_C}}} .tag.human {{background:{HUMAN_C}}}
.vscale {{display:flex;align-items:center;gap:.6rem;font-size:.78rem;font-weight:600;margin-top:.55rem}}
.vscale i {{flex:1;height:.5rem;border-radius:999px}}
.vstory {{font-size:.88rem;color:#2F2A23;margin:.45rem 0 0!important}}
.key {{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.3rem .8rem;font-size:.78rem;
    color:#6E6457;margin-top:.4rem;font-weight:600}}
.key span {{display:flex;align-items:center;gap:.3rem}}
.tug {{display:flex;height:1.3rem;border-radius:999px;overflow:hidden;gap:3px}}
.tug.thin {{height:.6rem}}
.tags {{display:flex;flex-wrap:wrap;gap:.35rem}}
.tag {{color:white;font-size:.8rem;font-weight:600;padding:.15rem .65rem;border-radius:999px}}
.scale {{display:flex;align-items:center;gap:.6rem;font-size:.75rem;font-weight:600;margin-bottom:.6rem}}
.scale i {{flex:0 1 12rem;height:.5rem;border-radius:999px}}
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
.pick.ai {{background:#F6E7DA;border-color:{AI_C}}} .pick.human {{background:#E2EBF5;border-color:{HUMAN_C}}}
.pick .quote {{font-size:.92rem;color:#2F2A23;margin-top:.3rem;font-style:italic}}
@media (max-width:1200px) {{.q1 .sheat {{grid-template-columns:1fr}}}}
.duel-row {{display:grid;grid-template-columns:1fr 1fr;align-items:center}}
.duel-row.head {{font-size:.75rem;font-weight:700;margin-bottom:.4rem}}
.duel-row.head .human {{color:{HUMAN_C}}} .duel-row.head .ai {{color:{AI_C}}}
.side {{display:flex;align-items:center;gap:.45rem;min-height:1.7rem;font-size:.88rem}}
.side.human {{justify-content:flex-end;border-right:2px solid #D9CFBE;padding-right:.5rem}}
.side.ai {{padding-left:.5rem}}
.side i {{height:.8rem;border-radius:999px;display:block}}
.side.human i {{background:{HUMAN_C}}} .side.ai i {{background:{AI_C}}}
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
.glance .cloudcard .cloud {{flex:1 1 auto;flex-direction:column}}
.glance .shapecard {{flex:0 0 auto}}
.clegend2 {{display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:.3rem 1.1rem;margin-top:.5rem;
    font-size:.82rem;color:#6E6457}}
.clegend2 span {{display:inline-flex;align-items:center;gap:.35rem}}
.clegend2 i {{display:inline-block;border-radius:3px}}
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
.gcard small {{margin:.35rem 0 0;font-size:.74rem}}
.rsvg {{display:block;width:100%;height:auto;overflow:visible;font-family:"Source Sans Pro",sans-serif}}
.rsvg .rg {{stroke:#ECE5D9;stroke-width:1}}
.rsvg .raxis {{stroke:#BFB09A;stroke-width:1}}
.rsvg .ry {{font-size:10px;fill:{MUTED};text-anchor:end}}
.rsvg .rx {{font-size:10px;fill:{MUTED};text-anchor:middle}}
.rsvg .rxl {{font-size:10.5px;fill:{MUTED};text-anchor:middle}}
.rsvg .rline {{fill:none;stroke:#8C8174;stroke-width:1.5;stroke-linejoin:round}}
.rsvg .rnum {{font-size:9.5px;font-weight:700;fill:{INK};text-anchor:middle;paint-order:stroke;stroke:{CARD};
    stroke-width:3px;stroke-linejoin:round}}
.rsvg circle {{cursor:help;fill:{RHYTHM_C};stroke:{CARD};stroke-width:1.5}}
@media (max-width:1100px) {{.stats {{grid-template-columns:repeat(2,1fr)}}}}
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
/* corners: smaller, Mac-like radii (panels 14, boxes 12, text box 10, buttons 8, chips 6) */
.st-key-editor, .glance, .st-key-q1, .st-key-q2, .st-key-q3, .st-key-detector_bar {{border-radius:14px!important}}
.st-key-detector_bar.floating {{border-radius:18px!important}}
.q1 > div, [class*="st-key-card_"], .answer-bar, .gcard, .stats {{border-radius:12px!important}}
.st-key-editor [data-testid="stTextAreaRootElement"], .st-key-editor [data-baseweb="textarea"],
.st-key-editor [data-baseweb="textarea"] > div, .st-key-editor textarea {{border-radius:10px!important}}
.st-key-editor button, .hflag {{border-radius:8px!important}}
.mchip, .truth, .sigtag, .tag, .ans-head .pct, .pick {{border-radius:6px!important}}
/* continuous (squircle) corners like macOS, in browsers that support corner-shape */
@supports (corner-shape: squircle) {{
  .st-key-editor, .glance, .st-key-q1, .st-key-q2, .st-key-q3, .st-key-detector_bar, .q1 > div,
  [class*="st-key-card_"], .answer-bar, .gcard, .stats, .st-key-editor [data-testid="stTextAreaRootElement"],
  .st-key-editor button, .hflag {{corner-shape:superellipse(1.6)}}
}}
/* corpus panel (overview + Question 1 across the test set) */
.st-key-corpus {{background:{PAPER};border:1px solid {LINE};border-radius:14px!important;padding:1.8rem 2rem;
    box-shadow:0 1px 2px #3b2a1a0f;gap:1.3rem!important;margin-bottom:2.5rem}}
.ctitle h2 {{font-size:clamp(1.6rem,2.1vw,2.1rem)!important;margin:0!important;padding:0!important}}
.ctitle p {{margin:.3rem 0 0;color:{MUTED};font-size:1rem}}
.scanhead {{margin:0 0 .4rem .2rem}}
.st-key-cfilters {{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:1rem 1.2rem}}
.st-key-cfilters label p {{font-size:.85rem!important;font-weight:700;color:{MUTED}!important}}
.chdr {{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.8rem;margin-top:1rem}}
.chdr > div {{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:.8rem 1rem}}
.chdr > div:first-child {{background:{INK};border-color:{INK}}} .chdr > div:first-child * {{color:#FBF8F2!important}}
.chdr b {{display:block;font-size:clamp(1.4rem,1.9vw,1.9rem);font-weight:800;line-height:1.1;color:{INK}}}
.chdr span {{font-size:.88rem;color:{INK}}} .chdr em {{font-style:normal;color:{MUTED};margin-left:.2rem}}
@media (max-width:1000px) {{.chdr {{grid-template-columns:repeat(2,1fr)}}}}
.kbar {{position:relative;height:.4rem;background:#EAE3D6;border-radius:999px;margin-top:.5rem}}
.kbar i {{display:block;height:100%;border-radius:999px}}
.kbar i {{background:#8A6A4B}}
.ttrain h3 {{font-size:1.15rem!important;margin:0 0 .8rem!important;padding:0!important}}
.ttrain .sub {{font-weight:400;color:{MUTED};font-size:.85rem;margin-left:.3rem;text-transform:none;letter-spacing:0}}
.ttrain h4 {{font-size:.76rem!important;text-transform:uppercase;letter-spacing:.07em;color:{MUTED}!important;
    margin:1.3rem 0 .6rem!important;padding:1rem 0 0!important;font-weight:700;border-top:1px solid {LINE}}}
.ttrain small {{font-size:.76rem;margin-top:.5rem;color:{MUTED}}}
.dkey {{display:flex;align-items:flex-start;gap:.6rem;margin:.55rem 0}}
.dkey i {{flex:none;width:1rem;height:1rem;border-radius:3px;margin-top:.2rem}}
.dkey b {{display:block;font-size:1rem;color:{INK}}} .dkey span {{font-size:.88rem;color:{MUTED}}}
.chead {{display:flex;gap:.8rem;align-items:flex-start}}
.chead h3 {{font-size:1.15rem!important;margin:0!important;padding:0!important}}
.chead p {{margin:.25rem 0 0;color:{MUTED};font-size:.9rem;line-height:1.4}}
.cletter {{flex:none;width:1.9rem;height:1.9rem;border-radius:50%;display:grid;place-items:center;
    background:{ACCENT};color:white;font-weight:700;font-size:.95rem}}
.clegend {{display:inline-flex;align-items:center;gap:.35rem;margin:.55rem 1.1rem 0 0;font-size:.92rem;color:{INK}}}
.clegend i {{width:.85rem;height:.85rem;border-radius:3px;display:inline-block}}
.clegend b {{font-size:1rem;line-height:1}}
.xcloud {{display:block;width:100%;height:auto;margin:.3rem 0 .4rem}}
/* one-page summary */
.st-key-page_view {{display:flex;justify-content:center;margin:-.6rem 0 .4rem}}
.st-key-sum_editor, .st-key-sum_answers {{background:{PAPER};border:1px solid {LINE};border-radius:14px;
    padding:1.1rem 1.2rem;gap:.7rem!important}}
.sumheat h3, [class*="st-key-card_s_"] h3 {{font-size:1rem!important;margin:0 0 .3rem!important;padding:0!important}}
.sumheat .heat-text {{max-height:9.5rem;overflow-y:auto;font-size:.92rem;line-height:1.75;padding:.6rem .7rem;
    background:{CARD};border:1px solid {LINE};border-radius:10px}}
.sumheat .heat-text span {{border-radius:3px;padding:0 .08rem}}
.cards {{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:.5rem;align-items:stretch}}
.acard {{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:.8rem .9rem;display:flex;
    flex-direction:column;gap:.35rem;transition:opacity .2s}}
.acard.off {{opacity:.5}}
.aq {{font-size:.8rem;font-weight:700;color:{MUTED};text-transform:uppercase;letter-spacing:.05em;display:flex;
    align-items:center;gap:.45rem}}
.anum, .snum {{display:inline-grid;place-items:center;width:1.45rem;height:1.45rem;border-radius:50%;background:{INK};
    color:white;font-size:.8rem;font-weight:700;flex:none}}
.snum {{margin-right:.5rem;vertical-align:middle}}
.abig {{font-size:clamp(1.35rem,1.9vw,1.9rem);font-weight:800;line-height:1.1}}
.apct {{font-size:.95rem;font-weight:700;color:{MUTED};margin-left:.45rem}}
.adash {{color:{MUTED}}}
.aarrow {{align-self:center;font-size:1.4rem;color:{MUTED}}}
.anote {{font-size:.75rem;color:{MUTED};font-style:italic}}
.trust {{font-size:.82rem;line-height:1.4;color:{INK};display:flex;gap:.4rem;align-items:flex-start}}
.trust span {{flex:none;font-weight:800}}
.trust.ok span {{color:#2E7D4F}} .trust.warn span {{color:#B5651D}}
.story {{background:{CARD};border:1px solid {LINE};border-left:4px solid {ACCENT};border-radius:10px;
    padding:.8rem 1rem;font-size:.95rem;line-height:1.55;color:{INK};margin-top:.7rem}}
@media (max-width:1000px) {{.cards {{grid-template-columns:1fr}} .aarrow {{transform:rotate(90deg)}}}}
/* gallery of extra Q2 / Q3 views */
.st-key-gallery {{background:{PAPER};border:1px solid {LINE};border-radius:14px!important;padding:1.8rem 2rem;
    box-shadow:0 1px 2px #3b2a1a0f;gap:1.3rem!important;margin-top:2.5rem}}
.ghead {{display:flex;gap:.8rem;align-items:flex-start}}
.ghead h3 {{font-size:1.15rem!important;margin:0!important;padding:0!important}}
.ghead p {{margin:.3rem 0 0;color:{INK};font-size:.95rem;line-height:1.45}}
.gnum {{flex:none;width:1.9rem;height:1.9rem;border-radius:50%;display:grid;place-items:center;background:{INK};
    color:white;font-weight:700;font-size:.95rem}}
.gq {{font-size:.72rem;font-weight:700;color:{MUTED};border:1px solid {LINE};border-radius:999px;padding:.1rem .5rem;
    margin-left:.4rem;vertical-align:middle;letter-spacing:.03em}}
.chord {{display:block;width:100%;max-width:560px;margin:0 auto}}
.chord path {{stroke:{CARD};stroke-width:1}}
.chord .chrib {{opacity:.62;transition:opacity .15s}} .chord .chrib:hover {{opacity:.95}}
.chord .chname {{font-size:15px;font-weight:700}}
.stable {{width:100%;border-collapse:collapse;font-size:.85rem;margin-top:.8rem}}
.stable th, .stable td {{padding:.3rem .5rem;border-bottom:1px solid {LINE};text-align:right;color:{INK}}}
.stable tr:first-child th {{font-weight:600;color:{MUTED};font-size:.78rem;vertical-align:bottom}}
.stable th:first-child {{text-align:left;white-space:nowrap}}
.stable th i {{display:inline-block;width:.75rem;height:.75rem;border-radius:3px;margin-right:.4rem}}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<h1 class="apptitle">AI Scanner</h1>', unsafe_allow_html=True)
with st.container(key="dbar_js"):
    st.iframe(FLOAT_JS, height=1)

def scan_text():
    """Scan button callback: keep the text as the scanned one (the detector switch reruns the page)."""
    text = st.session_state.get("input_text", "")
    st.session_state["empty_scan"] = not text.strip()
    if text.strip():
        st.session_state["scanned"] = text


def editor(height):
    """Text box with the Scan and Random SIG text buttons; returns the text in the box."""
    text = st.text_area(
        "Paragraph to scan",
        height=height,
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
    return text


def scan(detector, scanned):
    """Reading paths for the scanned text, or None (with a warning) when the detector cannot run here."""
    try:
        with st.spinner("Scanning…"):
            return reading_paths(detector, scanned, CODE_VERSION)
    except Exception as err:  # e.g. torch / transformers not installed, or the model cannot be downloaded
        st.warning(f"{detector} is not available here: {err}. Switch to another detector.")
        return None


def question_sections(detector, scanned, paths):
    c5 = paths["c5"]
    final5 = c5.final()
    is_ai = max(final5, key=final5.get) != "human"  # same rule as the evaluation
    q1_section(detector, scanned, c5, is_ai)
    q2_section(detector, scanned, c5, is_ai)
    q3_section(detector, scanned, paths["q3"], is_ai, final5["human"])


def full_page():
    """The long page: the data dashboard first, then the scanner with every view per question."""
    corpus_section()
    st.markdown(
        '<div class="ctitle scanhead"><h2>Check a single text</h2><p>Paste a text or pick a random SIG text</p></div>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([1.1, 1], gap="medium")
    with left, st.container(key="editor"):
        text = editor(440)
    with right:
        st.markdown(glance_html(text), unsafe_allow_html=True)
    if st.session_state.pop("empty_scan", False):
        st.warning("Enter a paragraph before scanning.")
    scanned = st.session_state.get("scanned")
    if scanned:
        detector = detector_bar(scanned)
        paths = scan(detector, scanned)
        if paths:
            question_sections(detector, scanned, paths)


def summary_chart(fig, key, zoom=False):
    st.plotly_chart(fig, key=key, width="stretch", theme=None,
                    config={"displayModeBar": False, "scrollZoom": zoom})


def summary_page():
    """One page: the text and the three answers with how far to trust them, then one chart per question that places
    the text among the held-out test texts. Everything else opens on demand."""
    names = list(DETECTORS)
    left, right = st.columns([1, 2.1], gap="medium")
    with left, st.container(key="sum_editor"):
        editor(150)
        heat = st.empty()
    scanned = st.session_state.get("scanned")
    with right, st.container(key="sum_answers"):
        detector = st.segmented_control(
            "Detector", names, default=names[0], key="detector", label_visibility="collapsed",
            format_func=lambda d: f"{DETECTORS[d]['icon']} {d}",
        ) or names[0]
        paths = scan(detector, scanned) if scanned else None
        result = result_from_paths(paths["c5"], paths["q3"]) if paths else None
        st.markdown(cards_html(result) + story_html(result), unsafe_allow_html=True)
        if result and detector != "TF-IDF LR":
            st.caption("The answers come from the neural probe; the trust figures, the word colours and the test-set "
                       "dots below come from the TF-IDF detector.")
    if st.session_state.pop("empty_scan", False):
        st.warning("Enter a paragraph before scanning.")
    if scanned:
        chunks, scores, _ = word_evidence_parts(load_classifier(), scanned)
        peak = max(map(abs, scores), default=0) or 1
        parts, _ = highlight_parts(scanned, chunks, scores, peak)
        heat.markdown(
            f'<div class="sumheat"><h3>What the detector read</h3>{scale_html(TEXT_TOP)}'
            f'<div class="heat-text">{"".join(parts)}</div></div>',
            unsafe_allow_html=True,
        )

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, st.container(key="card_s_q1"):
        st.markdown('<h3><span class="snum">1</span>Where your text sits on the S-curve</h3>', unsafe_allow_html=True)
        fig = logistic_figure(load_predictions(), 0.5, per_label=500, height=340,
                              mark=result["p_ai"] if result else None)
        fig.update_layout(showlegend=False, margin=dict(t=10))
        fig.update_xaxes(title=dict(text="linear score z (log-odds of AI vs human)", font=dict(size=12)))
        summary_chart(fig, "s_q1")
        st.caption("Dots are held-out test texts at their true answer (blue = human, light / dark orange = "
                   "AI-modified / AI-generated). The model sums its word weights into one score and the S-curve "
                   "turns it into P(AI); past the dashed line = called AI.")
    with c2, st.container(key="card_s_q2"):
        st.markdown('<h3><span class="snum">2</span>How the AI involvement splits</h3>', unsafe_allow_html=True)
        fig = triangle_figure(load_probs(), None, per_task=300, height=360,
                              mark=result["triangle"] if result else None)
        fig.update_layout(showlegend=False, margin=dict(l=65, r=65, t=30, b=30),
                          ternary_caxis_title_text="<b>generated</b>")
        fig.update_traces(selector=dict(name="your text"), mode="markers")
        summary_chart(fig, "s_q2")
        st.caption("★ = your text. Dots are AI test texts, coloured by their real task (blue polish, amber rewrite, "
                   "violet generate, red scratch). Corners = certain, edges = torn between two: polish and rewrite "
                   "smear along their shared edge, because the detector sees the edit, not which kind.")
    with c3, st.container(key="card_s_q3"):
        model = result["model"] if result else None
        st.markdown('<h3><span class="snum">3</span>'
                    + (f"When it says {escape(model)}…" if model else "How often each model answer is right")
                    + "</h3>", unsafe_allow_html=True)
        summary_chart(said_figure(model, height=340), "s_q3")
        st.caption("Per model: solid bar = B-test (sources seen in training), faded bar = SIG (a new source). The gap "
                   "between the two is our domain-shift finding. SIG has no llama texts, so a llama answer there is "
                   "always wrong.")

    with st.container(horizontal=True, key="sum_more"):
        more = st.toggle("Show all evidence for this text", key="sum_evidence", disabled=not scanned)
        data = st.toggle("Explore the data", key="sum_data")
    if more and paths:
        question_sections(detector, scanned, paths)
    if data:
        corpus_section()


# The one-page summary (summary_page above) is parked. To bring back the switch, replace full_page() with:
#     view = st.segmented_control("View", ["Summary", "Full page"], default="Summary", key="page_view",
#                                 label_visibility="collapsed") or "Summary"
#     summary_page() if view == "Summary" else full_page()
full_page()
