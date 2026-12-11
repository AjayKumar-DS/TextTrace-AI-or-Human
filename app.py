import hashlib
import re
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import pandas as pd
import streamlit as st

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


def pick_random_sig():
    """Button callback: put a random SIG text in the box, remember its true labels, and scan it."""
    row = load_sig_sample().sample(1).iloc[0]
    st.session_state["input_text"] = row["text"]
    st.session_state["scanned"] = row["text"]
    st.session_state["truth"] = dict(
        text=row["text"], label=row["label"], task=row["task"], model=row["model"]
    )


def sliding_switch_css(key, tags):
    """Detector switch: one raised card per option (name + a short tag under it). The teal highlight slides to the
    chosen card (pure CSS, one rule per option); unchosen cards lift on hover so they read as buttons."""
    n = len(tags)
    group = f'.st-key-{key} [data-testid="stButtonGroup"] > div:has(> button)'
    chosen = ':is([data-selected],[aria-checked="true"],[aria-pressed="true"],[kind="segmented_controlActive"])'
    slide = "".join(
        f"{group}:has(> button:nth-of-type({i + 1}){chosen})::before {{transform:translateX(calc({i} * (100% + .7rem)))}}"
        for i in range(n)
    )
    tag_rules = "".join(
        f'{group} > button:nth-of-type({i + 1})::after {{content:"{t}"}}' for i, t in enumerate(tags)
    )
    return f"""<style>
{group} {{position:relative;display:grid!important;grid-template-columns:repeat({n},minmax(0,1fr));gap:.7rem;
    padding:.35rem;width:min(100%,40rem)}}
{group}::before {{content:"";position:absolute;top:.35rem;bottom:.35rem;left:.35rem;
    width:calc((100% - .7rem - {n - 1} * .7rem) / {n});border-radius:1.1rem;
    background:linear-gradient(115deg,#2a86a3,#35b3a8);box-shadow:0 8px 22px #0a1a2266,0 0 0 2px #7fd6cc;
    transition:transform .45s cubic-bezier(.65,0,.35,1);z-index:0}}
{slide}
{group} > button {{position:relative;z-index:1;margin:0!important;display:flex!important;flex-direction:column;
    align-items:center;justify-content:center;gap:.15rem;min-height:4.2rem;padding:.6rem 1rem .6rem 2.4rem!important;
    border:0!important;border-radius:1.1rem!important;background:{CARD}!important;color:#1f3d4c!important;
    font-weight:800;font-size:1rem;cursor:pointer;box-shadow:0 4px 0 #c9c2b4,0 8px 18px #0a1a2240!important;
    transition:transform .2s ease,box-shadow .2s ease,background .35s ease,color .3s ease}}
{group} > button::after {{display:block;font-size:.74rem;font-weight:600;letter-spacing:.02em;opacity:.75}}
{tag_rules}
{group} > button:not({chosen}):hover {{transform:translateY(-3px);
    box-shadow:0 7px 0 #c9c2b4,0 14px 26px #0a1a2259!important}}
{group} > button:not({chosen}):active {{transform:translateY(1px);box-shadow:0 2px 0 #c9c2b4!important}}
{group} > button{chosen} {{background:transparent!important;color:white!important;box-shadow:none!important;cursor:default}}
{group} > button{chosen}::before {{content:"✓";position:absolute;left:.8rem;top:50%;transform:translateY(-50%);
    width:1.3rem;height:1.3rem;border-radius:50%;background:white;color:#1f6f8b;font-size:.8rem;font-weight:900;
    display:grid;place-items:center}}
{group} > button:not({chosen})::before {{content:"";position:absolute;left:.8rem;top:50%;transform:translateY(-50%);
    width:1.1rem;height:1.1rem;border-radius:50%;border:2px solid #b9c6cc}}
</style>"""


def section_head(number, title, subtitle, color, right="", flag=""):
    """Numbered title shared by the three question sections; `flag` sits right after the title (the likely-human
    warning), `right` at the far end (the SIG label chip)."""
    return (
        f'<div class="qtitle"><span class="qnum" style="background:{color}">{number}</span>'
        f'<div><div class="kicker">Question {number}</div><div class="qhead"><h2>{title}</h2>{flag}</div>'
        f'<div class="qsub">{subtitle}</div></div><div class="qright">{right}</div></div>'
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


def parts_html(path, colors):
    """One pill per 150-word part with that part's own answer; empty for texts of one part."""
    if not path.spans or len(path.spans) < 2:
        return ""
    pills = "".join(
        f'<span class="part" style="--m:{colors[path.classes[int(p.argmax())]]}"><small>Part {k + 1} · words '
        f"{a + 1}–{b}</small><b>{path.classes[int(p.argmax())]} {p.max():.0%}</b></span>"
        for k, ((a, b), p) in enumerate(zip(path.spans, path.part_proba))
    )
    return (
        f'<div class="parts"><div class="kicker">Each 150-word part on its own</div><div class="plist">{pills}</div>'
        "<small>The text is longer than the 150 words the models were trained on, so each part is read separately; "
        "the answer above is their average, weighted by words.</small></div>"
    )


def answer_banner(answer, pct, color, final, order, colors, extra=""):
    """Big answer with its probability, then every class as a small chip, highest first."""
    chips = "".join(
        f'<span class="mchip" style="--m:{colors[c]}"><i></i>{c}<b>{final[c]:.0%}</b></span>'
        for c in sorted(order, key=lambda c: -final[c])
    )
    return (
        f'<div class="answer-bar"><div class="ans-head" style="--m:{color}"><span class="big">{escape(answer.upper())}'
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
    return f'<span class="truth {"ok" if ok else "bad"}">SIG label: <b>{real}</b> {"✓" if ok else "✗"}</span>'


def welcome_html():
    """Shown on the right before anything is typed: what the scanner answers and how to start."""
    rows = [
        ("1", "AI or human?", "Was this written by a person or by an AI?", GREEN),
        (
            "2",
            "Which writing task?",
            "Human, or did an AI polish, rewrite, generate or write it from scratch?",
            VIOLET,
        ),
        (
            "3",
            "Which AI wrote it?",
            "claude, deepseek, gemini, gpt-4o, llama or qwen?",
            "#1f6f8b",
        ),
    ]
    cards = "".join(
        f'<div class="wcard"><span class="qnum" style="background:{c}">{n}</span><div><h3>{t}</h3>'
        f"<p>{d}</p></div></div>"
        for n, t, d, c in rows
    )
    return (
        f'<div class="welcome"><div class="kicker">How it works</div><h2 class="wtitle">Three questions about '
        f'one text</h2>{cards}<div class="wtip">Paste a paragraph on the left and press <b>Scan</b>, or press '
        f"<b>Random SIG text</b> to try a held-out test text with a known answer. After scanning, one switch "
        f"changes the detector behind all three answers.</div></div>"
    )


def detector_bar(scanned):
    """Sticky bar above the results: one switch for all three questions."""
    names = list(DETECTORS)
    st.markdown(sliding_switch_css("detector", [DETECTORS[d]["tag"] for d in names]), unsafe_allow_html=True)
    truth = st.session_state.get("truth")
    sig = (
        '<span class="sigtag">SIG test text · never seen in training</span>'
        if truth and truth["text"] == scanned
        else ""
    )
    with st.container(key="detector_bar"):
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
                f"{detector} · macro-F1 {DETECTORS[detector]['scores']['Q1']}",
                CORAL if is_ai else GREEN,
                right=truth_chip(1, "AI" if is_ai else "human", scanned),
            )
            + parts_html(human_vs_ai(c5), HUMAN_AI_COLORS),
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
                f"{detector} · macro-F1 {DETECTORS[detector]['scores']['Q2']}",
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
            )
            + parts_html(c5, TASK_COLORS),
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
        f'<b style="color:{MODEL_COLORS[m]}">{m}</b> (word {i + 1})'
        for i, m in stable_turning_points(q3)
    )
    with st.container(key="q3"):
        st.markdown(
            section_head(
                3,
                "Which AI wrote it?",
                f"{detector} · macro-F1 {DETECTORS[detector]['scores']['Q3']}",
                "#1f6f8b",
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
            )
            + parts_html(q3, MODEL_COLORS)
            + f"<small>Answer while reading: {changes}. Read {len(q3.words)} words. Probabilities are often "
            f"over-confident.</small>",
            unsafe_allow_html=True,
        )
        left_col, right_col = st.columns([1, 1], gap="medium")
        with left_col, st.container(key="card_q3_hex"):
            st.markdown("<h3>Where the text lands</h3>", unsafe_allow_html=True)
            st.plotly_chart(
                polygon_figure(q3, MODEL_ORDER, MODEL_COLORS),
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
                stream_figure(q3, MODEL_ORDER, MODEL_COLORS),
                width="stretch",
                theme=None,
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
# cream palette (replaces the white backgrounds): page, section panels, inner cards, borders
PAGE, PAPER, CARD, LINE = "#EEEBE4", "#F5F2EC", "#FAF8F4", "#E3DDD2"
st.markdown(
    f"""
<style>
header, footer {{visibility:hidden}}
.stApp {{background:{PAGE};color:#253544}}
.stMainBlockContainer {{max-width:none!important;padding:clamp(2rem,6vh,4rem) clamp(.85rem,1.6vw,2rem)!important}}
h1, h2, h3, h4 {{color:#233b47!important}}
.st-key-editor, .panel, .results {{border-radius:1.5rem;padding:1.3rem;box-shadow:0 12px 40px #324b6612}}
.st-key-editor {{background:linear-gradient(140deg,#e4f1f2,#d9ebee);border:1px solid #bcd9de}}
.st-key-editor textarea {{color:#2b2a33!important}}
.st-key-editor textarea {{font-size:1.02rem;line-height:1.6}}
.st-key-editor button {{border:0;border-radius:999px;padding:.35rem 1.6rem;color:white;
    background:linear-gradient(110deg,#1f6f8b,#2f9e9a);box-shadow:0 6px 16px #1f6f8b55}}
.st-key-editor button:hover {{color:white;filter:brightness(.93)}}
.panel, .results {{background:{PAPER};border:1px solid {LINE}}}
.panel h2 {{font-size:1.3rem;margin:0 0 .8rem;padding:0}}
.empty {{color:#5c6f7a;padding:3rem 0;text-align:center}}
small {{color:#55686f;font-size:.8rem;line-height:1.4;display:block;margin-top:.6rem}}
.chips {{display:grid;grid-template-columns:repeat(2,1fr);gap:.7rem;margin-bottom:1rem}}
.chip {{background:#eef5f8;border-radius:1rem;padding:.7rem .9rem;color:#4d6470;font-size:.82rem}}
.chip b {{display:block;font-size:1.6rem;color:#1f3d4c;line-height:1.2}}
.cards {{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.9rem}}
.card {{border:1px solid {LINE};border-radius:1rem;padding:1.2rem 1.3rem;background:{CARD}}}
.card.wide {{grid-column:1/-1}}
.card h3 {{font-size:1rem;margin:0 0 .8rem;padding:0;display:flex;gap:.6rem;align-items:center}}
@media (max-width:1400px) {{.cards {{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media (max-width:900px) {{.cards {{grid-template-columns:1fr}} .chips {{grid-template-columns:repeat(2,1fr)}}}}
.donut {{width:6.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;margin:0 auto .8rem}}
.donut b {{width:62%;aspect-ratio:1;border-radius:50%;background:{CARD};display:grid;place-content:center;
    text-align:center;font-size:1.25rem;line-height:1;color:#1f3d4c}}
.donut span {{font-size:.62rem;font-weight:400;color:#5c6f7a}}
.pill {{color:white;font-size:.72rem;font-weight:600;padding:.15rem .6rem;border-radius:999px}}
.ring {{width:6.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;margin:0 auto .7rem;
    background:conic-gradient(var(--c) var(--p),#e8edf1 0)}}
.ring b {{width:72%;aspect-ratio:1;border-radius:50%;background:{CARD};display:grid;place-items:center;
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
.q1 {{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.4fr);gap:1rem;align-items:stretch}}
.q1 > div {{background:{CARD};border:1px solid {LINE};border-radius:1rem;padding:1.4rem}}
.q1 h3 {{font-size:.85rem;margin:1rem 0 .45rem;padding:0;color:#3a4d57!important}}
.q1 .heat h3, .q1 .duel h3 {{margin-top:0}}
@media (max-width:1200px) {{.q1, .results-grid {{grid-template-columns:1fr}}}}
.kicker {{font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;color:#5c6f7a}}
.verdict {{border-top:6px solid var(--c)!important}}
.verdict .head {{display:flex;align-items:center;gap:1rem}}
.verdict .big {{font-size:clamp(1.4rem,1.9vw,2rem);font-weight:800;color:var(--c);margin:.15rem 0;line-height:1.1}}
.vring {{flex:none;width:5.5rem;aspect-ratio:1;border-radius:50%;display:grid;place-items:center;
    background:conic-gradient({CORAL} var(--p),{GREEN} 0)}}
.vring b {{width:74%;aspect-ratio:1;border-radius:50%;background:{CARD};display:grid;place-content:center;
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
.q1 .sheat {{display:grid;grid-template-columns:1fr;gap:1.2rem}}
.sheat h3 {{margin-top:0!important}}
.hgrid {{max-height:19rem;overflow-y:auto;display:grid;gap:3px;padding-right:.4rem}}
.hrow {{display:grid;grid-template-columns:1.6rem calc(var(--n) * (.8rem + 2px)) 1.1rem minmax(0,1fr);
    gap:.6rem;align-items:center}}
.hnum {{font-size:.7rem;color:#8a96a3;text-align:right}}
.cells {{display:flex;gap:2px}}
.cells i {{flex:none;width:.8rem;height:1rem;border-radius:2px}}
.hmean {{width:1.1rem;height:1.1rem;border-radius:4px;outline:1px solid {CARD}}}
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
.result {{background:{CARD};border:1px solid {LINE};border-radius:1rem;padding:1.2rem}}
.result h4 {{font-size:.8rem;text-transform:uppercase;letter-spacing:.06em;color:#5c6f7a!important;margin:0;padding:0}}
.results .answer {{font-size:1.7rem!important;font-weight:700;margin:.3rem 0 .6rem;line-height:1.2}}
.results .answer.muted {{color:{GREY};font-size:1.2rem!important}}
.bar {{height:.55rem;background:#e8edf1;border-radius:999px;overflow:hidden}}
.bar i {{display:block;height:100%;border-radius:999px}}
.results {{margin-top:1.2rem}}
.stMainBlockContainer h1 {{font-size:clamp(2.2rem,3.2vw,3.1rem)!important;letter-spacing:-.02em}}
.panel h2 {{font-size:1.45rem!important}}
.st-key-random button {{background:{CARD}!important;color:#1f6f8b!important;border:1.5px solid #9fcbd3!important;
    box-shadow:none!important}}
.welcome .wtitle {{font-size:1.6rem!important;margin:.2rem 0 1.1rem!important;padding:0!important}}
.wcard h3 {{font-size:1.1rem!important;margin:0 0 .2rem!important;padding:0!important}}
.wcard p {{margin:0;color:#4b5d66;font-size:.92rem}}
.wtip {{margin-top:1rem;padding:.9rem 1.1rem;border-radius:1rem;background:#e4f1f2;color:#1f3d4c;font-size:.92rem;
    border:1px dashed #bcd9de}}
.sigtag {{display:inline-block;font-size:.75rem;font-weight:700;color:#1f6f8b;background:#e3f1f5;border-radius:999px;
    padding:.15rem .7rem}}
.qnum {{flex:none;width:3rem;height:3rem;border-radius:50%;display:grid;place-items:center;color:white;
    font-size:1.55rem;font-weight:800;box-shadow:0 6px 16px #24323a22}}
.qtitle h2 {{font-size:clamp(1.6rem,2.1vw,2.1rem)!important;margin:0!important;padding:0!important;line-height:1.15}}
.qsub {{font-size:.88rem;color:#5c6f7a}}
.truth {{display:inline-block;margin-top:.7rem;font-size:.85rem;padding:.25rem .8rem;border-radius:999px}}
.truth.ok {{background:#e3f4ec;color:#1f7a5a}} .truth.bad {{background:#fdeceb;color:#b0453a}}
.flag {{background:#fff6e5;border:1px solid #f2d39b;border-left:5px solid {AMBER};border-radius:.8rem;
    padding:.7rem 1rem;margin-bottom:.8rem;color:#5a4636;font-size:.92rem}}
.q1.single {{grid-template-columns:1fr;height:100%}}
.tbar .bar {{height:.8rem}}
.tbar b {{text-align:right;color:#24323a;font-size:1.05rem}}
.ans-head {{display:flex;align-items:baseline;gap:.7rem;padding-left:.8rem;border-left:6px solid var(--m)}}
.ans-head .big {{font-size:clamp(1.8rem,2.5vw,2.6rem);font-weight:800;line-height:1.05;color:var(--m)}}
.ans-head .pct {{font-size:clamp(1.4rem,1.8vw,1.9rem);font-weight:800;color:white;background:var(--m);
    padding:.05rem .6rem;border-radius:.6rem}}
.mchips {{display:flex;flex-wrap:wrap;gap:.4rem}}
.mchip {{display:inline-flex;align-items:center;gap:.4rem;font-size:.85rem;padding:.25rem .65rem;border-radius:999px;
    background:color-mix(in srgb,var(--m) 12%,{CARD});color:#24323a;border:1px solid color-mix(in srgb,var(--m) 35%,{CARD})}}
.mchip i {{width:.6rem;height:.6rem;border-radius:50%;background:var(--m)}}
.mchip b {{color:var(--m)}}
[class*="st-key-card_"] h3, .st-key-q1 h3 {{font-size:1rem!important;margin:.2rem 0 0!important;padding:0!important}}
/* --- layout: cream panels, roomy spacing --- */
.stMainBlockContainer {{max-width:1500px!important;margin:0 auto}}
.stMainBlockContainer > div > div {{gap:1.6rem}}
.panel {{padding:1.8rem 2rem!important}}
.st-key-editor {{padding:1.6rem 1.8rem!important}}
.st-key-editor_buttons {{gap:.8rem;margin-top:.4rem}}
.st-key-random button {{background:{CARD}!important}}
.chips {{display:grid;grid-template-columns:repeat(4,1fr)!important;gap:0!important;margin-bottom:1.4rem;
    background:{CARD};border:1px solid {LINE};border-radius:1rem;overflow:hidden}}
.chip {{border:0!important;border-radius:0!important;background:transparent!important;padding:1rem 1.3rem!important}}
.chip + .chip {{border-left:1px solid {LINE}!important}}
.cards {{gap:1.2rem!important}}
.wcard {{display:flex;gap:1.1rem;align-items:center;background:{CARD};border:1px solid {LINE};border-radius:1rem;
    padding:1.1rem 1.3rem;margin-bottom:.9rem}}
.st-key-detector_bar {{position:sticky;top:.8rem;z-index:50;align-self:center;width:min(100%,44rem);
    margin:2rem auto;background:linear-gradient(135deg,#1f3d4cf7,#173240f7);backdrop-filter:blur(8px);
    border:1px solid #2d5466;border-radius:1.6rem;padding:1.2rem 1.6rem 1.1rem;
    box-shadow:0 18px 44px #10222d55;text-align:center}}
.st-key-detector_bar [data-testid="stButtonGroup"] {{display:flex;justify-content:center}}
.dkicker, .dnote {{text-align:center}}
.dkicker {{color:#cfe3e8;font-size:.95rem;letter-spacing:.01em}}
.dkicker b {{color:white;font-size:1.05rem}}
.dnote p {{margin:0 0 .4rem;color:#b9cfd6;font-size:.88rem;line-height:1.45}}
.st-key-detector_bar .sigtag {{background:#2d5466;color:#bff0e6}}
.st-key-q1, .st-key-q2, .st-key-q3 {{background:{PAPER};border:1px solid {LINE};border-radius:1.6rem;
    padding:2rem 2.2rem;box-shadow:0 12px 40px #3a33260f;margin-top:.6rem}}
.qtitle {{display:flex;align-items:center;gap:1.1rem;padding-bottom:1.2rem;border-bottom:1px solid {LINE}}}
.qright {{margin-left:auto}}
.qright .truth {{margin-top:0}}
[class*="st-key-card_"] {{background:{CARD};border:1px solid {LINE};border-radius:1.1rem;padding:1.4rem 1.5rem}}
.answer-bar {{display:flex;flex-wrap:wrap;align-items:center;gap:.8rem 1.6rem;background:{CARD};
    border:1px solid {LINE};border-radius:1.1rem;padding:1.2rem 1.5rem}}
.answer-bar + small {{margin-top:.9rem}}
.tbar {{display:grid;grid-template-columns:5.5rem 1fr 3rem;align-items:center;gap:.8rem;margin:1.5rem 0;
    font-size:1rem;font-weight:700}}
.flag {{margin-bottom:1rem!important}}
.q1 {{gap:1.4rem!important}}
.mchip {{padding:.3rem .75rem!important}}
@media (max-width:900px) {{.chips {{grid-template-columns:repeat(2,1fr)!important}}}}
/* text box: Streamlit's own root wrapper (stTextAreaRootElement) draws the outer border, so round that one and
   make every layer inside it borderless and rounded too */
.st-key-editor [data-testid="stTextAreaRootElement"] {{border:1.5px solid #bcd9de!important;border-radius:1.1rem!important;
    overflow:hidden;background:{CARD}!important;box-shadow:none!important;outline:none!important}}
.st-key-editor [data-testid="stTextAreaRootElement"]:focus-within {{border-color:#2f9e9a!important;
    box-shadow:0 0 0 3px #2f9e9a22!important}}
.st-key-editor [data-baseweb="textarea"], .st-key-editor [data-baseweb="textarea"] > div,
.st-key-editor textarea {{border:0!important;border-radius:1.1rem!important;background:{CARD}!important;
    box-shadow:none!important;outline:none!important}}
/* breathing room between the blocks inside each section (the keyed container is the flex column) */
.st-key-q1, .st-key-q2, .st-key-q3 {{gap:1.7rem!important}}
[class*="st-key-card_"] {{gap:.9rem!important}}
.st-key-detector_bar {{align-items:center;gap:.6rem!important}}
.qtitle {{padding-bottom:1.5rem!important}}
.qsub {{margin-top:.4rem;line-height:1.45}}
.flag {{margin-bottom:1.2rem!important}}
.answer-bar + small {{display:block;margin-top:1.1rem!important}}
.parts {{background:{CARD};border:1px solid {LINE};border-radius:1.1rem;padding:1rem 1.3rem;margin-top:1.1rem}}
.plist {{display:flex;flex-wrap:wrap;gap:.6rem;margin:.6rem 0 .2rem}}
.part {{display:flex;flex-direction:column;gap:.1rem;padding:.45rem .9rem;border-radius:.8rem;
    border-left:5px solid var(--m);background:color-mix(in srgb,var(--m) 10%,{CARD})}}
.part small {{margin:0;font-size:.72rem;color:#5c6f7a}}
.part b {{color:var(--m);font-size:1rem}}
.wnote {{margin-top:.5rem!important}}
.waffle i {{cursor:help}}
.apptitle {{text-align:center;font-size:clamp(2.4rem,3.4vw,3.3rem)!important;font-weight:800;color:#233b47;letter-spacing:-.02em;margin:.4rem 0 .2rem!important;padding:0!important}}
/* likely-human badge beside the Q2 / Q3 title */
.qhead {{display:flex;align-items:center;flex-wrap:wrap;gap:.6rem 1.2rem}}
.qhead h2 {{margin:0!important}}
.hflag {{display:flex;align-items:center;gap:.75rem;padding:.55rem 1.1rem .55rem .85rem;border-radius:999px;
    background:#fff1d6;border:1.5px solid #f0c46e;box-shadow:0 4px 14px #d9922e26;max-width:34rem}}
.hflag b {{display:block;color:#8a5a12;font-size:1.02rem;line-height:1.25}}
.hflag small {{display:block;color:#7a6346;font-size:.84rem;line-height:1.3;margin-top:.1rem}}
.hdot {{flex:none;width:.85rem;height:.85rem;border-radius:50%;background:{AMBER};box-shadow:0 0 0 4px #d9922e33}}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<h1 class="apptitle">AI Scanner</h1>', unsafe_allow_html=True)
with st.container(key="editor"):
    text = st.text_area(
        "Paragraph to scan",
        height=230,
        key="input_text",
        label_visibility="collapsed",
        placeholder="Paste or write your paragraph here…",
    )
    with st.container(horizontal=True, key="editor_buttons"):
        scan = st.button("Scan", icon=":material/search:")
        st.button(
            "Random SIG text",
            icon=":material/casino:",
            on_click=pick_random_sig,
            key="random",
        )
body = details_html(text) if text.strip() else welcome_html()
title = "<h2>Paragraph details</h2>" if text.strip() else ""
st.markdown(f'<section class="panel">{title}{body}</section>', unsafe_allow_html=True)

if scan and not text.strip():
    st.warning("Enter a paragraph before scanning.")
elif scan:
    st.session_state["scanned"] = (
        text  # keep the results when the detector switch reruns the page
    )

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
    q1_section(detector, scanned, c5, is_ai)
    q2_section(detector, scanned, c5, is_ai)
    q3_section(detector, scanned, paths["q3"], is_ai, final5["human"])
