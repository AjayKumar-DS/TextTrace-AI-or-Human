"""How much each word pushes the TF-IDF detector toward AI (+) or human (-), for the scanned text."""

import re
from collections import Counter

import numpy as np

from models.reading_path import MAX_PARTS, N_WORDS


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


def word_evidence(clf, text):
    """Score each whitespace-separated word by how far it pushes the 5-class model toward AI (+) or human (-)."""
    chunks = list(re.finditer(r"\S+", text))[:N_WORDS]  # same truncation as TextClassifier.preprocess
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
    p = min(max(float(proba[h]), 1e-9), 1 - 1e-9)
    bias = (sum(scores) - np.log((1 - p) / p)) / max(len(chunks), 1)
    return chunks, [float(s - bias) for s in scores]


def word_evidence_parts(clf, text, n_words=N_WORDS, max_parts=MAX_PARTS):
    """word_evidence run on every 150-word part, so every word gets a colour (not only the first 150)."""
    matches = list(re.finditer(r"\S+", text))[: n_words * max_parts]
    chunks, scores = [], []
    for k in range(0, len(matches), n_words):
        part = matches[k : k + n_words]
        start = part[0].start()
        c, sc = word_evidence(clf, text[start : part[-1].end()])
        chunks += [_Shifted(m, start) for m in c]
        scores += sc
    return chunks, scores


def word_totals(chunks, scores):
    """Each distinct word's total push over the text (case and edge punctuation ignored) and how often it is used."""
    totals, uses = Counter(), Counter()
    for m, s in zip(chunks, scores):
        if key := re.sub(r"^\W+|\W+$", "", m.group().casefold()):
            totals[key] += s
            uses[key] += 1
    return dict(totals), dict(uses)
