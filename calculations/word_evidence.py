"""How much each word pushes the detector toward AI (+) or human (-)."""

import re
from collections import Counter

import numpy as np

from models.reading_path import MAX_PARTS, N_WORDS


def word_pushes(clf, text):
    """Every word of the text and its push."""
    matches = list(re.finditer(r"\S+", text))[: N_WORDS * MAX_PARTS]
    words = [m.group() for m in matches]
    return matches, [push for i in range(0, len(words), N_WORDS) for push in _part_pushes(clf, words[i : i + N_WORDS])]


def _part_pushes(clf, words):
    """The pushes in one 150-word part. Together they add up to log(P(AI) / P(human))."""
    X = clf.vectorizer.transform([" ".join(words)]).tocsr()
    model = clf.model_5class
    proba = model.predict_proba(X)[0]
    human = model.classes_ == "human"
    p_human = float(np.clip(proba[human][0], 1e-9, 1 - 1e-9))

    # pull of each feature = its value x (AI weight - human weight); likely AI tasks count more
    weights = model.coef_[:, X.indices]
    ai_mix = proba[~human] / proba[~human].sum()
    pull = dict(zip(X.indices, X.data * (ai_mix @ weights[~human] - weights[human][0])))

    # find the words behind each feature: single words, word pairs and pieces of words
    word_vec, char_vec = (t for _, t in clf.vectorizer.transformer_list)
    prepare, tokenize, grams = word_vec.build_preprocessor(), word_vec.build_tokenizer(), char_vec.build_analyzer()
    tokens = [(i, t) for i, w in enumerate(words) for t in tokenize(prepare(w))]
    hits = [((i,), word_vec.vocabulary_.get(t)) for i, t in tokens]
    hits += [((i, j), word_vec.vocabulary_.get(f"{a} {b}")) for (i, a), (j, b) in zip(tokens, tokens[1:])]
    n_words = len(word_vec.vocabulary_)  # the pieces are numbered after the words
    hits += [((i,), char_vec.vocabulary_[g] + n_words)
             for i, w in enumerate(words) for g in grams(w) if g in char_vec.vocabulary_]

    # share each pull between the words it comes from
    seen = Counter(feature for _, feature in hits)
    pushes = np.zeros(len(words))
    for ids, feature in hits:
        if feature in pull:
            for i in ids:
                pushes[i] += pull[feature] / seen[feature] / len(ids)
    # share what is left (the model's starting value), so the sum is exact
    return (pushes + (np.log((1 - p_human) / p_human) - pushes.sum()) / len(words)).tolist()


def word_totals(matches, pushes):
    """Total push and number of uses per word. "The" and "the," count as the same word."""
    totals, uses = Counter(), Counter()
    for m, push in zip(matches, pushes):
        if word := re.sub(r"^\W+|\W+$", "", m.group().casefold()):
            totals[word] += push
            uses[word] += 1
    return dict(totals), dict(uses)


def strongest_words(totals, n):
    """The n strongest words for human and for AI, as (word, strength)."""
    ranked = sorted(totals.items(), key=lambda item: item[1])
    human = [(w, -s) for w, s in ranked[:n] if s < 0]
    ai = [(w, s) for w, s in ranked[::-1][:n] if s > 0]
    return human, ai
