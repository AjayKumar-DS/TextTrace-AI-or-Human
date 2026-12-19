"""How the detector's answer changes while a text is read, word by word."""

import re
from dataclasses import dataclass

import numpy as np

N_WORDS, MAX_PARTS = 150, 10  # trained on 150-word texts, so long texts are read in parts


@dataclass(eq=False)  # eq=False: so a path can be used as a cache key
class ReadingPath:
    classes: list[str]
    words: list[str]
    proba: np.ndarray  # one row per word read, one column per class
    spans: list[tuple[int, int]]  # start and end of each part

    def ordered(self, order):
        """The probabilities with the columns in this order."""
        return self.proba[:, [self.classes.index(c) for c in order]]

    def never_ahead(self) -> dict[str, int]:
        """Classes that are never first, and the word where each was strongest."""
        lead = self.proba.argmax(1)
        return {c: int(self.proba[:, j].argmax()) for j, c in enumerate(self.classes) if j not in lead}

    def lead_note(self, name) -> str:
        """Hover text: how long this class was first."""
        if (i := self.never_ahead().get(name)) is not None:
            return f"never ahead, strongest after word {i + 1}"
        return f"ahead after {(self.proba.argmax(1) == self.classes.index(name)).sum()} of {len(self.words)} words"

    def final(self) -> dict[str, float]:
        return dict(zip(self.classes, self.proba[-1].tolist()))


def reading_paths(classifier, text: str) -> dict[str, ReadingPath]:
    """Ask both models again after every word. c5 = human and the writing tasks, q3 = the AI models."""
    words = text.split()[: N_WORDS * MAX_PARTS]
    spans = [(a, min(a + N_WORDS, len(words))) for a in range(0, len(words), N_WORDS)]
    X = classifier.vectorizer.transform([" ".join(words[a : i + 1]) for a, b in spans for i in range(a, b)])
    return {key: ReadingPath([str(c) for c in model.classes_], words, _join_parts(model.predict_proba(X), spans), spans)
            for key, model in (("c5", classifier.model_5class), ("q3", classifier.model_6class))}


def _join_parts(proba, spans):
    """One path over all parts: the average answer so far, where longer parts count more."""
    joined, finished = np.empty_like(proba), 0.0
    for a, b in spans:
        read = np.arange(1, b - a + 1)[:, None]  # words read in this part
        joined[a:b] = (finished + read * proba[a:b]) / (a + read)
        finished = finished + (b - a) * proba[b - 1]
    return joined


def human_vs_ai(path: ReadingPath) -> ReadingPath:
    """Human against all four AI tasks together."""
    h = path.proba[:, path.classes.index("human")]
    return ReadingPath(["human", "AI"], path.words, np.c_[h, 1 - h], path.spans)


def turning_points(path: ReadingPath, min_run: int = 3) -> list[tuple[int, str]]:
    """Where a new class takes the lead. It must stay first for min_run words, to hide flicker."""
    lead = path.proba.argmax(1)
    starts = [0, *(np.flatnonzero(np.diff(lead)) + 1).tolist()]
    leaders = []
    for start, end in zip(starts, starts[1:] + [len(lead)]):
        name = path.classes[lead[start]]
        long_enough = end - start >= min_run or end == len(lead)
        if long_enough and (not leaders or leaders[-1][1] != name):
            leaders.append((start, name))
    return leaders[1:]  # the first leader is not a change


def fragment(words: list[str], i: int, n: int = 12) -> str:
    """Hover text: the last n words read."""
    shown = " ".join(words[max(0, i + 1 - n) : i + 1])
    return ("… " if i + 1 > n else "") + re.sub(r"[<>]", "", shown)
