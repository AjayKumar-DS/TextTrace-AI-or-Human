"""
Reading paths: how each answer changes while a text is read, word by word.

Every detector returns the same thing for one text, so the app can switch between them and draw the same figures:
    {"c5": ReadingPath over human / generate / polish / rewrite / scratch   (Questions 1 and 2),
     "q3": ReadingPath over the six AI models                              (Question 3)}

- tfidf_reading_paths: the TF-IDF 5-class and Q3 LRs already loaded by TextClassifier, run again on every word
  prefix (the classifier itself is not changed).

Usage:
    from models.reading_path import tfidf_reading_paths
    paths = tfidf_reading_paths(classifier, "Your text here")
    paths["q3"].proba[-1]   # final 6 probabilities, same order as paths["q3"].classes
"""

import re
from dataclasses import dataclass

import numpy as np

N_WORDS = 150  # same cut as TextClassifier.preprocess and the training data


@dataclass
class ReadingPath:
    detector: str
    classes: list[str]  # column order of proba
    words: list[
        str
    ]  # the words that were read (first 150, fewer if the decoder hit its token limit)
    proba: np.ndarray  # (len(words), len(classes)): answer after reading words[0..i]
    spans: list[tuple[int, int]] | None = None  # (first, last + 1) index in words of each 150-word part

    def final(self) -> dict[str, float]:
        return dict(zip(self.classes, self.proba[-1].tolist()))


MAX_PARTS = 10  # read at most 10 x 150 = 1,500 words


def cut_words(text: str, n_words: int = N_WORDS) -> list[str]:
    return text.split()[:n_words]


def split_parts(text: str, n_words: int = N_WORDS, max_parts: int = MAX_PARTS) -> list[str]:
    """Consecutive 150-word parts, the same length the models were trained on."""
    words = text.split()[: n_words * max_parts]
    return [" ".join(words[i : i + n_words]) for i in range(0, len(words), n_words)]


def join_parts(parts: list[ReadingPath]) -> ReadingPath:
    """One path over the whole text. After word j of part k the answer is the word-weighted average of the finished
    parts' final answers and part k read up to word j, so the last step is the word-weighted average of all parts."""
    rows, words, spans = [], [], []
    done_sum, done_n = 0.0, 0
    for p in parts:
        n = len(p.words)
        read = np.arange(1, n + 1)[:, None]
        rows.append((done_sum + read * p.proba) / (done_n + read))
        spans.append((len(words), len(words) + n))
        words += p.words
        done_sum, done_n = done_sum + n * p.proba[-1], done_n + n
    return ReadingPath(parts[0].detector, parts[0].classes, words, np.vstack(rows), spans)


def read_in_parts(read_one, text: str) -> dict[str, ReadingPath]:
    """read_one(part) -> {"c5": path, "q3": path} for one 150-word part; this runs it on every part and joins them."""
    per_part = [read_one(part) for part in split_parts(text)]
    per_part = [p for p in per_part if len(p["c5"].words)]
    return {key: join_parts([p[key] for p in per_part]) for key in per_part[0]}


def tfidf_reading_paths(classifier, text: str) -> dict[str, ReadingPath]:
    """Run the TextClassifier's TF-IDF models on every word prefix of every part (does not change the classifier)."""
    return read_in_parts(lambda part: _tfidf_read_part(classifier, part), text)


def _tfidf_read_part(classifier, text: str) -> dict[str, ReadingPath]:
    words = cut_words(text)
    X = classifier.vectorizer.transform(
        [" ".join(words[: i + 1]) for i in range(len(words))]
    ).tocsr()
    return {
        key: ReadingPath(
            detector="TF-IDF LR",
            classes=[str(c) for c in model.classes_],
            words=words,
            proba=model.predict_proba(X),
        )
        for key, model in (
            ("c5", classifier.model_5class),
            ("q3", classifier.model_6class),
        )
    }


def human_vs_ai(path: ReadingPath) -> ReadingPath:
    """Question 1 view of a 5-class path: P(human) and P(AI) = everything else."""
    h = path.proba[:, path.classes.index("human")]
    return ReadingPath(path.detector, ["human", "AI"], path.words, np.c_[h, 1 - h], path.spans)


def stable_turning_points(path: ReadingPath, min_run: int = 3) -> list[tuple[int, str]]:
    """(word index, class) each time the leading class changes, starting with word 0. A new leader only counts once
    it stays ahead for min_run words (hides flicker)."""
    lead = path.proba.argmax(1)
    changes = [(i, path.classes[lead[i]]) for i in range(len(lead)) if i == 0 or lead[i] != lead[i - 1]]
    runs = []  # [start, class, length]
    for i, cls in changes:
        if runs:
            runs[-1][2] = i - runs[-1][0]
        runs.append([i, cls, 0])
    runs[-1][2] = len(path.proba) - runs[-1][0]
    kept = [r for r in runs[:-1] if r[2] >= min_run] + runs[-1:]
    out = []
    for start, cls, _ in kept:
        if not out or out[-1][1] != cls:
            out.append((start, cls))
    return out


def fragment(words: list[str], i: int, n: int = 12) -> str:
    """The last n words read up to word i, for hover labels."""
    shown = " ".join(words[max(0, i + 1 - n) : i + 1])
    return ("… " if i + 1 > n else "") + re.sub(r"[<>]", "", shown)
