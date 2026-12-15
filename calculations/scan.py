"""Everything the app knows about one scanned text, computed once and cached by the text."""

from dataclasses import dataclass

import streamlit as st

from calculations.word_evidence import word_evidence_parts, word_totals
from models.classifier import TextClassifier
from models.reading_path import ReadingPath, tfidf_reading_paths


@dataclass(frozen=True)
class Scan:
    text: str
    chunks: list  # the scanned words (regex matches) and, in the same order, each word's push (+ AI, - human)
    scores: list
    totals: dict  # each distinct word's total push, and how often it is used
    uses: dict
    c5: ReadingPath  # answer after every word read: human / polish / rewrite / generate / scratch (Questions 1 and 2)
    q3: ReadingPath  # the same for the six AI models (Question 3)
    final5: dict  # the final probabilities
    final_q3: dict
    is_ai: bool  # the verdict: the most likely of the 5 writing classes is not "human"


@st.cache_resource
def load_classifier():
    return TextClassifier()


@st.cache_resource(max_entries=32, show_spinner=False)
def scan(text: str) -> Scan:
    classifier = load_classifier()
    chunks, scores = word_evidence_parts(classifier, text)
    totals, uses = word_totals(chunks, scores)
    paths = tfidf_reading_paths(classifier, text)
    c5, q3 = paths["c5"], paths["q3"]
    final5 = c5.final()
    return Scan(text, chunks, scores, totals, uses, c5, q3, final5, q3.final(),
                is_ai=max(final5, key=final5.get) != "human")
