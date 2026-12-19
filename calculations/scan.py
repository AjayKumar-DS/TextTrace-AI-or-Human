"""Runs the detector on a text and keeps every number the page needs."""

from dataclasses import dataclass

import streamlit as st

from calculations.word_evidence import word_pushes, word_totals
from models.classifier import TextClassifier
from models.reading_path import ReadingPath, reading_paths


@dataclass(eq=False)  # eq=False: so a scan can be used as a cache key
class Scan:
    text: str
    matches: list  # the words, with their place in the text
    pushes: list  # how hard each word pushes: + AI, - human
    totals: dict  # word -> total push
    uses: dict  # word -> how often it is used
    c5: ReadingPath  # human and the four tasks, after every word (Questions 1 and 2)
    q3: ReadingPath  # the six models, after every word (Question 3)
    final5: dict  # the last answer of each path
    final_q3: dict
    is_ai: bool
    task: str
    model: str


@st.cache_resource
def load_classifier():
    return TextClassifier()


@st.cache_resource(max_entries=32, show_spinner=False)
def scan(text: str) -> Scan:
    classifier = load_classifier()
    matches, pushes = word_pushes(classifier, text)
    paths = reading_paths(classifier, text)
    final5, final_q3 = paths["c5"].final(), paths["q3"].final()
    return Scan(text, matches, pushes, *word_totals(matches, pushes), paths["c5"], paths["q3"], final5, final_q3,
                is_ai=max(final5, key=final5.get) != "human",
                task=max((t for t in final5 if t != "human"), key=final5.get),
                model=max(final_q3, key=final_q3.get))
