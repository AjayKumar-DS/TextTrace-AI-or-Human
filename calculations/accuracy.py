"""How often the detector is right on the 59,039 test texts, or on a part of them."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

AI_OR_HUMAN, TASK, MODEL = VIEWS = ["AI or human", "Writing task", "Which model"]
LABELS = ["human", "ai_modified", "ai_generated"]
TASKS = ["scratch", "generate", "polish", "rewrite"]
MODELS = ["gpt_4o", "claude", "gemini", "qwen", "llama", "deepseek"]
TASK_LABEL = {"polish": "ai_modified", "rewrite": "ai_modified", "generate": "ai_generated", "scratch": "ai_generated"}
PLACES = {"aita_nta": "Reddit", "aita_yta": "Reddit", "oeq": "Questions", "mirage_dig": "DIG", "mirage_sig": "SIG"}
SOURCES = ["ICLR", "NeurIPS", "Reddit", "Questions", "DIG", "SIG"]


@dataclass(frozen=True)
class Subset:
    """The texts chosen in the dataset explorer. Empty = all."""
    source: str = ""
    writer: str = ""  # "human" or an AI model
    picked: tuple = ()  # like "DIG" or "ICLR 2017"


@st.cache_data(show_spinner=False)
def _test_texts():
    """All test texts with source, year and writer."""
    d = pd.read_parquet("data/app_inputs/corpus_predictions.parquet")
    # only conference reviews have a year, and it is in their id: ICLR2017-...
    conference = d["id"].str.extract(r"^(ICLR|NeurIPS)(\d{4})-")
    d["year"] = conference[1]
    d["source"] = conference[0].fillna(d["source"].map(PLACES))
    d["writer"] = d["model"].where(d["label"] != "human", "human")
    return d


def _question(view, subset):
    """The chosen texts, their true answers, the detector's answers, and which are right."""
    d = _test_texts()
    # writing task and model only make sense for AI texts
    keep = pd.Series(True, d.index) if view == AI_OR_HUMAN else d["label"] != "human"
    if subset.source:
        keep &= d["source"] == subset.source
    if subset.writer:
        keep &= d["writer"] == subset.writer
    if subset.picked:
        keep &= d["source"].isin(subset.picked) | (d["source"] + " " + d["year"].fillna("")).isin(subset.picked)
    d = d[keep]
    if view == AI_OR_HUMAN:
        called = pd.Series(np.where(d["p_ai"] >= 0.5, "AI", "human"), d.index)
        return d, d["label"], called, (d["label"] == "human") == (called == "human")
    key = "task" if view == TASK else "model"
    return d, d[key], d[f"pred_{key}"], d[key] == d[f"pred_{key}"]


@st.cache_data(show_spinner=False)
def confusion(view, subset=Subset()):
    """The matrix: texts per cell, which cells are right, and the names (rows = true, columns = detector)."""
    if view == AI_OR_HUMAN:
        rows, cols = LABELS, ["human", "AI"]
        correct = np.array([[True, False], [False, True], [False, True]])
    else:
        rows = cols = TASKS if view == TASK else MODELS
        correct = np.eye(len(rows), dtype=bool)
    _, true, called, _ = _question(view, subset)
    counts = pd.crosstab(true, called).reindex(index=rows, columns=cols, fill_value=0).to_numpy()
    return counts, correct, rows, cols


@st.cache_data(show_spinner=False)
def mistakes(view, subset, by):
    """How many texts each group has, and how many are wrong."""
    d, _, _, right = _question(view, subset)
    return d.assign(wrong=~right).groupby(by)["wrong"].agg(texts="size", wrong="sum").reset_index()


def detector_answer(view, scan):
    """The column of the scanned text."""
    return {AI_OR_HUMAN: "AI" if scan.is_ai else "human", TASK: scan.task, MODEL: scan.model}[view]


def true_answer(view, truth):
    """The row of the scanned text, or None when it has none."""
    if not truth:
        return None
    if view == AI_OR_HUMAN:
        return TASK_LABEL.get(truth["task"], "human")
    return truth["task" if view == TASK else "model"] if truth["label"] != "human" else None
