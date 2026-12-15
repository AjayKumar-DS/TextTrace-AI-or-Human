"""How often the detector is right on the 59,039 held-out test texts, for the confusion matrix.

Rows are the true answer, columns the detector's answer:
- "AI or human": every test text, called AI when its AI score is at least 0.5.
- "Writing task" / "Which model": AI test texts only, as in the evaluation (these questions are only asked for AI).
"""

import numpy as np
import pandas as pd

VIEWS = ["AI or human", "Writing task", "Which model"]
LABELS = ["human", "ai_modified", "ai_generated"]
LABEL_NAME = {"human": "Human", "ai_modified": "AI-modified", "ai_generated": "AI-generated"}
TASKS = ["scratch", "generate", "polish", "rewrite"]
MODELS = ["gpt_4o", "claude", "gemini", "qwen", "llama", "deepseek"]
TASK_LABEL = {"polish": "ai_modified", "rewrite": "ai_modified", "generate": "ai_generated", "scratch": "ai_generated"}


def load_test_predictions(path="data/app_inputs/corpus_predictions.parquet"):
    """The detector's answers for every held-out test text (built by scripts/make_app_data.py)."""
    d = pd.read_parquet(path)
    d["model"] = d["model"].fillna("")
    return d


def is_correct(view, r, c):
    """AI or human: row 0 (human) is right in column 0, the AI rows in column 1. Otherwise: the diagonal."""
    return (r == 0) == (c == 0) if view == VIEWS[0] else r == c


def confusion(d, view):
    """(counts, row classes, column classes, accuracy) for one view."""
    if view == VIEWS[0]:
        called_ai = d["p_ai"].to_numpy() >= 0.5
        counts = np.array([[int(((d["label"] == lab).to_numpy() & (called_ai == ai)).sum()) for ai in (False, True)]
                           for lab in LABELS])
        rows, cols = LABELS, ["human", "AI"]
    else:
        ai = d[d["label"] != "human"]
        truth, pred, classes = (ai["task"], ai["pred_task"], TASKS) if view == VIEWS[1] else (
            ai["model"], ai["pred_model"], MODELS)
        counts = pd.crosstab(truth, pred).reindex(index=classes, columns=classes, fill_value=0).to_numpy()
        rows = cols = classes
    total = counts.sum()
    right = sum(counts[r, c] for r in range(len(rows)) for c in range(len(cols)) if is_correct(view, r, c))
    return counts, rows, cols, float(right / total) if total else 0.0


def text_in_matrix(d, view, final5, final_models, truth=None):
    """Where the scanned text falls: the column of the detector's answer (same rules as the app's answers), the row of
    its true answer when known (Random SIG text, else None), and how often that answer is right over the test set
    (the column's precision). Returns (column, row, called, precision, n texts with that answer)."""
    if view == VIEWS[0]:
        is_ai = max(final5, key=final5.get) != "human"
        col, called = int(is_ai), "AI" if is_ai else "human"
        row = None if truth is None else (0 if truth["label"] == "human" else
                                          1 + (TASK_LABEL[truth["task"]] == "ai_generated"))
        hit = d[(d["p_ai"] >= 0.5) == is_ai]
        right = (hit["label"] != "human") == is_ai
    else:
        classes, key, pred_key = (TASKS, "task", "pred_task") if view == VIEWS[1] else (MODELS, "model", "pred_model")
        final = {c: final5[c] for c in TASKS} if view == VIEWS[1] else final_models
        called = max(final, key=final.get)
        col = classes.index(called)
        row = classes.index(truth[key]) if truth is not None and truth[key] in classes else None
        hit = d[(d["label"] != "human") & (d[pred_key] == called)]
        right = hit[key] == called
    return col, row, called, float(right.mean()) if len(hit) else 0.0, len(hit)
