"""One-page summary: the three answers for the scanned text, how far to trust each one (from the held-out test set),
a short story that ties them together, and one chart per question that puts the text among the test texts.

Trust figures are precision on the test set: "when the detector gives this answer, how often is it right?". They come
from the TF-IDF detector (app_data/corpus_predictions.parquet and app_data/gallery_probs.parquet).
"""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.viz.corpus_views import GEN_C, HUMAN_C, INK, MUTED, base_layout, load_predictions
from src.viz.gallery import load_probs
from src.viz.reading_figures import MODEL_COLORS, MODEL_ORDER, TASK_COLORS

TASKS = ["polish", "rewrite", "generate", "scratch"]
GOOD = 0.85  # precision at or above this reads as "reliable"


# --- trust: how often an answer is right on the test set ------------------------------------------------------------

@st.cache_data(show_spinner=False)
def q1_trust(called_ai):
    d = load_predictions()
    called = d[d["pred_ai"] == called_ai]
    right = (called["label"] != "human") if called_ai else (called["label"] == "human")
    by_part = {p: float(right[called["part"] == p].mean()) for p in ("B-test", "SIG")}
    return float(right.mean()), by_part, len(called)


@st.cache_data(show_spinner=False)
def answer_trust(column, pred_column, answer):
    """Precision of `answer` overall and per test set, plus the true class it is most often confused with."""
    d = load_probs()
    said = d[d[pred_column] == answer]
    if said.empty:
        return None
    right = said[column] == answer
    by_part = {p: float(right[said["part"] == p].mean()) if (said["part"] == p).any() else None
               for p in ("B-test", "SIG")}
    wrong = said.loc[~right, column].value_counts()
    other = (wrong.index[0], float(wrong.iloc[0] / len(said))) if len(wrong) else None
    return dict(overall=float(right.mean()), by_part=by_part, other=other, n=len(said))


def _pct(v):
    return "–" if v is None else f"{v:.0%}"


def _trust_line(overall, by_part, other=None):
    ok = overall >= GOOD and min(v for v in by_part.values() if v is not None) >= GOOD
    icon = "✓" if ok else "⚠"
    text = f"Right {overall:.0%} of the time on the test set (B-test {_pct(by_part['B-test'])} · SIG {_pct(by_part['SIG'])})"
    if other and not ok:
        text += f". Most often really <b>{escape(other[0])}</b> ({other[1]:.0%})"
    return f'<div class="trust {"ok" if ok else "warn"}"><span>{icon}</span><div>{text}.</div></div>'


# --- answer cards and the story --------------------------------------------------------------------------------------

def cards_html(result):
    """Three answer cards, Q1 -> Q2 -> Q3. `result` is None before a scan."""
    def card(num, question, answer, pct, color, trust, off=False, note=""):
        cls = "acard off" if off else "acard"
        return (f'<div class="{cls}"><div class="aq"><span class="anum">{num}</span>{question}</div>'
                f'<div class="abig" style="color:{color}">{answer}<span class="apct">{pct}</span></div>'
                f"{note}{trust}</div>")

    arrow = '<div class="aarrow">→</div>'
    if result is None:
        dash = '<span class="adash">–</span>'
        empty = '<div class="trust">Scan a text to see the answer and how far to trust it.</div>'
        return ('<div class="cards">' + card(1, "AI or human?", dash, "", INK, empty) + arrow
                + card(2, "Which writing task?", dash, "", INK, empty) + arrow
                + card(3, "Which AI model?", dash, "", INK, empty) + "</div>")

    is_ai, p_ai = result["is_ai"], result["p_ai"]
    t1 = q1_trust(is_ai)
    c1 = card(1, "AI or human?", "AI" if is_ai else "Human", f"{p_ai if is_ai else 1 - p_ai:.0%}",
              GEN_C if is_ai else HUMAN_C, _trust_line(*t1[:2]))
    off_note = "" if is_ai else '<div class="anote">Only asked for AI texts · closest answer shown</div>'
    task, model = result["task"], result["model"]
    t2, t3 = answer_trust("task", "pred_task", task), answer_trust("model", "pred_model", model)
    c2 = card(2, "Which writing task?", escape(task), f"{result['task_p']:.0%}", TASK_COLORS[task],
              _trust_line(t2["overall"], t2["by_part"], t2["other"]) if t2 else "", off=not is_ai, note=off_note)
    c3 = card(3, "Which AI model?", escape(model), f"{result['model_p']:.0%}", MODEL_COLORS[model],
              _trust_line(t3["overall"], t3["by_part"], t3["other"]) if t3 else "", off=not is_ai, note=off_note)
    return f'<div class="cards">{c1}{arrow}{c2}{arrow}{c3}</div>'


def story_html(result):
    """The findings for this text in three sentences, one per research question."""
    if result is None:
        return ('<div class="story"><b>How to read this page.</b> Paste a text or pick a random SIG text (a source the '
                "detector never saw while training) and press Scan. The three cards answer our research questions in "
                "order; the charts below place your text among the 59,039 held-out test texts, so you can see how much "
                "each answer is worth.</div>")
    is_ai, p_ai = result["is_ai"], result["p_ai"]
    task, model = result["task"], result["model"]
    t1 = q1_trust(is_ai)
    s1 = (f"<b>Q1.</b> The detector reads this text as <b>{'AI-written' if is_ai else 'human-written'}</b> "
          f"({p_ai if is_ai else 1 - p_ai:.0%} sure). ")
    if min(t1[1].values()) >= GOOD:
        s1 += f"That is our most reliable answer: right {t1[0]:.0%} of the time on held-out texts."
    else:
        s1 += (f"When it says this it is right {t1[1]['B-test']:.0%} of the time on familiar sources, but only "
               f"{t1[1]['SIG']:.0%} on a new one: AI texts from an unseen source often pass as human.")
    if not is_ai:
        return (f'<div class="story">{s1} Questions 2 and 3 are only asked for AI texts, so the cards beside show what '
                "the detector would answer <i>if</i> it were AI, faded.</div>")
    t2, t3 = answer_trust("task", "pred_task", task), answer_trust("model", "pred_model", model)
    runner = sorted(((v, k) for k, v in result["tasks"].items() if k != task), reverse=True)[0]
    if task in ("polish", "rewrite"):
        s2 = (f"<b>Q2.</b> It looks <b>{task}ed</b> ({result['task_p']:.0%}, next {runner[1]} {runner[0]:.0%}). "
              f"Polish and rewrite are the pair the detector mixes up most: when it says {task} it is right only "
              f"{t2['overall']:.0%} of the time. It can tell the text was modified, much less how.")
    else:
        s2 = (f"<b>Q2.</b> It looks <b>{'generated from a prompt' if task == 'generate' else 'written from scratch'}"
              f"</b> ({result['task_p']:.0%}), an answer that is right {t2['overall']:.0%} of the time: fully "
              "generated text is easy to recognise.")
    sig = t3["by_part"]["SIG"]
    s3 = (f"<b>Q3.</b> Its best guess for the model is <b>{model}</b> ({result['model_p']:.0%}). On the sources it was "
          f"trained on, that answer is right {_pct(t3['by_part']['B-test'])} of the time")
    if sig is not None:
        s3 += f", on a new source only {_pct(sig)}"
    if t3["other"]:
        s3 += f"; the usual mix-up is <b>{t3['other'][0]}</b>"
    s3 += ". Telling the models apart is what breaks first when the source changes."
    return f'<div class="story">{s1} {s2} {s3}</div>'


# --- Q3 hero chart -----------------------------------------------------------------------------------------------------

def said_figure(model=None, height=360):
    """With `model`: of the test texts the detector calls `model`, the share really written by each model, B-test vs
    SIG. Without: for each model, how often the answer is right, B-test vs SIG."""
    d = load_probs()
    fig = go.Figure()
    if model is None:
        for part, alpha in (("B-test", 1.0), ("SIG", 0.45)):
            g = d[d["part"] == part]
            vals = [float((g.loc[g["pred_model"] == m, "model"] == m).mean()) if (g["pred_model"] == m).any()
                    else None for m in MODEL_ORDER]
            fig.add_bar(y=MODEL_ORDER, x=vals, orientation="h", name=part, opacity=alpha,
                        marker=dict(color=[MODEL_COLORS[m] for m in MODEL_ORDER], line=dict(width=0)),
                        text=[_pct(v) for v in vals], textposition="outside",
                        hovertemplate="when it says <b>%{y}</b> (" + part + "): right %{x:.0%}<extra></extra>")
        title = "share right, per answer"
    else:
        for part, alpha in (("B-test", 1.0), ("SIG", 0.45)):
            g = d[(d["part"] == part) & (d["pred_model"] == model)]
            share = g["model"].value_counts(normalize=True).reindex(MODEL_ORDER, fill_value=0)
            fig.add_bar(y=MODEL_ORDER, x=share.to_numpy(), orientation="h", name=f"{part} ({len(g):,})",
                        opacity=alpha, marker=dict(color=[MODEL_COLORS[m] for m in MODEL_ORDER],
                                                   line=dict(color=[INK if m == model else "rgba(0,0,0,0)"
                                                                    for m in MODEL_ORDER], width=2)),
                        text=[f"{v:.0%}" if v >= 0.005 else "" for v in share], textposition="outside",
                        hovertemplate="really <b>%{y}</b>: %{x:.1%} (" + part + ")<extra></extra>")
        title = f"really written by…  (texts it calls {model})"
    base_layout(fig, height, barmode="group", bargap=0.25, bargroupgap=0.05, showlegend=False)
    fig.update_layout(margin=dict(l=90, t=10))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%", title=dict(text=title, font=dict(size=12, color=MUTED)))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(MODEL_ORDER)), showgrid=False,
                     ticktext=[f"<b>{m}</b>" if m == model else m for m in MODEL_ORDER], tickvals=MODEL_ORDER)
    return fig


def result_from_paths(c5, q3):
    """The numbers the summary needs from the detector's reading paths."""
    f5, f3 = c5.final(), q3.final()
    tasks = {t: f5[t] for t in TASKS}
    total = sum(tasks.values()) or 1.0
    tasks = {t: v / total for t, v in tasks.items()}  # Q2 is asked among the four AI tasks
    task = max(tasks, key=tasks.get)
    model = max(f3, key=f3.get)
    return dict(
        is_ai=max(f5, key=f5.get) != "human", p_ai=1 - f5["human"], tasks=tasks, task=task, task_p=tasks[task],
        model=model, model_p=f3[model],
        triangle=(tasks["polish"], tasks["rewrite"], tasks["generate"] + tasks["scratch"]),
    )
