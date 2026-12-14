"""Extra figures: a confusion matrix, word clouds of what the model learned, a human <-> AI signal line per word and a
3D map of where a text sits among held-out SIG texts.

Colours follow the rest of the app: blue = human, orange = AI (light orange = AI-modified, dark = AI-generated).
"""

import base64
import io
import re
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from wordcloud import WordCloud

from src.viz.corpus_views import (
    CARD, FONT, GEN_C, HUMAN_C, INK, LABEL_COLOR, LABEL_NAME, LABELS, LINE, MUTED, base_layout,
)
from src.viz.reading_figures import MODEL_COLORS, MODEL_ORDER, TASK_COLORS, TASK_ORDER

CLOUD_FONT = str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")


def _mix(hex_color, base, t):
    """Blend hex_color into base: t=0 gives base, t=1 the full colour."""
    a = [int(base[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#{:02X}{:02X}{:02X}".format(*(round(x + (y - x) * t) for x, y in zip(a, b)))


def _cloud_uri(freqs, colors, width=760, height=340, scaling=0.8):
    """PNG data URI of a word cloud: size = weight, colour = colors[word]."""
    cloud = WordCloud(
        width=width, height=height, scale=2, mode="RGBA", background_color=None, font_path=CLOUD_FONT,
        prefer_horizontal=0.9, relative_scaling=scaling, min_font_size=10, margin=5, random_state=3,
        color_func=lambda word, **_: colors[word],
    ).generate_from_frequencies(freqs)
    buf = io.BytesIO()
    cloud.to_image().save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --- E: confusion matrix --------------------------------------------------------------------------------------------

CONFUSION_VIEWS = ["AI or human", "Writing task", "Which model"]


def _dark(hex_color):
    """True when white text reads better than ink on this fill (relative luminance below ~0.35)."""
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.35


def _matrix_figure(counts, row_names, col_names, row_colors, correct, x_title, unit="texts"):
    """Confusion matrix as tinted squares: rows = truth, columns = answer. Each cell is tinted in its row's colour by
    its share of the row, so a strong diagonal means a good detector; correct cells carry a tick, wrong ones a cross."""
    n_rows, n_cols = counts.shape
    small = n_cols > 3
    fig = go.Figure()
    hx, hy, ht = [], [], []
    for r in range(n_rows):
        n_row = int(counts[r].sum())
        for c in range(n_cols):
            n = int(counts[r, c])
            share = n / n_row if n_row else 0.0
            fill = _mix(row_colors[r], CARD, 0.1 + 0.9 * share)
            fig.add_shape(type="rect", x0=c - 0.47, x1=c + 0.47, y0=r - 0.46, y1=r + 0.46, fillcolor=fill,
                          line=dict(color=LINE if share < 0.5 else fill, width=1), layer="below")
            mark = "✓" if correct(r, c) else ("✗" if n else "")
            pct = f"{share:.0%}" if n else "–"
            text = (f"<b>{pct}</b>" if small else
                    f"<span style='font-size:28px'><b>{pct}</b></span><br>{n:,} {unit}  {mark}")
            fig.add_annotation(x=c, y=r, showarrow=False, align="center", text=text,
                               font=dict(size=15 if small else 14, color="white" if _dark(fill) else INK,
                                         family=FONT["family"]))
            hx.append(c)
            hy.append(r)
            ht.append(f"really <b>{row_names[r]}</b> · answer <b>{col_names[c]}</b><br>{n:,} of {n_row:,} "
                      f"({share:.1%})<br>{'correct' if correct(r, c) else 'wrong'}")
    # invisible squares carry the hover text
    fig.add_scatter(x=hx, y=hy, mode="markers", marker=dict(size=40 if small else 90, symbol="square", opacity=0),
                    hovertext=ht, hoverinfo="text")
    base_layout(fig, 400 if n_rows <= 3 else 60 + 62 * n_rows, showlegend=False)
    fig.update_layout(margin=dict(l=130, r=10, t=10, b=10))
    fig.update_xaxes(tickvals=list(range(n_cols)), ticktext=col_names, side="top",
                     range=[-0.55, n_cols - 0.45], showgrid=False, tickfont=dict(size=14 if small else 15),
                     title=dict(text=x_title, font=dict(size=13, color=MUTED)))
    fig.update_yaxes(tickvals=list(range(n_rows)), ticktext=[f"<b>{n}</b>" for n in row_names],
                     range=[n_rows - 0.45, -0.55], showgrid=False, tickfont=dict(size=14 if small else 15),
                     ticksuffix=" ")
    total = counts.sum()
    accuracy = float(sum(counts[r, c] for r in range(n_rows) for c in range(n_cols) if correct(r, c)) / total) \
        if total else 0.0
    return fig, accuracy


def confusion_figure(d, threshold, view="AI or human"):
    """Confusion matrix for one question, over the texts in `d`.
    AI or human: true label x call at `threshold` (all texts). Writing task / Which model: true x predicted, AI texts
    only, as in the evaluation (the questions are only asked for AI texts). Returns (figure, accuracy)."""
    from src.viz.corpus_views import MODELS, TASK_COLOR, TASKS  # here: corpus_views imports this module lazily

    if view == "AI or human":
        called_ai = d["p_ai"].to_numpy() >= threshold
        counts = np.array([[int(((d["label"] == lab).to_numpy() & (called_ai == ai)).sum()) for ai in (False, True)]
                           for lab in LABELS])
        return _matrix_figure(counts, [LABEL_NAME[l] for l in LABELS], ["Called human", "Called AI"],
                              [LABEL_COLOR[l] for l in LABELS], lambda r, c: (r == 0) == (c == 0), "Detector says")
    ai = d[d["label"] != "human"]
    if view == "Writing task":
        truth, pred, classes, colors, title = ai["task"], ai["pred_task"], TASKS, TASK_COLOR, "Predicted task"
    else:
        truth, pred, classes, colors, title = ai["model"], ai["pred_model"], MODELS, MODEL_COLORS, "Predicted model"
    counts = pd.crosstab(truth, pred).reindex(index=classes, columns=classes, fill_value=0).to_numpy()
    return _matrix_figure(counts, classes, classes, [colors[c] for c in classes], lambda r, c: r == c, title)


# --- G: the logistic regression itself ----------------------------------------------------------------------------

def logistic_figure(d, threshold, per_label=1200, height=460, mark=None):
    """The fitted logistic regression: x = the model's linear score z (log-odds of AI vs human, z = b + sum of
    weight x TF-IDF value over all features), y = P(AI) = sigmoid(z). Test texts are drawn at their true answer
    (0 = human, 1 = AI) and spread a little vertically so the crowd is visible: a good fit puts blue dots left of the
    threshold and orange dots right of it. Up to `per_label` texts per label are drawn (a fixed random sample).
    `mark` (a P(AI) value) adds the scanned text as a star on the curve."""
    p = d["p_ai"].clip(1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))
    zmax = 13.0
    fig = go.Figure()
    t = np.log(threshold / (1 - threshold))
    rng = np.random.default_rng(0)
    for lab in LABELS:
        m = (d["label"] == lab).to_numpy()
        if not m.any():
            continue
        idx = np.flatnonzero(m)
        idx = rng.choice(idx, min(per_label, len(idx)), replace=False)
        zz = z.to_numpy()[idx].clip(-zmax, zmax)
        base = 0.0 if lab == "human" else 1.0
        offset = {"human": 0.0, "ai_modified": -0.035, "ai_generated": 0.035}[lab]
        y = base + offset + rng.uniform(-0.03, 0.03, len(idx))
        wrong = (zz >= t) if lab == "human" else (zz < t)
        fig.add_scattergl(
            x=zz, y=y, mode="markers", name=f"{LABEL_NAME[lab]} ({int(m.sum()):,})",
            marker=dict(size=5, color=LABEL_COLOR[lab], opacity=0.45, line=dict(width=0)),
            customdata=np.column_stack([p.to_numpy()[idx], np.where(wrong, "wrong side", "right side")]),
            hovertemplate=f"<b>{LABEL_NAME[lab]}</b> text<br>score z = %{{x:.1f}} · P(AI) = %{{customdata[0]:.3f}}"
                          "<br>%{customdata[1]} of the threshold<extra></extra>",
        )
    xs = np.linspace(-zmax, zmax, 400)
    fig.add_scatter(x=xs, y=1 / (1 + np.exp(-xs)), mode="lines", name="fitted S-curve (sigmoid)",
                    line=dict(color=INK, width=3), hovertemplate="z = %{x:.1f} → P(AI) = %{y:.2f}<extra></extra>")
    if mark is not None:
        pm = min(max(float(mark), 1e-7), 1 - 1e-7)
        zm = float(np.clip(np.log(pm / (1 - pm)), -zmax, zmax))
        fig.add_scatter(x=[zm], y=[1 / (1 + np.exp(-zm))], mode="markers", name="your text",
                        marker=dict(size=22, symbol="star", color=INK, line=dict(color="white", width=2)),
                        hovertemplate=f"<b>your text</b><br>z = {zm:.1f} · P(AI) = {pm:.1%}<extra></extra>")
        fig.add_annotation(x=zm, y=1 / (1 + np.exp(-zm)), text="<b>your text</b>", showarrow=True, arrowhead=0,
                           ax=-55 if zm > 0 else 55, ay=-35 if zm < 0 else 35, font=dict(size=13, color=INK),
                           bgcolor="rgba(251,248,242,0.9)", arrowcolor=INK)
    fig.add_vrect(x0=-zmax, x1=t, fillcolor=HUMAN_C, opacity=0.06, line_width=0, layer="below")
    fig.add_vrect(x0=t, x1=zmax, fillcolor=GEN_C, opacity=0.06, line_width=0, layer="below")
    fig.add_vline(x=t, line=dict(color=MUTED, width=1.5, dash="dash"))
    fig.add_annotation(x=t, y=0.27, xanchor="left", text=f" threshold {threshold:.2f} (z = {t:+.1f})", showarrow=False,
                       font=dict(size=12, color=MUTED))
    fig.add_annotation(x=-zmax * 0.55, y=0.5, text="<b>called human</b>", showarrow=False,
                       font=dict(size=14, color=HUMAN_C))
    fig.add_annotation(x=zmax * 0.55, y=0.5, text="<b>called AI</b>", showarrow=False, font=dict(size=14, color=GEN_C))
    base_layout(fig, height, legend=dict(orientation="h", y=-0.24, x=0, title=None, entrywidth=210), hovermode="closest")
    fig.update_xaxes(title="linear score z = b + Σ weight × TF-IDF value   (log-odds of AI vs human)",
                     range=[-zmax, zmax], zeroline=False)
    fig.update_yaxes(title="P(AI)", range=[-0.12, 1.18], tickvals=[0, 0.25, 0.5, 0.75, 1],
                     ticktext=["0 · human", "0.25", "0.5", "0.75", "1 · AI"])
    return fig


# --- F: words the model learned ---------------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def learned_words():
    """Word features (not letter patterns) with the largest logistic-regression weights, from the baseline notebook."""
    f = pd.read_csv("RESULTS/lr_baseline_top_features_clean.csv", encoding="utf-8")
    f = f[f["kind"] == "word"].copy()
    f["feature"] = f["feature"].str.replace("·", " ", regex=False)
    return f


def learned_cloud_html(view):
    """Word cloud of the strongest cues. 'Human vs AI': blue human cues, orange AI cues. 'Which model': each model's
    fingerprint words in that model's colour (a word shared by models keeps its strongest model)."""
    f = learned_words()
    if view == "Human vs AI":
        f = f[f["question"] == "Q1"]
        color_of = {"human cues": HUMAN_C, "AI cues": GEN_C}
        legend = [("Human cues", HUMAN_C), ("AI cues", GEN_C)]
    else:
        f = f[f["question"] == "Q3"]
        color_of = MODEL_COLORS
        legend = [(m, MODEL_COLORS[m]) for m in MODEL_ORDER]
    f = f.sort_values("weight", ascending=False).drop_duplicates("feature")
    freqs = dict(zip(f["feature"], f["weight"]))
    colors = {w: color_of[c] for w, c in zip(f["feature"], f["cls"])}
    keys = "".join(f'<span class="clegend"><i style="background:{c}"></i>{n}</span>' for n, c in legend)
    return (f'<img class="xcloud" src="{_cloud_uri(freqs, colors)}" alt="Word cloud of the strongest model cues">'
            f"<div>{keys}</div>")


# --- signal line: human above zero, AI below ---------------------------------------------------------------------------

def _split_at_zero(x, y):
    """Insert the points where the line crosses zero, so the positive and negative fills meet cleanly."""
    xs, ys = [x[0]], [y[0]]
    for i in range(1, len(x)):
        if (y[i - 1] > 0) != (y[i] > 0) and y[i - 1] != 0 and y[i] != 0:
            t = y[i - 1] / (y[i - 1] - y[i])
            xs.append(x[i - 1] + t * (x[i] - x[i - 1]))
            ys.append(0.0)
        xs.append(x[i])
        ys.append(y[i])
    return np.array(xs), np.array(ys)


def signal_figure(words, scores, window=5, height=340):
    """Per word: how strongly it pushes toward human (+) or AI (-), scaled to the text's strongest word. Thin bars are
    single words; the filled line is a rolling average over `window` words, so runs of human-like or AI-like writing
    show up as hills and valleys."""
    s = -np.asarray(scores, float)  # word_evidence: + = AI, so flip: + = human
    peak = np.abs(s).max() or 1.0
    s = s / peak
    x = np.arange(1, len(s) + 1)
    smooth = pd.Series(s).rolling(window, center=True, min_periods=1).mean().to_numpy()
    xs, ys = _split_at_zero(x.astype(float), smooth)

    fig = go.Figure()
    fig.add_bar(x=x, y=s, marker=dict(color=[_mix(HUMAN_C if v > 0 else GEN_C, CARD, 0.35) for v in s],
                line=dict(width=0)), customdata=words, name="single word",
                hovertemplate="word %{x}: <b>%{customdata}</b><br>%{y:+.2f}<extra></extra>")
    fig.add_scatter(x=xs, y=np.maximum(ys, 0), mode="lines", line=dict(color=HUMAN_C, width=2.5, shape="spline",
                    smoothing=0.6), fill="tozeroy", fillcolor="rgba(47,108,168,0.22)", hoverinfo="skip",
                    name="human-like")
    fig.add_scatter(x=xs, y=np.minimum(ys, 0), mode="lines", line=dict(color=GEN_C, width=2.5, shape="spline",
                    smoothing=0.6), fill="tozeroy", fillcolor="rgba(169,80,27,0.22)", hoverinfo="skip",
                    name="AI-like")
    lim = max(1.05, float(np.abs(s).max()) * 1.05)
    base_layout(fig, height, showlegend=False, bargap=0.15, hovermode="closest")
    fig.add_hline(y=0, line=dict(color=INK, width=1))
    for y, text, col in ((lim * 0.92, "▲ human-like", HUMAN_C), (-lim * 0.92, "▼ AI-like", GEN_C)):
        fig.add_annotation(x=0, xref="paper", xanchor="left", y=y, text=f"<b>{text}</b>", showarrow=False,
                           font=dict(color=col, size=13), bgcolor="rgba(251,248,242,0.8)")
    fig.update_xaxes(title="word in reading order", showgrid=False)
    fig.update_yaxes(title="push (1 = strongest word)", range=[-lim, lim], zeroline=False)
    return fig


def signal_cloud_html(words, scores):
    """Word cloud of the scanned text: size = total push of the word over the text, colour = direction."""
    totals = Counter()
    for w, s in zip(words, scores):
        if key := re.sub(r"^\W+|\W+$", "", w.casefold()):
            totals[key] += s
    totals = {w: s for w, s in totals.items() if abs(s) > 1e-9}
    if len(totals) < 2:
        return "<small>Not enough words yet.</small>"
    top = dict(sorted(totals.items(), key=lambda kv: -abs(kv[1]))[:60])
    peak = max(map(abs, top.values()))
    colors = {w: _mix(HUMAN_C if s < 0 else GEN_C, CARD, 0.45 + 0.55 * abs(s) / peak) for w, s in top.items()}
    uri = _cloud_uri({w: abs(s) for w, s in top.items()}, colors, width=560, height=380, scaling=0.4)
    keys = "".join(f'<span class="clegend"><i style="background:{c}"></i>{n}</span>'
                   for n, c in (("pushes toward human", HUMAN_C), ("pushes toward AI", GEN_C)))
    return f'<img class="xcloud" src="{uri}" alt="Word cloud of the words that push the verdict"><div>{keys}</div>'


# --- 3D: where the text sits among held-out SIG texts ------------------------------------------------------------------

@st.cache_resource(show_spinner="Building the 3D map…")
def _sig_space(_clf):
    """5-class log-probabilities of the SIG sample texts, reduced to 3 axes with PCA (fit on the sample only)."""
    sig = pd.read_parquet("app_data/sig_sample.parquet").reset_index(drop=True)
    X = _clf.vectorizer.transform([_clf.preprocess(t) for t in sig["text"]])
    logp = _clf.model_5class.predict_log_proba(X)
    pca = PCA(n_components=3, random_state=0).fit(logp)
    pred = _clf.model_5class.classes_[logp.argmax(axis=1)]
    return sig, pca, pca.transform(logp), pred


def space_figure(clf, text=None, height=560):
    """3D scatter: one dot per held-out SIG text, coloured by its true writing task. Texts the model sees alike sit
    close together. The scanned text is a large diamond, with a line down to the floor to show its depth."""
    sig, pca, xyz, pred = _sig_space(clf)
    var = pca.explained_variance_ratio_
    fig = go.Figure()
    for task in TASK_ORDER:
        m = (sig["task"] == task).to_numpy()
        if not m.any():
            continue
        snippets = [t[:90].replace("\n", " ") + "…" for t in sig.loc[m, "text"]]
        fig.add_scatter3d(
            x=xyz[m, 0], y=xyz[m, 1], z=xyz[m, 2], mode="markers", name=task,
            marker=dict(size=5, color=TASK_COLORS[task], opacity=0.85, line=dict(color="white", width=0.5)),
            customdata=np.column_stack([snippets, pred[m]]),
            hovertemplate=f"<b>true: {task}</b> · model says %{{customdata[1]}}<br>%{{customdata[0]}}<extra></extra>",
        )
    if text:
        logp = clf.model_5class.predict_log_proba(clf.vectorizer.transform([clf.preprocess(text)]))
        p = pca.transform(logp)[0]
        floor = float(xyz[:, 2].min())
        fig.add_scatter3d(x=[p[0], p[0]], y=[p[1], p[1]], z=[floor, p[2]], mode="lines",
                          line=dict(color=INK, width=4, dash="dash"), hoverinfo="skip", showlegend=False)
        fig.add_scatter3d(
            x=[p[0]], y=[p[1]], z=[p[2]], mode="markers+text", name="your text", text=["your text"],
            textposition="top center", textfont=dict(color=INK, size=14),
            marker=dict(size=11, color=INK, symbol="diamond", line=dict(color="white", width=2)),
            hovertemplate="<b>your text</b><extra></extra>",
        )
    axis = dict(backgroundcolor="#F4EFE6", gridcolor=LINE, zerolinecolor=LINE, showspikes=False,
                tickfont=dict(size=10, color=MUTED))
    fig.update_layout(
        height=height, font=FONT, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=10, b=0),
        hoverlabel=dict(font=FONT, bgcolor=CARD), legend=dict(orientation="h", y=1.02, x=0, title=None, entrywidth=90),
        scene=dict(
            xaxis=dict(axis, title=f"axis 1 ({var[0]:.0%})"),
            yaxis=dict(axis, title=f"axis 2 ({var[1]:.0%})"),
            zaxis=dict(axis, title=f"axis 3 ({var[2]:.0%})"),
            camera=dict(eye=dict(x=1.6, y=1.4, z=0.9)), aspectmode="cube",
        ),
    )
    return fig
