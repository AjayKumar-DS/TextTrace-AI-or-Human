"""Gallery: less common views of Questions 2 (writing task) and 3 (which model), over the held-out test texts.

Data comes from app_data/make_gallery_data.py (run once): every AI test text's class probabilities, and writing-style
measurements for a sample of texts per model. Each view is a candidate; keep the ones that work for the report.

1. Modification triangle (Q2) - ternary plot of polish / rewrite / generated probabilities
2. Confidence ridgelines (Q2 / Q3) - how sure the detector is of the right answer, B-test vs SIG
3. Confusion chord (Q3) - who gets mistaken for whom, as ribbons around a circle
4. Family tree (Q2 / Q3) - clustered heatmap: which classes the detector mixes up, joined into a tree
5. Style fingerprints (Q3) - parallel coordinates of simple writing-style measurements per text
6. How well it travels (Q2 + Q3) - slope chart of accuracy per class from B-test to SIG

Not shown in the app at the moment (parked). To show it again, add at the end of app.py:
    from src.viz.gallery import gallery_section
    gallery_section()
Its CSS (.st-key-gallery, .ghead, .chord, .stable, ...) is still in app.py.
"""

import math
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from src.viz.corpus_views import CARD, FONT, HUMAN_C, INK, LINE, MUTED, base_layout
from src.viz.reading_figures import MODEL_COLORS, MODEL_ORDER, TASK_COLORS

TASKS = ["polish", "rewrite", "generate", "scratch"]  # from light to heavy AI involvement
PARTS = {"B-test": "B-test (same sources as training)", "SIG": "SIG (held-out source)"}
STYLE_GROUP_COLORS = {**MODEL_COLORS, "human": "#6E6457"}
STYLE_ORDER = MODEL_ORDER + ["human"]


@st.cache_data(show_spinner=False)
def load_probs():
    d = pd.read_parquet("app_data/gallery_probs.parquet")
    p5 = [f"p5_{t}" for t in TASKS]
    p6 = [f"p6_{m}" for m in MODEL_ORDER]
    ai_sum = d[p5].sum(axis=1)
    for t in TASKS:  # Q2 is asked among the four AI tasks only, so its probabilities are renormalized over them
        d[f"q2_{t}"] = d[f"p5_{t}"] / ai_sum
    d["pred_task"] = np.array(TASKS)[d[p5].to_numpy().argmax(1)]  # best of the four AI tasks, as in the evaluation
    d["pred_model"] = np.array(MODEL_ORDER)[d[p6].to_numpy().argmax(1)]
    return d


@st.cache_data(show_spinner=False)
def load_style():
    return pd.read_parquet("app_data/gallery_style.parquet")


def _rgba(hex_color, a):
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{a})"


def _question(view):
    """Classes, colours, true column, probability columns and predicted column for Q2 or Q3."""
    if view == "Q2":
        return TASKS, TASK_COLORS, "task", [f"q2_{t}" for t in TASKS], "pred_task"
    return MODEL_ORDER, MODEL_COLORS, "model", [f"p6_{m}" for m in MODEL_ORDER], "pred_model"


# --- 1. modification triangle ---------------------------------------------------------------------------------------

def triangle_figure(d, part, per_task=700, height=560, mark=None):
    """Ternary plot: every AI text is a dot placed by how the detector splits its AI probability between polish,
    rewrite and generated-from-scratch (generate + scratch). Corners = certain; the middle = undecided.
    part=None uses every test text; `mark` = (polish, rewrite, generated) adds the scanned text as a star."""
    if part:
        d = d[d["part"] == part]
    rng = np.random.default_rng(1)
    fig = go.Figure()
    for task in TASKS:
        g = d[d["task"] == task]
        if g.empty:
            continue
        g = g.iloc[rng.choice(len(g), min(per_task, len(g)), replace=False)]
        a, b = g["p5_polish"].to_numpy(), g["p5_rewrite"].to_numpy()
        c = (g["p5_generate"] + g["p5_scratch"]).to_numpy()
        s = a + b + c
        fig.add_scatterternary(
            a=a / s, b=b / s, c=c / s, mode="markers", name=f"really {task}",
            marker=dict(size=6, color=TASK_COLORS[task], opacity=0.55, line=dict(width=0.4, color="white")),
            hovertemplate=f"<b>really {task}</b><br>polish %{{a:.0%}} · rewrite %{{b:.0%}} · generated %{{c:.0%}}"
                          "<extra></extra>",
        )
    if mark is not None:
        a, b, c = (float(v) for v in mark)
        s = (a + b + c) or 1.0
        fig.add_scatterternary(
            a=[a / s], b=[b / s], c=[c / s], mode="markers+text", name="your text", text=["<b>your text</b>"],
            textposition="top center", textfont=dict(size=13, color=INK),
            marker=dict(size=22, symbol="star", color=INK, line=dict(color="white", width=2)),
            hovertemplate="<b>your text</b><br>polish %{a:.0%} · rewrite %{b:.0%} · generated %{c:.0%}<extra></extra>",
        )
    axis = dict(linecolor=LINE, gridcolor=LINE, tickformat=".0%", tickfont=dict(size=10, color=MUTED),
                showgrid=True, ticks="")
    fig.update_layout(
        height=height, font=FONT, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=40, r=40, t=40, b=70),
        hoverlabel=dict(font=FONT, bgcolor=CARD), legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
        ternary=dict(
            bgcolor="#F4EFE6", sum=1,
            aaxis=dict(axis, title=dict(text="<b>polish</b>", font=dict(color=TASK_COLORS["polish"], size=15))),
            baxis=dict(axis, title=dict(text="<b>rewrite</b>", font=dict(color=TASK_COLORS["rewrite"], size=15))),
            caxis=dict(axis, title=dict(text="<b>generated</b><br>(generate + scratch)",
                                        font=dict(color=TASK_COLORS["generate"], size=15))),
        ),
    )
    return fig


def triangle_finding(d, part):
    d = d[d["part"] == part]
    mod = d[d["task"].isin(["polish", "rewrite"])]
    if mod.empty:
        return ""
    s = mod["p5_polish"] + mod["p5_rewrite"]
    torn = ((mod["p5_polish"] / s).between(0.3, 0.7)).mean()
    return (f"{torn:.0%} of the polish and rewrite texts sit on the polish–rewrite edge with neither side above 70%: "
            "the detector knows the text was modified, but not how.")


# --- 2. confidence ridgelines ---------------------------------------------------------------------------------------

def ridgeline_figure(d, view, height=520):
    """One ridge per class: the detector's probability for the RIGHT answer, over that class's test texts. Upper half
    = B-test, lower half = SIG. A ridge piled at the right means sure and right; a ridge spread to the left means the
    detector doubts or misses that class."""
    classes, colors, true_col, pcols, _ = _question(view)
    fig = go.Figure()
    for cls, pcol in zip(classes, pcols):
        for part, side in (("B-test", "positive"), ("SIG", "negative")):
            g = d[(d[true_col] == cls) & (d["part"] == part)]
            if len(g) < 5:
                continue
            fig.add_violin(
                x=g[pcol], y=[cls] * len(g), orientation="h", side=side, width=0.95, points=False,
                line=dict(color=colors[cls], width=1.5), fillcolor=_rgba(colors[cls], 0.75 if part == "B-test" else 0.3),
                spanmode="hard", meanline=dict(visible=True, color=INK, width=1.5), showlegend=False,
                name=f"{cls} · {part}", hoveron="violins",
                hovertemplate=f"<b>{cls}</b> · {part}<br>{len(g):,} texts · mean P(right) {g[pcol].mean():.0%}"
                              "<extra></extra>",
            )
    base_layout(fig, height, violinmode="overlay", violingap=0, showlegend=False)
    fig.update_layout(margin=dict(l=90))
    fig.update_xaxes(title="probability the detector gives the right answer", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(classes)), showgrid=False,
                     tickfont=dict(size=14))
    return fig


# --- 3. confusion chord ---------------------------------------------------------------------------------------------

def _arc_point(angle, r):
    return r * math.sin(angle), -r * math.cos(angle)


def chord_svg(d, part, size=560):
    """Chord diagram of the mistakes only. Each model's arc = how many of its texts were given to another model; a
    ribbon joins two models, each end as wide as the texts sent that way. The ribbon takes the colour of the model
    that loses more texts to the other. Hover an arc or a ribbon for the numbers."""
    d = d[d["part"] == part]
    names = MODEL_ORDER
    M = pd.crosstab(d["model"], d["pred_model"]).reindex(index=names, columns=names, fill_value=0).to_numpy().copy()
    np.fill_diagonal(M, 0)
    total = M.sum()
    if total == 0:
        return "<small>No mistakes in this selection.</small>"
    pad = 0.04
    k = (2 * math.pi - pad * len(names)) / total
    R0, R1 = size * 0.33, size * 0.36
    cx = cy = size / 2
    start, seg = {}, {}
    a = 0.0
    for i in range(len(names)):  # group i spans its row total; inside it, sub-arc j = texts of i given to j
        start[i] = a
        for j in range(len(names)):
            seg[i, j] = (a, a + M[i, j] * k)
            a += M[i, j] * k
        a += pad
    parts = []
    for i, name in enumerate(names):
        a0, a1 = start[i], start[i] + M[i].sum() * k
        if a1 <= a0:
            continue
        large = 1 if a1 - a0 > math.pi else 0
        p0o, p1o = _arc_point(a0, R1), _arc_point(a1, R1)
        p1i, p0i = _arc_point(a1, R0), _arc_point(a0, R0)
        path = (f"M{cx + p0o[0]:.1f},{cy + p0o[1]:.1f} A{R1},{R1} 0 {large} 1 {cx + p1o[0]:.1f},{cy + p1o[1]:.1f} "
                f"L{cx + p1i[0]:.1f},{cy + p1i[1]:.1f} A{R0},{R0} 0 {large} 0 {cx + p0i[0]:.1f},{cy + p0i[1]:.1f}Z")
        lost = int(M[i].sum())
        n_model = int((d["model"] == name).sum())
        parts.append(f'<path d="{path}" fill="{MODEL_COLORS[name]}"><title>{name}: {lost:,} of {n_model:,} texts '
                     f'({lost / max(n_model, 1):.0%}) given to another model</title></path>')
        mid = (a0 + a1) / 2
        lx, ly = _arc_point(mid, R1 + 22)
        anchor = "start" if math.sin(mid) > 0.15 else "end" if math.sin(mid) < -0.15 else "middle"
        parts.append(f'<text x="{cx + lx:.1f}" y="{cy + ly + 5:.1f}" text-anchor="{anchor}" class="chname" '
                     f'fill="{MODEL_COLORS[name]}">{name}</text>')
    ribbons = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if M[i, j] + M[j, i] == 0:
                continue
            (s0, s1), (t0, t1) = seg[i, j], seg[j, i]
            color = MODEL_COLORS[names[i] if M[i, j] >= M[j, i] else names[j]]
            pa, pb = _arc_point(s0, R0), _arc_point(s1, R0)
            pc, pd_ = _arc_point(t0, R0), _arc_point(t1, R0)
            path = (f"M{cx + pa[0]:.1f},{cy + pa[1]:.1f} A{R0},{R0} 0 0 1 {cx + pb[0]:.1f},{cy + pb[1]:.1f} "
                    f"Q{cx},{cy} {cx + pc[0]:.1f},{cy + pc[1]:.1f} "
                    f"A{R0},{R0} 0 0 1 {cx + pd_[0]:.1f},{cy + pd_[1]:.1f} Q{cx},{cy} {cx + pa[0]:.1f},{cy + pa[1]:.1f}Z")
            ribbons.append((M[i, j] + M[j, i], f'<path class="chrib" d="{path}" fill="{color}"><title>'
                           f'{names[i]} → called {names[j]}: {M[i, j]:,} texts\n{names[j]} → called {names[i]}: '
                           f'{M[j, i]:,} texts</title></path>'))
    ribbons = [r for _, r in sorted(ribbons)]  # big ribbons drawn last, on top
    return (f'<svg class="chord" viewBox="0 0 {size} {size}" role="img" aria-label="Chord diagram of model confusions">'
            f'{"".join(ribbons)}{"".join(parts)}</svg>')


def chord_finding(d, part):
    d = d[d["part"] == part]
    wrong = d[d["model"] != d["pred_model"]]
    if wrong.empty:
        return ""
    top = wrong.groupby(["model", "pred_model"]).size().sort_values(ascending=False)
    (a, b), n = top.index[0], int(top.iloc[0])
    sink = wrong["pred_model"].value_counts()
    return (f"Biggest single leak: {a} → {b} ({n:,} texts). {sink.index[0]} receives the most wrong answers overall "
            f"({int(sink.iloc[0]):,}, {sink.iloc[0] / len(wrong):.0%} of all mistakes): it acts as the detector's "
            "fallback answer.")


# --- 4. family tree -------------------------------------------------------------------------------------------------

def family_tree_figure(d, view, height=600):
    """Clustered heatmap. Cell (row, column) = the average probability the detector gives the column class to texts
    of the row class (so the diagonal = how sure it is when right). The tree on top joins the classes the detector
    confuses most (average linkage on 1 - mutual confusion), so neighbours in the tree are classes that look alike
    to the model."""
    classes, colors, true_col, pcols, _ = _question(view)
    S = np.vstack([d.loc[d[true_col] == c, pcols].mean().to_numpy() for c in classes])
    mutual = (S + S.T) / 2
    np.fill_diagonal(mutual, 0)
    dist = -np.log(np.clip(mutual, 1e-4, None))  # more shared probability = shorter distance
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    tree = dendrogram(Z, no_plot=True, labels=classes)
    order = [classes.index(c) for c in tree["ivl"]]
    names = [classes[i] for i in order]

    fig = make_subplots(rows=2, cols=1, row_heights=[0.28, 0.72], shared_xaxes=True, vertical_spacing=0.02)
    for xs, ys in zip(tree["icoord"], tree["dcoord"]):
        fig.add_scatter(x=[(x - 5) / 10 for x in xs], y=ys, mode="lines", line=dict(color=INK, width=2),
                        hoverinfo="skip", showlegend=False, row=1, col=1)
    Sh = S[np.ix_(order, order)]
    text = [[f"{v:.0%}" for v in row] for row in Sh]
    fig.add_heatmap(
        z=Sh, x=list(range(len(names))), y=names, text=text, texttemplate="%{text}", textfont=dict(size=13),
        colorscale=[[0, "#FBF8F2"], [0.15, "#E8DCC6"], [0.5, "#B08A5E"], [1, "#4A3424"]], zmin=0, zmax=1,
        showscale=False, xgap=3, ygap=3, row=2, col=1,
        customdata=[[names[c] for c in range(len(names))] for _ in names],
        hovertemplate="really <b>%{y}</b> · average P(%{customdata}) = %{z:.1%}<extra></extra>",
    )
    base_layout(fig, height, showlegend=False)
    fig.update_layout(margin=dict(l=100))
    fig.update_xaxes(showgrid=False, showticklabels=False, row=1, col=1)
    lo = min(min(y for y in ys if y > 0) for ys in tree["dcoord"])
    fig.update_yaxes(visible=False, range=[lo * 0.9, max(map(max, tree["dcoord"])) * 1.03], row=1, col=1)
    fig.update_xaxes(tickvals=list(range(len(names))), showgrid=False, row=2, col=1, side="bottom",
                     ticktext=[f"<span style='color:{colors[n]}'><b>{n}</b></span>" for n in names],
                     tickfont=dict(size=14), title="average probability given to…")
    fig.update_yaxes(autorange="reversed", showgrid=False, row=2, col=1, tickfont=dict(size=14),
                     ticktext=[f"<span style='color:{colors[n]}'><b>{n}</b></span>" for n in names],
                     tickvals=names)
    return fig


# --- 5. style fingerprints ------------------------------------------------------------------------------------------

STYLE_DIMS = [  # counts are per 100 words
    ("sentence_len", "words/sentence"),
    ("word_len", "letters/word"),
    ("richness", "unique words"),
    ("commas", "commas"),
    ("dashes", "long dashes"),
    ("colons", "colons+semi"),
    ("first_person", "I/me/my"),
]
STYLE_LINES = 120  # lines per group drawn (of 400), so the bundles stay readable


def style_figure(s, groups, height=520):
    """Parallel coordinates: every line is one test text, crossing one axis per style measurement. Drag along an axis
    to keep only the texts in that range; lines keep their group's colour."""
    s = s[s["group"].isin(groups)].groupby("group", group_keys=False).head(STYLE_LINES)
    s = s.sample(frac=1, random_state=0)  # mixed drawing order, so no group always covers the others
    idx = {g: i for i, g in enumerate(STYLE_ORDER)}
    n = len(STYLE_ORDER)
    scale = []
    for g in STYLE_ORDER:  # stepped colour scale: one flat band per group
        i = idx[g]
        scale += [[i / n, STYLE_GROUP_COLORS[g]], [(i + 1) / n, STYLE_GROUP_COLORS[g]]]
    dims = []
    full = load_style()
    for col, label in STYLE_DIMS:
        hi = float(full[col].quantile(0.98))
        dims.append(dict(label=label, values=s[col].clip(upper=hi), range=[0, hi]))
    fig = go.Figure(go.Parcoords(
        line=dict(color=s["group"].map(idx) + 0.5, colorscale=scale, cmin=0, cmax=n),
        dimensions=dims, labelfont=dict(size=13, color=INK), labelangle=-12, tickfont=dict(size=10, color=MUTED),
        rangefont=dict(size=9, color=MUTED), unselected=dict(line=dict(color="#DDD3C2", opacity=0.15)),
    ))
    fig.update_layout(height=height, font=FONT, paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=60, r=60, t=60, b=20))
    return fig


def style_table_html(s):
    """Average per group for every measurement, with the highest value of each column in bold."""
    med = s.groupby("group")[[c for c, _ in STYLE_DIMS]].mean().reindex(STYLE_ORDER)
    head = "".join(f"<th>{escape(label)}</th>" for _, label in STYLE_DIMS)
    rows = ""
    for g, row in med.iterrows():
        cells = "".join(
            f"<td>{'<b>' if v == med[c].max() else ''}{v:.2f}{'</b>' if v == med[c].max() else ''}</td>"
            for c, v in row.items()
        )
        rows += f'<tr><th><i style="background:{STYLE_GROUP_COLORS[g]}"></i>{g}</th>{cells}</tr>'
    return f'<table class="stable"><tr><th>average</th>{head}</tr>{rows}</table>'


# --- 6. how well it travels -----------------------------------------------------------------------------------------

def slope_figure(d, height=520):
    """Slope chart, one panel per question: accuracy for each class on B-test (left, same sources as training) and on
    SIG (right, a source the detector never saw). Steep drops = classes whose signal does not carry over."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Q2 · writing task", "Q3 · which model"),
                        horizontal_spacing=0.22)
    for col, view in ((1, "Q2"), (2, "Q3")):
        classes, colors, true_col, _, pred_col = _question(view)
        acc = {}
        for c in classes:
            acc[c] = []
            for p in ("B-test", "SIG"):
                g = d[(d[true_col] == c) & (d["part"] == p)]
                acc[c].append(float((g[pred_col] == c).mean()) if len(g) else np.nan)
        # nudge labels apart so close values stay readable
        for side, x in ((0, 0), (1, 1)):
            ys = sorted(((acc[c][side], c) for c in classes if not np.isnan(acc[c][side])), reverse=True)
            placed = []
            for y, c in ys:
                y_lab = min(y, placed[-1] - 0.045) if placed else y
                placed.append(y_lab)
                fig.add_annotation(x=x, y=y_lab, text=f"<b>{c}</b> {y:.0%}" if side else f"{y:.0%} <b>{c}</b>",
                                   xanchor="left" if side else "right", xshift=10 if side else -10,
                                   showarrow=False, font=dict(size=12, color=INK), row=1, col=col)
        for c in classes:
            fig.add_scatter(x=[0, 1], y=acc[c], mode="lines+markers", line=dict(color=colors[c], width=3),
                            marker=dict(size=10, color=colors[c], line=dict(color="white", width=2)),
                            name=c, showlegend=False, row=1, col=col,
                            hovertemplate=f"<b>{c}</b><br>%{{y:.1%}}<extra></extra>")
        fig.update_xaxes(tickvals=[0, 1], ticktext=["B-test", "SIG"], range=[-0.75, 1.75], showgrid=False,
                         tickfont=dict(size=14), row=1, col=col)
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%", row=1, col=col, showticklabels=col == 1)
    base_layout(fig, height, showlegend=False)
    fig.update_layout(margin=dict(t=50))
    fig.update_annotations(selector=dict(text="Q2 · writing task"), font=dict(size=14, color=MUTED))
    fig.update_annotations(selector=dict(text="Q3 · which model"), font=dict(size=14, color=MUTED))
    return fig


# --- the section ----------------------------------------------------------------------------------------------------

def _card(number, title, question, finding=""):
    st.markdown(
        f'<div class="ghead"><span class="gnum">{number}</span><div><h3>{title} <span class="gq">{question}</span>'
        f'</h3>{f"<p>{finding}</p>" if finding else ""}</div></div>',
        unsafe_allow_html=True,
    )


def _chart(fig, key):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, width="stretch")


def _legend(names, colors):
    return "".join(f'<span class="clegend"><i style="background:{colors[n]}"></i>{n}</span>' for n in names)


def gallery_section():
    d = load_probs()
    s = load_style()
    with st.container(key="gallery"):
        st.markdown(
            '<div class="ctitle"><h2>Gallery: other ways to see Questions 2 and 3</h2><p>Candidate views over the '
            f"{len(d):,} AI test texts (B-test + SIG). Hover everything; pick the ones worth keeping.</p></div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(key="card_g_triangle"):
            part = st.segmented_control("Test set", list(PARTS), default="B-test", key="g_tri_part",
                                        format_func=PARTS.get, label_visibility="collapsed") or "B-test"
            _card(1, "The modification triangle", "Q2", triangle_finding(d, part))
            _chart(triangle_figure(d, part), "g_tri")
            st.caption("Each dot is an AI text (up to 700 per task), placed by how the detector splits its AI "
                       "probability between polish, rewrite and generated (generate + scratch). A dot in a corner = "
                       "certain; on an edge = torn between two; in the middle = no idea. Colour = the real task.")
        with c2, st.container(key="card_g_chord"):
            part3 = st.segmented_control("Test set", list(PARTS), default="B-test", key="g_chord_part",
                                         format_func=PARTS.get, label_visibility="collapsed") or "B-test"
            _card(3, "Who gets mistaken for whom", "Q3", chord_finding(d, part3))
            st.markdown(chord_svg(d, part3), unsafe_allow_html=True)
            st.caption("Mistakes only. A model's outer arc = how many of its texts were given to another model; a "
                       "ribbon joins two models, each end as wide as the texts sent that way, coloured by the model "
                       "that loses more. Hover an arc or ribbon for the numbers.")

        with st.container(key="card_g_ridge"):
            q = st.segmented_control("Question", ["Q2", "Q3"], default="Q2", key="g_ridge_q",
                                     format_func=lambda v: {"Q2": "Q2 · writing task", "Q3": "Q3 · which model"}[v],
                                     label_visibility="collapsed") or "Q2"
            _card(2, "How sure is it when it is right?", q,
                  "Upper half of each ridge = B-test, lower half = SIG. Watch the lower halves slide left.")
            _chart(ridgeline_figure(d, q), "g_ridge")
            st.caption("Each ridge is the spread of the probability the detector gives the right answer, over that "
                       "class's test texts; the dark line is the average. Piled at the right = sure and right; spread "
                       "to the left = doubts or misses.")

        c1, c2 = st.columns([1, 1.25], gap="medium")
        with c1, st.container(key="card_g_tree"):
            qt = st.segmented_control("Question", ["Q3", "Q2"], default="Q3", key="g_tree_q",
                                      format_func=lambda v: {"Q2": "Q2 · writing task", "Q3": "Q3 · which model"}[v],
                                      label_visibility="collapsed") or "Q3"
            _card(4, "Family tree, as the detector sees it", qt,
                  "Classes joined low in the tree are the ones the detector mixes up most.")
            _chart(family_tree_figure(d, qt), "g_tree")
            st.caption("Cell = the average probability the detector gives the column's class to texts of the row's "
                       "class (all test texts). The diagonal is how sure it is about the right class. The tree joins "
                       "classes by how much probability they share (average linkage).")
        with c2, st.container(key="card_g_slope"):
            _card(6, "How well it travels", "Q2 + Q3",
                  "B-test texts come from the same sources as the training data; SIG is a source it never saw.")
            _chart(slope_figure(d), "g_slope")
            st.caption("Accuracy per class: the share of that class's AI test texts the detector names correctly. "
                       "A class with no SIG texts has only its B-test dot.")

        with st.container(key="card_g_style"):
            _card(5, "Style fingerprints", "Q3",
                  "Each line is one test text crossing seven simple style measurements. Drag along any axis to "
                  "filter; add or remove groups below (three to start, so the bundles stay readable).")
            groups = st.pills("Groups", STYLE_ORDER, default=["claude", "deepseek", "human"], key="g_style_groups",
                              selection_mode="multi", label_visibility="collapsed") or STYLE_ORDER
            _chart(style_figure(s, groups), "g_style")
            st.markdown(_legend(STYLE_ORDER, STYLE_GROUP_COLORS) + style_table_html(s), unsafe_allow_html=True)
            st.caption(f"{STYLE_LINES} lines per group are drawn; the table averages all {len(s):,} sampled test "
                       "texts (400 per model and 400 human), measured on the full cleaned text. Counts are per 100 "
                       "words; unique words = share of different words among the first 150. "
                       "These measurements are not what the detector uses (it reads word and letter patterns); they "
                       "show which habits tell the models apart on the surface.")
