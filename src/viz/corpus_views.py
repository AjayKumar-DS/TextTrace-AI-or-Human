"""Corpus views: the overview and Question 1 across the whole held-out test set.

Data comes from app_data/make_corpus_views.py (run once): the TF-IDF detector's AI score for each of the 59,039 B-test +
SIG texts (none used in training).

Every view reads the same selection (source / model / task filters, AI-score range, threshold), so filtering or
brushing in one view updates all the others.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.viz.reading_figures import MODEL_ICONS

# Blue = human, orange = AI (light orange = AI-modified, dark orange = AI-generated): an ordered, colour-blind-safe
# scale of "how much AI", unlike green vs. red.
HUMAN_C, MOD_C, GEN_C = "#2F6CA8", "#E39A4F", "#A9501B"
INK, MUTED, LINE, CARD = "#2F2A23", "#6E6457", "#DDD3C2", "#FBF8F2"
FONT = dict(family="Source Sans Pro, Source Sans 3, sans-serif", size=14, color=INK)
LABELS = ["human", "ai_modified", "ai_generated"]
LABEL_NAME = {"human": "Human", "ai_modified": "AI-modified", "ai_generated": "AI-generated"}
LABEL_COLOR = {"human": HUMAN_C, "ai_modified": MOD_C, "ai_generated": GEN_C}
LABEL_TEXT = {"human": "white", "ai_modified": INK, "ai_generated": "white"}
SOURCE_NAME = {
    "peer_review": "Peer reviews",
    "mirage_dig": "MIRAGE · DIG",
    "mirage_sig": "MIRAGE · SIG",
    "oeq": "Open questions",
    "aita_yta": "Reddit AITA · YTA",
    "aita_nta": "Reddit AITA · NTA",
}
MODELS = ["gpt_4o", "claude", "gemini", "qwen", "llama", "deepseek"]
TASKS = ["scratch", "generate", "polish", "rewrite"]
N_BINS = 20


@st.cache_data(show_spinner=False)
def load_predictions():
    df = pd.read_parquet("app_data/corpus_predictions.parquet")
    df["model"] = df["model"].fillna("")
    return df


@st.cache_data(show_spinner=False)
def load_meta():
    """Every text's split and labels from the shared TF-IDF metadata, for the 'learned from' card."""
    return pd.read_parquet("SPARSE_REPRESENTATION/meta_tfidf.parquet",
                           columns=["part", "label", "source", "model", "task5"])


SPLITS = [("Total texts", None), ("Training", ["train"]), ("Validation", ["B-val"]), ("Test", ["B-test"]),
          ("SIG · held out", ["SIG"])]
# Writing tasks take the colour of the label they produce: scratch/generate -> AI-generated (dark oranges),
# rewrite/polish -> AI-modified (light oranges), so the task bar reads on the same human-to-AI scale as everything else.
TASK_COLOR = {"scratch": GEN_C, "generate": "#C8733A", "rewrite": MOD_C, "polish": "#F0C792"}


def rgba(hex_color, alpha):
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def header_html():
    """The dataset at a glance: how all texts are split between training, validation and the two test sets."""
    meta = load_meta()
    n = len(meta)
    tiles = []
    for name, parts in SPLITS:
        k = n if parts is None else int(meta["part"].isin(parts).sum())
        share = "" if parts is None else f" <em>{k / n:.1%}</em>"
        bar = "" if parts is None else f'<div class="kbar"><i style="width:{100 * k / n:.1f}%"></i></div>'
        tiles.append(f"<div><b>{k:,}</b><span>{name}{share}</span>{bar}</div>")
    return f'<div class="chdr">{"".join(tiles)}</div>'


def train_subset(sel, use_model=True, use_task=True):
    """Training texts that match the filters. Model and task filters only narrow the AI texts (as everywhere)."""
    meta = load_meta()
    tr = meta[meta["part"] == "train"]
    ai = (tr["label"] != "human").to_numpy()
    keep = np.ones(len(tr), bool)
    if sel["source"]:
        keep &= tr["source"].isin(sel["source"]).to_numpy()
    if use_model and sel["model"]:
        keep &= ~ai | tr["model"].isin(sel["model"]).to_numpy()
    if use_task and sel["task"]:
        keep &= ~ai | tr["task5"].isin(sel["task"]).to_numpy()
    return tr[keep]


def donut_figure(counts, n):
    """Training labels as a donut, starting at 12 o'clock and running clockwise, with the total in the middle."""
    fig = go.Figure(go.Pie(
        labels=[LABEL_NAME[k] for k in LABELS], values=[int(counts.get(k, 0)) for k in LABELS], hole=0.6,
        sort=False, direction="clockwise",
        marker=dict(colors=[LABEL_COLOR[k] for k in LABELS], line=dict(color=CARD, width=2)),
        texttemplate="<b>%{percent:.0%}</b>", textposition="inside", insidetextorientation="horizontal",
        textfont=dict(color=[LABEL_TEXT[k] for k in LABELS], size=13),
        hovertemplate="%{label}<br>%{value:,} training texts (%{percent:.1%})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b style='font-size:21px'>{n:,}</b><br>training texts", showarrow=False,
                       font=dict(size=13, color=INK))
    base_layout(fig, 240, showlegend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig


def bars_figure(keys, names, vals, colors, chosen, height, logos=None, label_width=72):
    """Horizontal bars, first key on top, with count and share written next to each bar. Selected keys stay
    bright and the others fade; with logos, each key's logo sits in front of its bar."""
    total = sum(vals) or 1
    top = max(vals) or 1
    r = slice(None, None, -1)  # Plotly draws the first bar at the bottom
    fig = go.Figure(go.Bar(
        y=names[r], x=vals[r], orientation="h",
        marker=dict(color=[fade(c, [k])[0] for c, k in zip(colors, chosen)][r], line=dict(width=0)),
        customdata=[[k] for k in keys][r], text=[f"\u2003{v:,}  ·  {v / total:.1%}" for v in vals][r],
        textposition="outside", cliponaxis=False, textfont=dict(size=12, color=INK),
        hovertemplate="%{y}: %{x:,} AI training texts<extra></extra>",
    ))
    base_layout(fig, height, dragmode="select", clickmode="event+select", bargap=0.38, showlegend=False)
    left = -0.07 * top if logos else 0
    fig.update_xaxes(visible=False, range=[left, top * 1.6], fixedrange=True)
    fig.update_yaxes(fixedrange=True, showgrid=False, tickfont=dict(size=13))
    fig.update_yaxes(automargin=False)
    fig.update_layout(margin=dict(l=label_width, r=4, t=4, b=4))
    for name, src in zip(names, logos or []):
        fig.add_layout_image(source=src, xref="x", yref="y", x=left / 2, y=name, sizex=-left * 0.85, sizey=0.8,
                             xanchor="center", yanchor="middle", sizing="contain", layer="above")
    return fig


def training_card(sel):
    """Training set composition: a donut that follows every filter, plus task and model bars that also act as
    filters (drag across them)."""
    tr = train_subset(sel)
    n = len(tr)
    counts = tr["label"].value_counts()
    st.markdown('<div class="ttrain"><h3>Training set composition <span class="sub">follows the filters</span>'
                "</h3></div>", unsafe_allow_html=True)
    if not n:
        st.info("No training texts match these filters.")
        return
    d1, d2 = st.columns([1.15, 1], gap="small", vertical_alignment="center")
    with d1:
        chart(donut_figure(counts, n), "c_donut_fig")
    d2.markdown("".join(
        f'<div class="dkey"><i style="background:{LABEL_COLOR[k]}"></i><div><b>{LABEL_NAME[k]}</b>'
        f'<span>{counts.get(k, 0):,} ({counts.get(k, 0) / n:.0%})</span></div></div>' for k in LABELS
    ), unsafe_allow_html=True)

    ai = train_subset(sel, use_task=False)
    ai = ai[ai["label"] != "human"]
    tasks = ai["task5"].value_counts()
    order = ["scratch", "generate", "rewrite", "polish"]
    st.markdown('<div class="ttrain"><h4>AI writing tasks <span class="sub">dark = AI-generated, light = '
                "AI-modified · ⇲ drag to filter</span></h4></div>", unsafe_allow_html=True)
    chart(bars_figure(order, order,
                      [int(tasks.get(t, 0)) for t in order], [TASK_COLOR[t] for t in order],
                      [not sel["task"] or t in sel["task"] for t in order], 150), "c_task_fig", on_task_select)

    ai = train_subset(sel, use_model=False)
    ai = ai[ai["label"] != "human"]
    models = ai["model"].value_counts()
    st.markdown('<div class="ttrain"><h4>AI models <span class="sub">⇲ drag to filter</span></h4></div>',
                unsafe_allow_html=True)
    chart(bars_figure(MODELS, MODELS, [int(models.get(m, 0)) for m in MODELS], ["#8A6A4B"] * len(MODELS),
                      [not sel["model"] or m in sel["model"] for m in MODELS], 210,
                      logos=[MODEL_ICONS[m] for m in MODELS]), "c_model_fig", on_model_select)


def flow_figure(sel):
    """Sankey from source to label for every text that matches the source/model/task filters."""
    meta = load_meta()
    ai = (meta["label"] != "human").to_numpy()
    keep = np.ones(len(meta), bool)
    if sel["source"]:
        keep &= meta["source"].isin(sel["source"]).to_numpy()
    if sel["model"]:
        keep &= ~ai | meta["model"].isin(sel["model"]).to_numpy()
    if sel["task"]:
        keep &= ~ai | meta["task5"].isin(sel["task"]).to_numpy()
    g = meta[keep].groupby(["source", "label"]).size()
    g = g[g > 0]
    total = int(g.sum())
    src_tot = g.groupby(level=0).sum().sort_values(ascending=False)
    lab_tot = g.groupby(level=1).sum()
    srcs, labs = list(src_tot.index), [lab for lab in LABELS if lab in lab_tot.index]
    pos = {s: i for i, s in enumerate(srcs)} | {lab: len(srcs) + j for j, lab in enumerate(labs)}
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            label=[f"{SOURCE_NAME[s]}  {src_tot[s]:,}" for s in srcs]
            + [f"{LABEL_NAME[lab]}  {lab_tot[lab]:,} ({lab_tot[lab] / total:.0%})" for lab in labs],
            color=["#8A6A4B"] * len(srcs) + [LABEL_COLOR[lab] for lab in labs],
            pad=26, thickness=24, line=dict(width=0),
            hovertemplate="%{label}<extra></extra>",
        ),
        link=dict(
            source=[pos[s] for s, _ in g.index], target=[pos[lab] for _, lab in g.index], value=g.to_numpy(),
            color=[rgba(LABEL_COLOR[lab], 0.38) for _, lab in g.index],
            hovertemplate="%{source.label} → %{target.label}<br>%{value:,} texts<extra></extra>",
        ),
        textfont=dict(size=15, color=INK, family=FONT["family"]),
    ))
    base_layout(fig, 640)
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=20))
    return fig, total


def selection():
    s = st.session_state
    return dict(
        source=s.get("c_source") or [],
        model=s.get("c_model") or [],
        task=s.get("c_task") or [],
        range=s.get("c_range", (0.0, 1.0)),
        threshold=s.get("c_threshold", 0.5),
    )


def mask(df, sel, use_source=True, use_range=True):
    """Rows that match the selection. Model and task filters only apply to AI texts (human texts have neither), so a
    model filter keeps every human text and false-alarm rates stay comparable."""
    m = np.ones(len(df), bool)
    ai = (df["label"] != "human").to_numpy()
    if use_source and sel["source"]:
        m &= df["source"].isin(sel["source"]).to_numpy()
    if sel["model"]:
        m &= ~ai | df["model"].isin(sel["model"]).to_numpy()
    if sel["task"]:
        m &= ~ai | df["task"].isin(sel["task"]).to_numpy()
    score = df["p_ai"].to_numpy()
    lo, hi = sel["range"]
    if use_range:
        m &= (score >= lo) & ((score < hi) | (hi >= 1))
    return m


def wrong_share(d, label, t):
    if not len(d):
        return None
    return float((d["p_ai"] >= t).mean() if label == "human" else (d["p_ai"] < t).mean())


def fade(hex_color, keep):
    """Per-mark colour, see-through when not selected. (A per-point opacity list would break Plotly selections.)"""
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return [hex_color if k else f"rgba({r},{g},{b},0.28)" for k in keep]


def legend_html():
    return "".join(
        f'<span class="clegend"><i style="background:{LABEL_COLOR[k]}"></i>{LABEL_NAME[k]}</span>' for k in LABELS
    )


SHAPE_CHAR = {"human": "●", "ai_modified": "◆", "ai_generated": "■"}


def error_legend_html():
    return "".join(
        f'<span class="clegend"><b style="color:{LABEL_COLOR[k]}">{SHAPE_CHAR[k]}</b>{WRONG_NAME[k]}</span>'
        for k in LABELS
    )


def base_layout(fig, height, **kw):
    fig.update_layout(
        height=height, font=FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=10, b=10), hoverlabel=dict(font=FONT, bgcolor=CARD), **kw,
    )
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE, automargin=True, title_standoff=12)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE, automargin=True)
    return fig


def overview_figure(df, sel):
    # Composition is about what is in the data, so the score range and "only mistakes" do not apply here.
    base = df[mask(df, sel, use_source=False, use_range=False)]
    ct = pd.crosstab(base["source"], base["label"]).reindex(columns=LABELS, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values().index]  # largest source on top
    share = ct.div(ct.sum(axis=1), axis=0) * 100
    names = [f"{SOURCE_NAME[s]}<br><span style='font-size:12px'>{n:,} texts</span>" for s, n in ct.sum(axis=1).items()]
    fig = go.Figure()
    for lab in LABELS:
        chosen = [not sel["source"] or s in sel["source"] for s in ct.index]
        fig.add_bar(
            y=names, x=share[lab], orientation="h", name=LABEL_NAME[lab],
            marker=dict(color=fade(LABEL_COLOR[lab], chosen), line=dict(width=0)),
            text=[f"{v:.0f}%" if v >= 9 else "" for v in share[lab]], textposition="inside", textangle=0,
            insidetextanchor="middle", textfont=dict(color=LABEL_TEXT[lab], size=13),
            customdata=np.column_stack([ct.index, ct[lab]]),
            hovertemplate="%{y}<br>" + LABEL_NAME[lab] + ": %{customdata[1]:,} texts (%{x:.1f}%)<extra></extra>",
        )
    base_layout(
        fig, 440, barmode="stack", dragmode="select", clickmode="event+select", bargap=0.28,
        showlegend=False,  # the legend is HTML in the card heading (see legend_html)
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_layout(margin=dict(l=150))  # Plotly underestimates the label width with this font
    return fig


def score_figure(sel_df, sel):
    t, (lo, hi) = sel["threshold"], sel["range"]
    left = np.arange(N_BINS) / N_BINS
    in_range = (left >= lo - 1e-9) & (left + 1 / N_BINS <= hi + 1e-9)
    cap = 30
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.13)
    for r, lab in enumerate(LABELS, 1):
        d = sel_df[sel_df["label"] == lab]
        counts = np.bincount(d["bin"], minlength=N_BINS)
        pct = counts / max(len(d), 1) * 100
        fig.add_bar(
            x=left + 0.025, y=np.minimum(pct, cap), width=0.046, row=r, col=1, showlegend=False,
            marker=dict(color=fade(LABEL_COLOR[lab], in_range), line=dict(width=0)),
            customdata=np.column_stack([counts, pct, left, left + 0.05]),
            hovertemplate="AI score %{customdata[2]:.2f}–%{customdata[3]:.2f}<br>%{customdata[0]:,} texts "
            "(%{customdata[1]:.1f}%)<extra>" + LABEL_NAME[lab] + "</extra>",
        )
        over = pct > cap  # bars taller than the axis get their value written on top
        if over.any():
            fig.add_scatter(
                x=(left + 0.025)[over], y=[cap * 0.86] * over.sum(), mode="text", row=r, col=1, showlegend=False,
                textposition=["middle left" if x > 0.5 else "middle right" for x in (left + 0.025)[over]],
                text=[f"<b>{v:.0f}%</b>" for v in pct[over]], textfont=dict(color=INK, size=12),
                hoverinfo="skip",
            )
        wrong = wrong_share(d, lab, t)
        what = "flagged as AI" if lab == "human" else "missed"
        note = f"<b style='color:#A3361F'>{wrong:.1%} {what}</b>" if wrong is not None else "no texts"
        fig.add_annotation(
            text=f"<b>{LABEL_NAME[lab]}</b>   {note}", xref="x domain", yref="y domain",
            x=0, y=1.03, showarrow=False, xanchor="left", yanchor="bottom", font=dict(size=13, color=INK), row=r, col=1,
            xshift=10,
        )
        # The wrong side of the threshold for this group, tinted: human texts right of it, AI texts left of it.
        x0, x1 = (t, 1) if lab == "human" else (0, t)
        fig.add_vrect(x0=x0, x1=x1, fillcolor="#A3361F", opacity=0.07, line_width=0, layer="below", row=r, col=1)
        fig.update_yaxes(range=[0, cap], ticksuffix="%", tickvals=[0, 10, 20], row=r, col=1)
    for r in (1, 2, 3):
        fig.add_vline(x=t, line=dict(color=INK, width=2, dash="dash"), row=r, col=1)
    fig.add_annotation(text=f"threshold {t:.2f}", x=t, y=0.9, xref="x", yref="y domain", showarrow=False,
                       xanchor="left" if t <= 0.7 else "right", xshift=6 if t <= 0.7 else -6,
                       font=dict(size=12, color=INK), bgcolor=CARD, row=1, col=1)
    base_layout(fig, 430, dragmode="select", selectdirection="h", bargap=0)
    fig.update_xaxes(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1], fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_xaxes(ticktext=["0<br>human", "0.25", "0.5", "0.75", "1<br>AI"], row=3, col=1)
    fig.update_layout(margin=dict(t=58))
    return fig


SYMBOL = {"human": "circle", "ai_modified": "diamond", "ai_generated": "square"}
WRONG_NAME = {"human": "Human wrongly flagged as AI", "ai_modified": "AI-modified missed",
              "ai_generated": "AI-generated missed"}


def error_figure(df, sel):
    t = sel["threshold"]
    d_all = df[mask(df, sel, use_source=False, use_range=False)]
    order = d_all["source"].value_counts().sort_values().index
    fig = go.Figure()
    top = 0.0
    for k, lab in enumerate(LABELS):
        xs, ys, texts, srcs, ns = [], [], [], [], []
        for i, src in enumerate(order):
            d = d_all[(d_all["source"] == src) & (d_all["label"] == lab)]
            w = wrong_share(d, lab, t)
            if w is None:
                continue
            xs.append(w * 100), ys.append(i + (k - 1) * 0.24), texts.append(f"{w:.1%}")
            srcs.append(src), ns.append(len(d))
            top = max(top, w * 100)
        chosen = [not sel["source"] or s in sel["source"] for s in srcs]
        fig.add_scatter(
            x=xs, y=ys, mode="markers+text", name=WRONG_NAME[lab], text=texts, textposition="middle right",
            textfont=dict(size=12, color=INK),
            marker=dict(symbol=SYMBOL[lab], size=12, color=fade(LABEL_COLOR[lab], chosen),
                        line=dict(width=1, color="white")),
            customdata=np.column_stack([srcs, ns]) if srcs else None,
            hovertemplate="%{customdata[0]}<br>" + WRONG_NAME[lab] + ": %{x:.1f}% of %{customdata[1]:,} texts<extra></extra>",
        )
    for i in range(len(order)):
        fig.add_hline(y=i, line=dict(color=LINE, width=1))
    base_layout(fig, 440, dragmode="select", clickmode="event+select", showlegend=False)  # legend: error_legend_html
    fig.update_layout(margin=dict(l=150))
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=[SOURCE_NAME[s] for s in order], showgrid=False,
                     range=[-0.6, len(order) - 0.4], fixedrange=True)
    fig.update_xaxes(range=[0, max(5, top * 1.3)], ticksuffix="%", fixedrange=True)
    return fig


# --- callbacks: turn clicks and brushes into the shared selection -------------------------------------------------

def _points(key):
    ev = st.session_state.get(key)
    return (ev or {}).get("selection", {}).get("points", []) if ev else []


def on_source_click(key):
    """Drag across bars or dots to filter by those sources. Empty selections are ignored: the chart redraws after a
    filter and Streamlit then reports an empty selection, which must not undo it. Use Reset or the buttons to clear."""
    srcs = sorted({p["customdata"][0] for p in _points(key) if p.get("customdata")})
    if srcs:
        st.session_state["c_source"] = srcs


def on_overview_select():
    on_source_click("c_over_fig")


def on_errors_select():
    on_source_click("c_err_fig")


def _picked(key):
    return sorted({p["customdata"][0] for p in _points(key) if p.get("customdata")})


def on_task_select():
    """Drag across the task bars to filter by those tasks (empty selections are ignored, as for sources)."""
    if picked := _picked("c_task_fig"):
        st.session_state["c_task"] = picked


def on_model_select():
    if picked := _picked("c_model_fig"):
        st.session_state["c_model"] = picked


def on_score_brush():
    ev = st.session_state.get("c_score_fig") or {}
    boxes = ev.get("selection", {}).get("box", [])
    if boxes and boxes[0].get("x"):
        x0, x1 = sorted(boxes[0]["x"][:2])
        lo = max(0.0, np.floor(x0 * N_BINS) / N_BINS)
        hi = min(1.0, np.ceil(x1 * N_BINS) / N_BINS)
        st.session_state["c_range"] = (float(lo), float(hi if hi > lo else lo + 1 / N_BINS))
    elif not ev.get("selection", {}).get("points"):
        st.session_state["c_range"] = (0.0, 1.0)  # double-click clears the brush


def reset():
    """Reset all controls by assigning their defaults (removing the keys can leave the browser's widgets out of sync)."""
    st.session_state.update(c_source=[], c_model=[], c_task=[], c_range=(0.0, 1.0), c_threshold=0.5)


# --- the section ---------------------------------------------------------------------------------------------------

def head(letter, title, note=""):
    return (f'<div class="chead"><span class="cletter">{letter}</span><div><h3>{title}</h3>'
            f'{f"<p>{note}</p>" if note else ""}</div></div>')


def chart(fig, key, on_select=None):
    """Plotly chart without the toolbar; with on_select, dragging across it selects (box selection)."""
    extra = dict(on_select=on_select, selection_mode="box") if on_select else {}
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, width="stretch", **extra)


def corpus_section():
    df = load_predictions()
    st.session_state.setdefault("c_threshold", 0.5)
    st.session_state.setdefault("c_range", (0.0, 1.0))
    with st.container(key="corpus"):
        st.markdown(
            '<div class="ctitle"><h2>Explore the data</h2></div>' + header_html(),
            unsafe_allow_html=True,
        )
        with st.container(key="cfilters"):
            c1, c4 = st.columns([5, 1], gap="medium", vertical_alignment="bottom")
            c1.pills("Source", list(SOURCE_NAME), key="c_source", selection_mode="multi",
                     format_func=SOURCE_NAME.get)
            c4.button("Reset all", icon=":material/restart_alt:", on_click=reset, key="c_reset", width="stretch")
            c2, c3 = st.columns([1.4, 1], gap="large")
            c2.pills("Model (AI texts)", MODELS, key="c_model", selection_mode="multi")
            c3.pills("Writing task (AI texts)", TASKS, key="c_task", selection_mode="multi")

        sel = selection()
        sel_df = df[mask(df, sel, use_range=False)]

        # Row 1, what is in the data: training set composition next to a large source -> text type flow.
        c1, c2 = st.columns([1, 1.75], gap="medium")
        with c1, st.container(key="card_c_train"):
            training_card(sel)
        with c2, st.container(key="card_c_flow"):
            fig, total = flow_figure(sel)
            st.markdown(head("A", "From sources to text types", f"{total:,} texts \u00b7 follows the filters"),
                        unsafe_allow_html=True)
            chart(fig, "c_flow_fig")

        # Row 2, per source (same rows in both): what the test set holds -> where the detector goes wrong.
        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(key="card_c_overview"):
            st.markdown(head("B", "Test texts by source", f"{len(sel_df):,} test texts \u00b7 \u21f2 drag across "
                             "bars to filter") + legend_html(), unsafe_allow_html=True)
            chart(overview_figure(df, sel), "c_over_fig", on_overview_select)
        with c2, st.container(key="card_c_errors"):
            st.markdown(head("C", "Where it goes wrong", "\u21f2 drag across dots to filter") + error_legend_html(),
                        unsafe_allow_html=True)
            chart(error_figure(df, sel), "c_err_fig", on_errors_select)

        # Row 3, how well it separates: score distributions with the threshold, full width.
        with st.container(key="card_c_scores"):
            st.markdown(head("D", "Score distributions & threshold",
                             "Shaded = wrong side \u00b7 \u21f2 drag to select a score range"), unsafe_allow_html=True)
            chart(score_figure(sel_df, sel), "c_score_fig", on_score_brush)
            s1, s2 = st.columns(2, gap="large")
            s1.slider("Threshold", 0.05, 0.95, step=0.05, key="c_threshold",
                      help="Texts with an AI score at or above this value are called AI. At 0.50 this matches "
                      "the model's own rule for 99% of texts.")
            s2.slider("Score range", 0.0, 1.0, step=0.05, key="c_range",
                      help="Same as dragging across chart D. Double-click the chart to clear.")

        # Row 4: how the calls add up (confusion matrix) next to what the model learned (word cloud).
        from src.viz.extra_views import CONFUSION_VIEWS, confusion_figure, learned_cloud_html  # here: it imports us

        c1, c2 = st.columns([1, 1.15], gap="medium")
        with c1, st.container(key="card_c_confusion"):
            view = st.session_state.get("c_conf_view") or CONFUSION_VIEWS[0]  # the switch below; read first for the note
            fig, acc = confusion_figure(sel_df, sel["threshold"], view)
            if view == CONFUSION_VIEWS[0]:
                note = (f"{len(sel_df):,} test texts · threshold {sel['threshold']:.2f} · accuracy {acc:.1%}"
                        " · follows filters and threshold")
            else:
                n_ai = int((sel_df["label"] != "human").sum())
                note = (f"{n_ai:,} AI test texts (the question is only asked for AI texts) · accuracy {acc:.1%}"
                        " · follows filters")
            st.markdown(head("E", "Confusion matrix", note), unsafe_allow_html=True)
            st.segmented_control("Question", CONFUSION_VIEWS, default=CONFUSION_VIEWS[0], key="c_conf_view",
                                 label_visibility="collapsed")
            chart(fig, "c_conf_fig")
        with c2, st.container(key="card_c_cloud"):
            st.markdown(head("F", "Words the model learned", "Bigger = heavier weight in the logistic regression"),
                        unsafe_allow_html=True)
            view = st.segmented_control("Cloud", ["Human vs AI", "Which model"], default="Human vs AI",
                                        key="c_cloud_view", label_visibility="collapsed") or "Human vs AI"
            st.markdown(learned_cloud_html(view), unsafe_allow_html=True)

        # Row 5: the logistic regression behind Question 1, drawn as the classic S-curve.
        from src.viz.extra_views import logistic_figure

        with st.container(key="card_c_logistic"):
            st.markdown(head("G", "What the logistic regression looks like",
                             "Each dot is a test text at its true answer (human = 0, AI = 1), placed by the model's "
                             "linear score · follows filters and threshold · up to 1,200 dots per label"),
                        unsafe_allow_html=True)
            chart(logistic_figure(sel_df, sel["threshold"]), "c_logit_fig")
            st.caption("The model adds up one weight per word or letter pattern (400,000 TF-IDF features) into a "
                       "single score z, then squeezes it through the S-shaped sigmoid to get P(AI). Texts past the "
                       "dashed threshold are called AI. Dots on the wrong side are the mistakes counted in chart E. "
                       "The 5-class model's z is log(P(any AI task) / P(human)), so it is exactly the score the "
                       "detector uses.")
