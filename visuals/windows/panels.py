"""Experiment: the six views as windows on an empty canvas. They open in a tidy grid; the user can drag a window by its
title bar, resize it from the bottom-right corner, blow it up to the whole canvas and read how it is made (ⓘ).

Which windows are open lives in st.session_state["windows"] (all six at the start). Where each window sits, its size,
full screen and the info box live in the browser (drag.js), so a rerun of the page does not move them.
"""

import json
from pathlib import Path

import streamlit as st

from visuals.detector_accuracy import panels as accuracy
from visuals.q1_ai_or_human import panels as q1
from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C
from visuals.q1_ai_or_human.word_bars import tug_bars_html
from visuals.q1_ai_or_human.word_cloud import tug_cloud
from visuals.q2_writing_task import panels as q2
from visuals.q2_writing_task.colours import RULER, RULER_C
from visuals.q3_which_model import panels as q3
from visuals.q3_which_model.html_parts import logo

SCRIPT = Path(__file__).parent / "drag.js"  # read on every run, so an edit shows without a restart

MODEL = ("<b>Model:</b> TF-IDF (word 1–2-grams + character 3–5-grams, 400k features) + logistic regression, "
         "trained on the 192,710 training texts (clean version). Texts are read in 150-word parts.")


TUG_STYLES = ["Word cloud", "Tug-of-war"]


def tug_style_switch():
    """The cloud / bars switch. Streamlit forgets a widget that is not drawn, so the choice is also kept in
    "tug_style": it survives closing the window and scanning a new text."""
    st.session_state.setdefault("tug_switch", st.session_state.get("tug_style", TUG_STYLES[0]))
    style = st.segmented_control("Show the words as", TUG_STYLES, key="tug_switch", required=True,
                                 label_visibility="collapsed")
    st.session_state["tug_style"] = style
    return style


def render_tug(scan, truth=None):
    """The strongest words, as a word cloud or as bars pulling left (human) and right (AI)."""
    with st.container(key="tug"):
        if not (scan and any(scan.totals.values())):
            st.markdown('<div class="tug"><div class="hempty">Scan a text to see its strongest words.</div></div>',
                        unsafe_allow_html=True)
            return
        if tug_style_switch() == "Tug-of-war":
            legend, body = "", tug_bars_html(scan.totals, scan.uses)
        else:
            legend = (f'<div class="tlegend"><span style="color:{HUMAN_C}"><i style="background:{HUMAN_C}"></i>human'
                      f'</span><span style="color:{AI_C}"><i style="background:{AI_C}"></i>AI</span></div>')
            # laid out for a window (about 3:2) instead of the old wide strip
            body = f'<div class="tcloud">{tug_cloud(scan.totals, scan.uses, per_side=16, width=520, height=340)}</div>'
        st.markdown(f'<div class="tug"><div class="hhead"><b>Word tug-of-war</b>{legend}</div>{body}</div>',
                    unsafe_allow_html=True)


# name: (title, icon, draw function taking (scan, truth), how it is made, what to try)
VIEWS = {
    "tug": ("Word tug-of-war", ":material/cloud:", render_tug,
            "The words that push this text most toward <b>human</b> (blue) or <b>AI</b> (orange); word size or bar length = push. "
            "Every TF-IDF feature in the text pulls the 5-class model by <i>weight × value</i> on log(P(AI) / "
            "P(human)); a feature's pull is split over the words it comes from, and the model's starting bias is "
            "spread over all words, so the pushes add up to the final verdict. The cloud shows the top 16 words per side, the bars the top 8.",
            "Switch between <b>Word cloud</b> and <b>Tug-of-war</b> (bars) at the top. Hover a word: a card shows its push and how often it is used, and every place it appears is outlined in "
            "the text on the left."),
    "verdict": ("Verdict while reading", ":material/show_chart:", lambda scan, truth: q1.render_verdict_stream(scan),
                "P(human) and P(AI) after every word: the 5-class model is run again on words 1…i of the text. "
                "P(AI) = the sum of the four AI tasks. Longer texts are cut into 150-word parts (part 1, part 2 …) "
                "and the parts are averaged by their number of words.",
                "Hover the line: the word read at that moment is marked in the text, and the words not read yet fade. "
                "Watch where the verdict flips."),
    "space": ("Writing task", ":material/straighten:", q2.render,
              "<b>Top:</b> the final probability of each step on the ruler human → polish → rewrite → generate → "
              "scratch (5-class model). <b>Bottom:</b> one dot per word read, at the probability-weighted step and "
              "coloured by the task leading then; the diamond is the final position. The answer is the most likely of "
              "the four AI tasks.",
              "Hover a bar for what that step means, or a dot in the trail to mark that word in the text. A trail "
              "that drifts right means more and more AI evidence."),
    "q3hex": ("Model hexagon", ":material/hexagon:", q3.render_hexagon,
              "A second logistic regression, trained on the AI texts only, gives six model probabilities. Each corner "
              "is one model; after every word the dot sits at the probability-weighted average of the corners, so "
              "the path shows the answer moving while the text is read. The star is the final answer; ▶ Play "
              "reading replays it.",
              "Press ▶ Play reading and watch the answer travel between the corners; hover a dot to mark its word in "
              "the text."),
    "q3stream": ("Model stream", ":material/stacked_line_chart:", lambda scan, truth: q3.render_stream(scan),
                 "The same six-model logistic regression, run again after every word; each band is one model's "
                 "share (they add up to 100%). The arrows at the top name the model that takes the lead.",
                 "Hover the stream to see every model's share after that word; the word is marked in the text."),
    "conf": ("Detector accuracy", ":material/grid_on:", accuracy.render,
             "How often this detector is right on the 59,039 held-out test texts (B-test + SIG, never used in "
             "training). Rows = true answer, columns = the detector's answer. <i>AI or human</i>: all texts, AI when "
             "P(AI) ≥ 0.5; <i>Writing task</i> and <i>Which model</i>: AI texts only. The ringed cell is your text's "
             "true answer (Random SIG text only).",
             "Switch between the three questions above the matrix, and hover the two numbers for what they mean. "
             "Try a Random SIG text: the cell marked “you” is where your text landed."),
}

ICONS = {  # small inline icons for the title bar (drawn by the browser, so a click needs no rerun)
    "info": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.6v.1"/></svg>',
    "max": '<svg class="i-max" viewBox="0 0 24 24"><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/></svg>'
           '<svg class="i-min" viewBox="0 0 24 24"><path d="M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5"/></svg>',
}


def open_windows():
    return st.session_state.setdefault("windows", list(VIEWS))  # all six open at the start


def toggle(name):
    now = open_windows()
    now.remove(name) if name in now else now.append(name)


def close_all():
    st.session_state["windows"] = []


def open_all():
    st.session_state["windows"] = list(VIEWS)


PROJECT_NAME = "TextTrace"  # placeholder name, shown top left
TAGLINE = "Human or AI? Which task? Which model?"


def render_brand():
    initials = "".join(c for c in PROJECT_NAME if c.isupper())[:2] or PROJECT_NAME[:2]
    st.markdown(f'<div class="brand"><span class="bmark">{initials}</span><b>{PROJECT_NAME}</b>'
                f'<span class="bsub">{TAGLINE}</span></div>', unsafe_allow_html=True)


def render_answers(scan):
    """Under the prediction: the answers to Question 2 and Question 3 in one line each."""
    with st.container(key="answers"):
        if not scan:
            rows = [("Writing task", "—", "", ""), ("Closest model", "—", "", "")]
        else:
            task = max(RULER[1:], key=scan.final5.get)
            model = max(scan.final_q3, key=scan.final_q3.get)
            rows = [("Writing task", task, f"{scan.final5[task]:.0%}",
                     f'<i class="adot" style="background:{RULER_C[task]}"></i>'),
                    ("Closest model", model, f"{scan.final_q3[model]:.0%}", logo(model))]
        st.markdown("".join(f'<div class="arow"><span>{k}</span>{mark}<b>{v}</b><em>{p}</em></div>'
                            for k, v, p, mark in rows), unsafe_allow_html=True)


def render_toolbar():
    now = open_windows()
    with st.container(horizontal=True, key="win_toolbar"):
        for name, (label, icon, *_) in VIEWS.items():
            st.button(label, icon=icon, key=f"add_{name}", on_click=toggle, args=(name,),
                      type="primary" if name in now else "secondary")
        st.button("Open all", key="win_open_all", on_click=open_all)
        st.button("Close all", key="win_close_all", on_click=close_all)
        st.button("Tidy up", icon=":material/dashboard:", key="win_tidy")  # handled in drag.js


def title_bar(name):
    label, _, _, about, tip = VIEWS[name]
    return (f'<div class="wbar"><span class="wtitle">{label}</span><span class="wtools">'
            f'<button class="wbtn winfob" title="How this view is made">{ICONS["info"]}</button>'
            f'<button class="wbtn wmaxb" title="Full screen (double-click the title bar)">{ICONS["max"]}</button>'
            f'</span></div><div class="winfo-box"><button class="wbtn winfo-x" title="Close">×</button>'
            f'<b>{label}</b><div class="wh">What you see</div><p>{about}</p>'
            f'<div class="wh">Try it</div><p>{tip}</p>'
            f'<p class="wmodel">{MODEL}</p></div>')


def render_canvas(scan, truth):
    """The empty area on the right and every open window in it."""
    now = open_windows()
    with st.container(key="canvas"):
        if not now:
            st.markdown('<div class="cempty">Open a view with the buttons above.<br>'
                        "Drag a window by its title bar, resize it from the bottom-right corner.</div>",
                        unsafe_allow_html=True)
        for name in now:
            draw = VIEWS[name][2]
            with st.container(key=f"wnd_{name}"):
                with st.container(horizontal=True, key=f"wbar_{name}"):
                    st.markdown(title_bar(name), unsafe_allow_html=True)
                    st.button("", icon=":material/close:", key=f"wclose_{name}", on_click=toggle, args=(name,),
                              help="Close")
                draw(scan, truth)
    with st.container(key="drag_js"):
        st.iframe(f"<script>\nconst OPEN = {json.dumps(now)};\n{SCRIPT.read_text(encoding='utf-8')}</script>", height=1)
