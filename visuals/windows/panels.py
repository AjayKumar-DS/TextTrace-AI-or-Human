"""Experiment: the six views as windows on an empty canvas. They open in a tidy grid; the user can drag a window by its
title bar, resize it from any edge, blow it up to the whole canvas and read how it is made (ⓘ).

Which windows are open lives in st.session_state["windows"] (five at the start, the confusion matrix from the
toolbar); the Question 2 and 3 views stay closed while the text reads as human. Where each window sits, its size,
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
from visuals.q1_ai_or_human.verdict_chart import verdict_figure
from visuals.q3_which_model.html_parts import legend as model_legend, logo
from visuals.q3_which_model.model_stream_chart import model_stream_figure
from visuals.shared.layout import PLOT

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
            st.markdown('<div class="tug"><div class="hempty">Scan a text to see its key words.</div></div>',
                        unsafe_allow_html=True)
            return
        if tug_style_switch() == "Tug-of-war":
            legend, body = "", tug_bars_html(scan.totals, scan.uses)
        else:
            legend = (f'<div class="tlegend"><span style="color:{HUMAN_C}"><i style="background:{HUMAN_C}"></i>human'
                      f'</span><span style="color:{AI_C}"><i style="background:{AI_C}"></i>AI</span></div>')
            # laid out for a window (about 3:2) instead of the old wide strip
            body = f'<div class="tcloud">{tug_cloud(scan.totals, scan.uses, per_side=16, width=520, height=340)}</div>'
        st.markdown(f'<div class="tug"><div class="hhead"><b>Most Notable Words</b>{legend}</div>{body}</div>',
                    unsafe_allow_html=True)


# The two stacked area charts share one frame, so their plot areas come out the same size side by side: a legend row
# of fixed height on top (it may wrap onto two lines), then the chart with the same margins.
STREAM_MARGIN = dict(l=40, r=18, t=6, b=30)


def stream_frame(fig):
    fig.update_layout(margin=STREAM_MARGIN, showlegend=False, xaxis_title_standoff=2, yaxis_title_text="%",
                      yaxis_title_standoff=4)
    return fig


def render_verdict(scan, truth=None):
    """P(human) and P(AI) while reading, with its legend on top like the model chart."""
    with st.container(key="verdict"):
        if not scan:
            st.markdown('<div class="hempty">Scan a text to see the verdict form.</div>', unsafe_allow_html=True)
            return
        st.markdown(f'<div class="slegend"><span style="color:{HUMAN_C}"><i style="background:{HUMAN_C}"></i>human'
                    f'<b>{scan.final5["human"]:.0%}</b></span><span style="color:{AI_C}"><i style="background:{AI_C}">'
                    f'</i>AI<b>{1 - scan.final5["human"]:.0%}</b></span></div>', unsafe_allow_html=True)
        st.plotly_chart(stream_frame(verdict_figure(scan.c5)), key="verdict_stream", **PLOT)


def render_model_stream(scan, truth=None):
    """The six model shares while reading, with the legend (logos, final shares) on top."""
    with st.container(key="q3stream"):
        if not scan:
            st.markdown('<div class="hempty">Scan a text to see the model shares.</div>', unsafe_allow_html=True)
            return
        st.markdown(model_legend(scan.final_q3).replace('class="q3legend"', 'class="q3legend slegend"', 1),
                    unsafe_allow_html=True)
        st.plotly_chart(stream_frame(model_stream_figure(scan.q3)), key="q3_stream", **PLOT)


# Each view: its title, toolbar icon, draw function taking (scan, truth), and the description (ⓘ): what you see, how it
# is calculated (a cheat sheet for the report) and what to try. The SIG label is left out of every view (truth=None).
VIEWS = {
    "tug": dict(
        title="Most Notable Words", icon=":material/cloud:", draw=render_tug,
        about="The words that push this text most toward <b>human</b> (blue) or <b>AI</b> (orange). Word size (cloud) "
              "or bar length (bars) = how hard the word pushes.",
        calc=["The text is cut into 150-word parts (at most 10). Each part becomes one TF-IDF vector: word 1–2-grams "
              "+ character 3–5-grams, 400k features.",
              "The 5-class logistic regression (human, polish, rewrite, generate, scratch) scores it. For every "
              "feature <i>f</i> in the text, with TF-IDF value <i>x<sub>f</sub></i>: <b>pull<sub>f</sub> = "
              "x<sub>f</sub> · (Σ<sub>k</sub> m<sub>k</sub> w<sub>k,f</sub> − w<sub>human,f</sub>)</b>, where "
              "<i>w</i> are the model's weights and m<sub>k</sub> = P(k) / P(AI) mixes the four AI tasks by their "
              "probability. This is the feature's push on log(P(AI) / P(human)).",
              "A feature's pull is split evenly over the places it occurs; a word pair gives half to each word; a "
              "character n-gram goes to the word it sits in.",
              "The model's starting bias is spread evenly over all words, so the words' pushes add up exactly to the "
              "text's log(P(AI) / P(human)).",
              "Per distinct word (case and edge punctuation ignored) the pushes are summed over the whole text: "
              "&gt; 0 pushes to AI, &lt; 0 to human. Cloud: top 16 per side, font size ∝ push. Bars: top 8 per side "
              "on one shared scale."],
        tip="Switch between <b>Word cloud</b> and <b>Tug-of-war</b> (bars) at the top. Hover a word: a card shows its "
            "push and how often it is used, and every place it appears is outlined in the text on the left."),
    "space": dict(
        title="Which writing task is it fitting?", icon=":material/straighten:",
        draw=lambda scan, truth: q2.render(scan, None),
        about="<b>Top:</b> the final probability of each step on the ruler human → polish → rewrite → generate → "
              "scratch. <b>Bottom:</b> the reading trail, one dot per word read; the diamond is where the text ends "
              "up.",
        calc=["The same 5-class logistic regression is run again after every word: on words 1…<i>i</i> (a fresh "
              "TF-IDF vector of that prefix), giving P<sub>i</sub>(k) for the five classes.",
              "The ruler steps are numbered human = 0, polish = 1, rewrite = 2, generate = 3, scratch = 4. A dot sits "
              "at the expected step <b>E<sub>i</sub> = Σ<sub>k</sub> k · P<sub>i</sub>(k)</b>, at height <i>i</i> "
              "(words read), coloured by the class leading after word <i>i</i>.",
              "The bars are the final probabilities. The answer is the most likely of the <b>four AI tasks</b>, so "
              "a text that looks human is still given its closest AI task.",
              "Long texts: after word <i>j</i> of part <i>p</i> the answer is the word-weighted average of the "
              "finished parts' final answers and part <i>p</i> read up to word <i>j</i>."],
        tip="Hover a bar for what that step means, or a dot in the trail to mark that word in the text. A trail that "
            "drifts right means more and more AI evidence."),
    "q3hex": dict(
        title="Hexagon: which LLM wrote the task?", icon=":material/hexagon:",
        draw=lambda scan, truth: q3.render_hexagon(scan, None),
        about="Each corner is one AI model. The path shows the answer moving while the text is read; the star is the "
              "final answer.",
        calc=["A second logistic regression on the same TF-IDF features, trained on the <b>AI texts only</b>, gives "
              "six probabilities: gpt_4o, claude, gemini, qwen, llama, deepseek.",
              "It is run again after every word (words 1…<i>i</i>), like the other reading paths.",
              "Corner <i>k</i> sits at V<sub>k</sub> = (cos θ<sub>k</sub>, sin θ<sub>k</sub>) on a unit hexagon. "
              "After word <i>i</i> the dot is at <b>Σ<sub>k</sub> P<sub>i</sub>(k) · V<sub>k</sub></b>: the "
              "probability-weighted average of the corners. Near the centre = undecided, near a corner = sure.",
              "The answer is the model with the highest final probability. The question is only asked for AI "
              "texts, so this view closes when the verdict is human."],
        tip="Press ▶ Play reading and watch the answer travel between the corners; hover a dot to mark its word in "
            "the text."),
    "verdict": dict(
        title="Stacked Area Chart: Human vs AI", icon=":material/show_chart:",
        draw=render_verdict,
        about="P(human) (blue) and P(AI) (orange) after every word read, stacked to 100%.",
        calc=["The 5-class logistic regression is run again after every word on words 1…<i>i</i>: "
              "<b>P<sub>i</sub>(AI) = 1 − P<sub>i</sub>(human)</b> = the sum of the four AI tasks.",
              "Texts are read in 150-word parts (part 1, part 2 …, at most 10). After word <i>j</i> of part "
              "<i>p</i>: (Σ<sub>finished</sub> n<sub>q</sub> P<sub>q,final</sub> + j · P<sub>p,j</sub>) / "
              "(Σ<sub>finished</sub> n<sub>q</sub> + j), so the last point is the word-weighted average of all "
              "parts.",
              "The dashed lines with arrows mark where the leader changes; a new leader only counts once it stays "
              "ahead for at least 3 words.",
              "<b>The percentage top left</b> (the gauge) is this chart's last point: P(AI) = 1 − P(human) after "
              "the whole text.",
              "<b>The training data is not 50/50.</b> In the B data (340,643 texts): scratch 62%, human 24%, "
              "generate 5%, rewrite 5%, polish 4%. The model was trained with <i>class_weight = balanced</i>, so each "
              "of the 5 classes counts equally, as if each were 20%. Human is 1 class of 5, so 50% is not a neutral "
              "middle: a text with weak evidence drifts toward a high P(AI).",
              "<b>The HUMAN / AI label is a different rule:</b> it takes the single most likely of the 5 classes "
              "(AI when that is not human), not P(AI) ≥ 50%. So the gauge can show 57% AI while the label says "
              "human: P(human) = 43% still beats each AI task on its own (the 57% is split over four tasks).",
              "The Confusion Matrix uses a third rule: a test text is called AI when P(AI) ≥ 50%. Its accuracy "
              "therefore describes that rule, not exactly the label shown top left."],
        tip="Hover the chart: the word read at that moment is marked in the text, and the words not read yet fade. "
            "Watch where the verdict flips."),
    "q3stream": dict(
        title="Stacked Area Chart: Model Distribution", icon=":material/stacked_line_chart:",
        draw=render_model_stream,
        about="The six models' shares after every word read, stacked to 100%. The legend gives the final shares.",
        calc=["The six-model logistic regression (trained on AI texts only) is run again after every word on words "
              "1…<i>i</i>; each band is P<sub>i</sub>(model).",
              "Long texts: the 150-word parts are joined by the same word-weighted average as the other reading "
              "paths.",
              "The arrows at the top name the model that takes the lead; a new leader only counts once it stays "
              "ahead for at least 3 words.",
              "Only asked for AI texts, so this view closes when the verdict is human."],
        tip="Hover the chart to see every model's share after that word; the word is marked in the text."),
    "conf": dict(
        title="Confusion Matrix", icon=":material/grid_on:", draw=accuracy.render,
        about="How often this detector is right on texts it never saw in training. Rows = true answer, columns = the "
              "detector's answer; each cell shows its share of the row and the number of texts.",
        calc=["Test set: the 59,039 held-out texts (B-test + SIG), first 150 words of each, scored once by "
              "scripts/make_app_data.py.",
              "<i>AI or human</i>: all test texts; called AI when P(AI) = 1 − P(human) ≥ 0.5. Rows: human, "
              "AI-modified (polish, rewrite), AI-generated (generate, scratch).",
              "<i>Writing task</i>: AI test texts only; the answer is the most likely of the four AI tasks (4 × 4). "
              "<i>Which model</i>: AI test texts only, the six-model regression (6 × 6).",
              "<b>Cell %</b> = texts in the cell / texts in its row. <b>Overall accuracy</b> = correct texts / all "
              "texts (AI or human: human called human, AI rows called AI; otherwise the diagonal).",
              "<b>Right when it says X</b> = precision of the column your text fell in: of the test texts called X, "
              "the share that really are X. The ring marks your text's true row (Random SIG text only)."],
        tip="Switch between the three questions above the matrix, and hover the two numbers for what they mean. "
            "Try a Random SIG text: the cell marked “you” is where your text landed."),
}
DEFAULT = ["tug", "space", "q3hex", "verdict", "q3stream"]  # the confusion matrix opens from the toolbar
AI_ONLY = {"space", "q3hex", "q3stream"}  # Questions 2 and 3 are only asked for AI texts

ICONS = {  # small inline icons for the title bar (drawn by the browser, so a click needs no rerun)
    "info": '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.6v.1"/></svg>',
    "max": '<svg class="i-max" viewBox="0 0 24 24"><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/></svg>'
           '<svg class="i-min" viewBox="0 0 24 24"><path d="M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5"/></svg>',
}


def open_windows():
    return st.session_state.setdefault("windows", list(DEFAULT))


def hidden(scan):
    """The views that stay closed for this text: Questions 2 and 3 when the verdict is human."""
    return AI_ONLY if scan and not scan.is_ai else set()


def shown(scan):
    return [n for n in open_windows() if n not in hidden(scan)]


def toggle(name):
    now = open_windows()
    now.remove(name) if name in now else now.append(name)


def close_all():
    st.session_state["windows"] = []


def open_all():
    st.session_state["windows"] = list(VIEWS)


TITLE_FONT = "https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,800&display=swap"


def render_title():
    """The app's name, top left: bold display type, no logo (falls back to the page font if the font cannot load)."""
    st.markdown(f'<style>@import url("{TITLE_FONT}");</style>'
                '<div class="apptitle">Visual AI Text Detector</div>', unsafe_allow_html=True)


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


def render_toolbar(scan):
    now, off = shown(scan), hidden(scan)
    with st.container(horizontal=True, key="win_toolbar"):
        for name, v in VIEWS.items():
            st.button(v["title"], icon=v["icon"], key=f"add_{name}", on_click=toggle, args=(name,),
                      type="primary" if name in now else "secondary", disabled=name in off,
                      help="Only for AI texts: this text reads as human" if name in off else None)
        st.button("Open all", key="win_open_all", on_click=open_all)
        st.button("Close all", key="win_close_all", on_click=close_all)
        st.button("Tidy up", icon=":material/dashboard:", key="win_tidy")  # handled in drag.js


def title_bar(name):
    v = VIEWS[name]
    label, about, tip = v["title"], v["about"], v["tip"]
    calc = "".join(f"<li>{step}</li>" for step in v["calc"])
    return (f'<div class="wbar"><span class="wtitle">{label}</span><span class="wtools">'
            f'<button class="wbtn winfob" title="How this view is made">{ICONS["info"]}</button>'
            f'<button class="wbtn wmaxb" title="Full screen (double-click the title bar)">{ICONS["max"]}</button>'
            f'</span></div><div class="winfo-box"><button class="wbtn winfo-x" title="Close">×</button>'
            f'<b>{label}</b><div class="wh">What you see</div><p>{about}</p>'
            f'<div class="wh">How it is calculated</div><ol class="wcalc">{calc}</ol>'
            f'<div class="wh">Try it</div><p>{tip}</p>'
            f'<p class="wmodel">{MODEL}</p></div>')


def render_canvas(scan, truth):
    """The empty area on the right and every open window in it."""
    now = shown(scan)
    # when the verdict hides or brings back the Question 2 and 3 views, the remaining windows are laid out afresh
    off = sorted(hidden(scan))
    reset = st.session_state.get("hidden_before", off) != off
    st.session_state["hidden_before"] = off
    with st.container(key="canvas"):
        if not now:
            st.markdown('<div class="cempty">Open a view with the buttons above.<br>'
                        "Drag a window by its title bar, resize it from any edge.</div>",
                        unsafe_allow_html=True)
        for name in now:
            draw = VIEWS[name]["draw"]
            with st.container(key=f"wnd_{name}"):
                with st.container(horizontal=True, key=f"wbar_{name}"):
                    st.markdown(title_bar(name), unsafe_allow_html=True)
                    st.button("", icon=":material/close:", key=f"wclose_{name}", on_click=toggle, args=(name,),
                              help="Close")
                draw(scan, truth)
    with st.container(key="drag_js"):
        st.iframe(f"<script>\nconst OPEN = {json.dumps(now)};\nconst RESET = {json.dumps(reset)};\n{SCRIPT.read_text(encoding='utf-8')}</script>", height=1)
