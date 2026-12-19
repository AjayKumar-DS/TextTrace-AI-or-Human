"""Draws the title and the short answers to Questions 2 and 3."""

from visuals.q2_writing_task.colours import RULER_C
from visuals.q3_which_model.colours import MODEL_COLORS, logo
from visuals.shared.parts import html


def render_title():
    html('<div class="apptitle">Visual AI Text Detector</div>')


def render_answers(scan):
    # question, icon, answer, share, colour
    rows = [("Writing task", "", "—", 0, ""), ("Closest model", "", "—", 0, "")]
    if scan:
        task, model = scan.task, scan.model
        rows = [("Writing task", f'<i style="background:{RULER_C[task]}"></i>', task, scan.final5[task], RULER_C[task]),
                ("Closest model", logo(model), model, scan.final_q3[model], MODEL_COLORS[model])]
    html('<div class="answers">' + "".join(
        f'<div><span>{question}</span><b>{icon}{answer}</b><u><s style="width:{share:.0%};background:{colour}"></s></u>'
        f'<em>{f"{share:.0%}" if scan else ""}</em></div>' for question, icon, answer, share, colour in rows) + "</div>")
