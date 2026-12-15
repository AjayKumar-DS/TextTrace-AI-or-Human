"""Question 3 HTML: model logos, the answer header and the legend under the charts."""

from visuals.q3_which_model.colours import MODEL_COLORS, MODEL_ICONS, MODEL_ORDER
from visuals.shared.helpers import sig_chip


def logo(model, size=".95rem"):
    return f'<img class="logo" src="{MODEL_ICONS[model]}" alt="{model}" style="width:{size};height:{size}">'


def answer_header(model, final_q3, final_human, is_ai, truth):
    """The closest model with its share, a note when the text looks human, and the true SIG label if known."""
    chip = ""
    if truth:
        real = truth["model"] or "human-written"
        chip = sig_chip(f'SIG label: {logo(real) if real in MODEL_ICONS else ""}<b>{real}</b>', real == model)
    note = "" if is_ai else f'<span class="q3note">looks human ({final_human:.0%}): read as "closest AI"</span>'
    return (f'<div class="q3head"><b>Which AI wrote it?</b><span class="q3ans" style="--m:{MODEL_COLORS[model]}">'
            f'{logo(model, "1.2rem")}{model}<i>{final_q3[model]:.0%}</i></span>{note}{chip}</div>')


def legend(final_q3):
    """All six models, most likely first, each with its logo and share."""
    return '<div class="q3legend">' + "".join(
        f'<span style="color:{MODEL_COLORS[m]}">{logo(m)}{m}<b>{final_q3[m]:.0%}</b></span>'
        for m in sorted(MODEL_ORDER, key=lambda m: -final_q3[m])) + "</div>"
