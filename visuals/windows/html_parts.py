"""The title bar of a window and its ⓘ box. windows.js makes the buttons work."""

from visuals.windows.descriptions import DESCRIPTIONS, MODEL

INFO = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.6v.1"/></svg>'
GROW = '<svg class="grow" viewBox="0 0 24 24"><path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5"/></svg>'
SHRINK = '<svg class="shrink" viewBox="0 0 24 24"><path d="M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5"/></svg>'


def title_bar(name, title):
    text = DESCRIPTIONS[name]
    steps = "".join(f"<li>{step}</li>" for step in text["calc"])
    return (f'<div class="wbar"><span>{title}</span>'
            f'<button class="wbtn info-btn" title="How this view is made">{INFO}</button>'
            f'<button class="wbtn full-btn" title="Full screen (double-click the title bar)">{GROW}{SHRINK}</button></div>'
            f'<div class="winfo"><button class="wbtn info-close" title="Close">×</button><b class="wh1">{title}</b>'
            f'<div class="wh2">What you see</div><p>{text["about"]}</p>'
            f'<div class="wh2">How it is calculated</div><ol>{steps}</ol>'
            f'<div class="wh2">Try it</div><p>{text["tip"]}</p><p class="wmodel">{MODEL}</p></div>')
