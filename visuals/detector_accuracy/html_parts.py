"""The numbers above the confusion matrix."""


def stat_chip(value, label, sub, dark=False):
    """A big number with a label and a bar; `sub` is the hover text."""
    return (f'<div class="cchip{" dark" if dark else ""}" title="{sub}"><b>{value:.0%}</b><span>{label}</span>'
            f'<i><em style="width:{100 * value:.1f}%"></em></i></div>')
