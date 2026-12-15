"""HTML above the confusion matrix."""


def stat_chip(value, label, sub, dark=False):
    """Big number, short label, a bar filled to the value, and the detail on hover."""
    return (f'<div class="cchip{" dark" if dark else ""}" title="{sub}"><b>{value:.0%}</b><span>{label}</span>'
            f'<i><em style="width:{100 * value:.1f}%"></em></i></div>')
