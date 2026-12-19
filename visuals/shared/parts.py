"""Small page parts used by several folders."""

import streamlit as st

from visuals.shared.colours import readable


def html(code):
    st.markdown(code, unsafe_allow_html=True)


def empty_box(message):
    html(f'<div class="empty">{message}</div>')


def show_chart(fig, key, select=False):
    """Draw a chart without zoom, because dragging is used to select. select=True reruns the page with the
    selected points."""
    fig.update_layout(dragmode="select" if select else False)
    fig.update_xaxes(fixedrange=True).update_yaxes(fixedrange=True)
    st.plotly_chart(fig, key=key, width="stretch", height="stretch", theme=None, config={"displayModeBar": False},
                    on_select="rerun" if select else "ignore", selection_mode="box")


def answer_html(name, share, colour, icon=""):
    """The answer in large letters and its share."""
    colour = readable(colour)
    return (f'<div class="answer" style="color:{colour}">{icon}{name}'
            f'<i style="background:{colour};color:white">{share:.0%}</i></div>')


def legend_html(rows):
    """The legend above a chart. rows = (name, colour, share, icon); without an icon it shows the colour."""
    items = ""
    for name, colour, share, icon in rows:
        icon = icon or f"<i style=background:{colour}></i>"
        items += f'<span style="color:{readable(colour)}">{icon}{name}<b>{share:.0%}</b></span>'
    return f'<div class="legend">{items}</div>'


def run_script(path, key, setup=""):
    """Run a .js file. Streamlit only allows scripts in an iframe, so it sits in an invisible one."""
    with st.container(key=f"js_{key}"):
        st.iframe(f"<script>\n{setup}\n{path.read_text(encoding='utf-8')}</script>", height=1, tab_index=-1)
