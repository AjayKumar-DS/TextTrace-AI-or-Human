"""Draws the toolbar and the open windows."""

from pathlib import Path

import streamlit as st

from visuals.shared.parts import empty_box, html, run_script
from visuals.windows.html_parts import title_bar
from visuals.windows.views import OPEN_AT_START, VIEWS


def render(scan, truth):
    windows = st.session_state.setdefault("windows", list(OPEN_AT_START))
    hidden = [name for name, view in VIEWS.items() if view.ai_only and scan and not scan.is_ai]
    shown = [name for name in windows if name not in hidden]
    _render_toolbar(shown, hidden)
    with st.container(key="canvas"):
        for name in VIEWS:  # closed ones keep an empty slot, so the others are not redrawn
            with st.container(key=f"slot_{name}"):
                if name in shown:
                    _render_window(name, scan, truth)
        if not shown:
            html('<div class="no-windows">Open a view with the buttons above.<br>'
                 "Drag a window by its title bar, resize it from any edge.</div>")
    run_script(Path(__file__).parent / "windows.js", "windows", f'const HIDDEN = "{" ".join(hidden)}";')


def _render_toolbar(shown, hidden):
    with st.container(horizontal=True, key="toolbar"):
        for name, view in VIEWS.items():
            st.button(view.short, icon=view.icon, key=f"open_{name}", on_click=_toggle, args=(name,),
                      type="primary" if name in shown else "secondary", disabled=name in hidden,
                      help="Only for AI texts: this text reads as human" if name in hidden else view.title)
        st.button("Open all", icon=":material/grid_view:", key="show_all", help="Open all windows",
                  on_click=_open_only, args=(VIEWS,))
        st.button("Close all", icon=":material/close:", key="hide_all", help="Close all windows",
                  on_click=_open_only, args=((),))
        st.button("Tidy up", icon=":material/dashboard:", key="tidy",  # windows.js does the work
                  help="Put the windows back in a grid")


def _render_window(name, scan, truth):
    view = VIEWS[name]
    with st.container(key=f"window_{name}"):
        with st.container(horizontal=True, key=f"bar_{name}"):
            html(title_bar(name, view.title))
            st.button("", icon=":material/close:", key=f"close_{name}", on_click=_toggle, args=(name,), help="Close")
        with st.container(key=f"view_{name}"):
            # these two are about the test texts, so they also work without a scan
            if name == "accuracy":
                view.draw(scan, truth)
            elif name == "explore":
                view.draw()
            elif scan:
                view.draw(scan)
            else:
                empty_box(view.empty)


def _toggle(name):
    windows = st.session_state["windows"]
    windows.remove(name) if name in windows else windows.append(name)


def _open_only(names):
    st.session_state["windows"] = list(names)
