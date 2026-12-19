"""Wrong answers per source (bars) and per year (lines)."""

from plotly.subplots import make_subplots

from calculations.accuracy import SOURCES
from visuals.shared.colours import CARD, FONT, GRID, HOVER, INK

CONFERENCES = {"ICLR": ("#1B7F79", "circle"), "NeurIPS": ("#7A4FA3", "diamond")}
OTHER = "#8A929B"
HOVER_TEXT = "<b>%{customdata}</b><br>%{text}<extra></extra>"


def explore_figure(by_source, by_year, source):
    """The two tables come from `mistakes`. customdata tells us which texts a selected point stands for."""
    fig = make_subplots(rows=2, cols=1, row_heights=[0.45, 0.55], vertical_spacing=0.2)

    # top: one bar per source; the sources that are not chosen fade
    by_source = by_source.set_index("source").reindex(SOURCES).dropna().reset_index()
    share = by_source["wrong"] / by_source["texts"]
    fig.add_bar(x=by_source["source"], y=share, customdata=by_source["source"], text=_notes(by_source),
                textposition="none", showlegend=False, hovertemplate=HOVER_TEXT, width=0.6, row=1, col=1,
                marker=dict(color=[CONFERENCES.get(s, (OTHER,))[0] for s in by_source["source"]],
                            opacity=[1 if source in ("", s) else 0.25 for s in by_source["source"]]))
    for name, y in zip(by_source["source"], share):
        fig.add_annotation(x=name, y=y, text=f"{y:.1%}", showarrow=False, yanchor="bottom",
                           font=dict(size=12, color=INK), row=1, col=1)

    # bottom: one line per conference
    for name, (color, symbol) in CONFERENCES.items():
        d = by_year[by_year["source"] == name]
        fig.add_scatter(x=d["year"].astype(int), y=d["wrong"] / d["texts"], name=name, mode="lines+markers",
                        customdata=name + " " + d["year"], text=_notes(d), hovertemplate=HOVER_TEXT,
                        line=dict(color=color, width=2), marker=dict(size=10, symbol=symbol), row=2, col=1)

    fig.update_traces(unselected_marker_opacity=0.25)
    fig.update_layout(margin=dict(l=44, r=12, t=18, b=24), paper_bgcolor=CARD, plot_bgcolor=CARD, font=FONT,
                      hoverlabel=HOVER, hovermode="closest", selectdirection="h",
                      legend=dict(orientation="h", x=1, xanchor="right", y=0.5, yanchor="middle", font_size=12),
                      newselection_line=dict(color=INK, width=1.5, dash="dot"))
    fig.update_yaxes(tickformat="~%", rangemode="tozero", gridcolor=GRID, nticks=4, title_text="wrong",
                     title_font_size=12, title_standoff=2)
    fig.update_yaxes(range=[0, max(share.max() * 1.3, 0.01)], row=1, col=1)
    fig.update_xaxes(showgrid=False, tickangle=0)
    fig.update_xaxes(range=[2015.6, 2022.4], dtick=1, row=2, col=1)
    return fig


def _notes(table):
    """The hover texts."""
    return [f"{wrong:,} of {texts:,} texts wrong ({wrong / texts:.1%})"
            for wrong, texts in zip(table["wrong"], table["texts"])]
