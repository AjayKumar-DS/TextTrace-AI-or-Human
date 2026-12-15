"""How the panels fill one screen: heights, and the chart settings every plotly chart shares."""

from visuals.shared.colours import PAGE

Q3_H, V_H, CONF_H = 232, 300, 200  # px heights of the Question 3 charts, the verdict chart and the confusion matrix
# three rows that fill the screen: prediction + word cloud, text + verdict, then the Question 2 and 3 answers
R1, R2 = "clamp(10rem, 22vh, 12.5rem)", "clamp(12rem, 33vh, 19rem)"
R3 = f"calc(100vh - {R1} - {R2} - 5rem)"
PLOT = dict(width="stretch", height="stretch", theme=None, config={"displayModeBar": False})


def compact(fig, height):
    """Fit a chart to its spot on the page: page background, tight margins, smaller labels."""
    fig.update_layout(height=height, paper_bgcolor=PAGE, plot_bgcolor=PAGE, font_size=11,
                      margin=dict(l=8, r=8, t=8, b=8))
    return fig
