"""Everything the screen shows, one folder per part:

shared/             colours, screen layout, helpers, the reading-stream chart and the base page style
q1_ai_or_human/     Question 1: human or AI?
q2_writing_task/    Question 2: which writing task?
q3_which_model/     Question 3: which AI model?
detector_accuracy/  how often the detector is right (confusion matrix)
input_box/          the input box and its buttons
hover_links/        hovering one view highlights the matching word in the text
icons/              the six model logos

Every question folder has the same files:
colours.py        the question's colours       *_chart.py   plotly figures
html_parts.py     HTML and SVG snippets        panels.py    the Streamlit code that draws it on the page
style.css         its CSS
"""
