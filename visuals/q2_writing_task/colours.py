"""Question 2 colours: each writing task takes the colour of the label it produces."""

from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C, MOD_C

TASK_COLOR = {"scratch": AI_C, "generate": "#C8733A", "rewrite": MOD_C, "polish": "#F0C792"}
RULER = ["human", "polish", "rewrite", "generate", "scratch"]  # the stops, from no AI to all AI
RULER_C = {"human": HUMAN_C, **TASK_COLOR}
RULER_NOTE = {"human": "written by a person", "polish": "AI-modified: polished", "rewrite": "AI-modified: rewritten",
              "generate": "AI-generated (MIRAGE generate task)", "scratch": "AI-generated from scratch"}
