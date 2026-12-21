"""Question 2 colours: the darker the orange, the more AI."""

from visuals.q1_ai_or_human.colours import AI_C, HUMAN_C, MOD_C

# even steps, so neighbours stay apart also for colour-blind readers
TASK_COLOR = {"scratch": AI_C, "generate": "#CE7333", "rewrite": MOD_C, "polish": "#F4BD68"}
RULER = ["human", "polish", "rewrite", "generate", "scratch"]  # the stops, from no AI to all AI
RULER_C = {"human": HUMAN_C, **TASK_COLOR}
RULER_NOTE = {"human": "written by a person", "polish": "AI-modified: polished", "rewrite": "AI-modified: rewritten",
              "generate": "AI-generated (MIRAGE generate task)", "scratch": "AI-generated from scratch"}
