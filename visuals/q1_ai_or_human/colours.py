"""Question 1 colours: blue = human, orange = AI."""

HUMAN_C, MOD_C, AI_C = "#2B68B0", "#E39A4F", "#B84A14"
LABEL_COLOR = {"human": HUMAN_C, "ai_modified": MOD_C, "ai_generated": AI_C}

# the coloured text goes from grey to a light tint to the full colour
VOTE_NEUTRAL = "#EEF0F3"
HUMAN_LIGHT, AI_LIGHT = "#C2D7EE", "#F6CDB0"
TEXT_TOP = 0.7  # stop at 70%, so the dark text stays readable
