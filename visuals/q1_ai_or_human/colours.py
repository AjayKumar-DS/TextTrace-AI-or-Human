"""Question 1 colours: blue = human, light orange = AI-modified, dark orange = AI-generated."""

HUMAN_C, MOD_C, AI_C = "#2F6CA8", "#E39A4F", "#A9501B"
HUMAN_AI_COLORS = {"human": HUMAN_C, "AI": AI_C}
LABEL_COLOR = {"human": HUMAN_C, "ai_modified": MOD_C, "ai_generated": AI_C}

# the colour scale of the coloured text: neutral beige -> light tint -> full blue / orange
VOTE_NEUTRAL = "#E8E1D5"
HUMAN_LIGHT, AI_LIGHT = "#BCD0E6", "#EDC4A6"
TEXT_TOP = 0.7  # highlights stop at 70% of the scale, so dark text on them stays >= 4.9:1 (WCAG AA)
