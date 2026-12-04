"""Streamlit UI. Run with: streamlit run app/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.pipeline.step1_detect_ai_or_human import detect_ai_or_human
from src.viz.charts import confidence_gauge

st.title("AI vs Human Text Detector")

text = st.text_area("Paste text to analyse", height=200)

if st.button("Analyse") and text.strip():
    label, confidence = detect_ai_or_human(text)
    st.subheader(f"Prediction: {label}")
    st.plotly_chart(confidence_gauge(confidence), use_container_width=True)
