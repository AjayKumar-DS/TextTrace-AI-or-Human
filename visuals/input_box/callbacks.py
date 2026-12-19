"""What the buttons do. They change the page state: input_text, scanned and truth."""

import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def load_sig_sample():
    """240 test texts that were not used in training."""
    return pd.read_parquet("data/app_inputs/sig_sample.parquet")


def known_truth(text):
    """The true labels of a Random SIG text. None for your own text."""
    truth = st.session_state.get("truth")
    return truth if truth and truth["text"] == text else None


def pick_random_sig():
    """Pick a random text, scan it and remember its true labels."""
    row = load_sig_sample().sample(1).iloc[0]
    st.session_state["input_text"] = st.session_state["scanned"] = row["text"]
    st.session_state["truth"] = dict(text=row["text"], label=row["label"], task=row["task"], model=row["model"])


def scan_text():
    text = st.session_state.get("input_text", "")
    st.session_state["empty_scan"] = not text.strip()
    if text.strip():
        st.session_state["scanned"] = text


def new_text():
    for k in ("scanned", "truth"):
        st.session_state.pop(k, None)
    st.session_state["input_text"] = ""


def edit_text():
    st.session_state["input_text"] = st.session_state.pop("scanned", "")
    st.session_state.pop("truth", None)
