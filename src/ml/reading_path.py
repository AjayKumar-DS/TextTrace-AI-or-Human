"""
Q3 reading path: how the "which AI wrote this?" answer changes while a text is read, word by word.

Every detector returns the same thing (a ReadingPath), so the app can switch between them and draw
the same figures:

- NNProbeQ3: frozen SmolLM2-360M, layer 22 averaged over tokens, then StandardScaler + LR
  (MODELS/probe_q3_smollm2_360m_layer22.joblib). The decoder only looks left, so the answer after
  word i is exactly the answer for the text cut after word i. One forward pass gives every step.
- tfidf_reading_path: the TF-IDF Q3 LR already loaded by TextClassifier, run again on every word prefix.

Usage:
    from src.ml.reading_path import NNProbeQ3, tfidf_reading_path
    path = NNProbeQ3().reading_path("Your text here")
    path.proba[-1]   # final 6 probabilities, same order as path.classes
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

N_WORDS = 150  # same cut as TextClassifier.preprocess and the training data


@dataclass
class ReadingPath:
    detector: str
    classes: list[str]  # the 6 AI models, in the column order of proba
    words: list[
        str
    ]  # the words that were read (first 150, fewer if the decoder hit its token limit)
    proba: np.ndarray  # (len(words), 6): answer after reading words[0..i]


def cut_words(text: str, n_words: int = N_WORDS) -> list[str]:
    return text.split()[:n_words]


class NNProbeQ3:
    """Frozen SmolLM2-360M + the layer-22 Q3 probe saved in MODELS/."""

    def __init__(
        self, models_dir: str = "MODELS", name: str = "probe_q3_smollm2_360m_layer22"
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.cfg = json.loads((Path(models_dir) / f"{name}.json").read_text())
        probe = joblib.load(Path(models_dir) / f"{name}.joblib")
        self.scaler, self.lr = probe[0], probe[-1]
        self.tok = AutoTokenizer.from_pretrained(self.cfg["decoder"])
        # float32 on CPU: same numbers as the float16 extraction (checked: cosine 1.0000), runs anywhere
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg["decoder"], dtype=torch.float32
        ).eval()

    def reading_path(self, text: str) -> ReadingPath:
        words = cut_words(text, self.cfg["n_words"])
        joined = " ".join(words)
        enc = self.tok(
            [joined],
            return_tensors="pt",
            truncation=True,
            max_length=self.cfg["max_tokens"],
            return_offsets_mapping=True,
        )
        token_ends = np.array([b for _, b in enc.pop("offset_mapping")[0].tolist()])
        with self.torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
        hidden = (
            out.hidden_states[self.cfg["layer"]][0].float().numpy()
        )  # (tokens, 960)

        # answer after each token = probe on the average of the tokens so far
        prefix_mean = np.cumsum(hidden, 0) / np.arange(1, len(hidden) + 1)[:, None]
        token_proba = self.lr.predict_proba(self.scaler.transform(prefix_mean))

        # keep one step per word: the last token that ends inside that word
        word_ends = np.cumsum([len(w) + 1 for w in words]) - 1  # char end of each word
        last_token = np.searchsorted(token_ends, word_ends, side="right") - 1
        read = (last_token >= 0) & (word_ends <= token_ends[-1])  # words fully read
        return ReadingPath(
            detector="NN probe · SmolLM2 layer 22",
            classes=[str(c) for c in self.lr.classes_],
            words=[w for w, r in zip(words, read) if r],
            proba=token_proba[last_token[read]],
        )


def tfidf_reading_path(classifier, text: str) -> ReadingPath:
    """Run the TextClassifier's TF-IDF Q3 model on every word prefix (does not change the classifier)."""
    words = cut_words(text)
    prefixes = [" ".join(words[: i + 1]) for i in range(len(words))]
    X = classifier.vectorizer.transform(prefixes).tocsr()
    model = classifier.model_6class
    return ReadingPath(
        detector="TF-IDF LR",
        classes=[str(c) for c in model.classes_],
        words=words,
        proba=model.predict_proba(X),
    )


def turning_points(path: ReadingPath) -> list[tuple[int, str]]:
    """(word index, model) every time the leading model changes, starting with word 0."""
    lead = path.proba.argmax(1)
    return [
        (i, path.classes[lead[i]])
        for i in range(len(lead))
        if i == 0 or lead[i] != lead[i - 1]
    ]


def fragment(words: list[str], i: int, n: int = 12) -> str:
    """The last n words read up to word i, for hover labels."""
    shown = " ".join(words[max(0, i + 1 - n) : i + 1])
    return ("… " if i + 1 > n else "") + re.sub(r"[<>]", "", shown)
