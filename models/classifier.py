"""Loads the trained detector: TF-IDF and two logistic regressions."""

from pathlib import Path

import joblib


class TextClassifier:
    """model_5class: human or one of four writing tasks. model_6class: which AI model."""

    def __init__(self, sparse_dir: str = "data/tfidf_features", models_dir: str = "models"):
        paths = [Path(sparse_dir) / "tfidf_clean.joblib",
                 Path(models_dir) / "lr_baseline_5class_clean.joblib",
                 Path(models_dir) / "lr_baseline_q3_6class_clean.joblib"]
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
        self.vectorizer, self.model_5class, self.model_6class = (joblib.load(p) for p in paths)

    def preprocess(self, text: str, n_words: int = 150) -> str:
        """Keep the first n_words."""
        return " ".join(text.split()[:n_words])
