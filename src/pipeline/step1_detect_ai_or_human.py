"""Step 1: classify an input text as AI or Human with a confidence score."""
from __future__ import annotations

from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "tfidf_logreg_pipeline.joblib"


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train it first: python src/ml/train.py --save-model"
        )
    return joblib.load(model_path)


def detect_ai_or_human(text: str, model=None) -> tuple[object, float]:
    """Return (predicted_label, confidence) for one text."""
    model = model or load_model()
    label = model.predict([text])[0]
    proba = model.predict_proba([text])[0]
    confidence = float(proba[list(model.classes_).index(label)])
    return label, confidence
