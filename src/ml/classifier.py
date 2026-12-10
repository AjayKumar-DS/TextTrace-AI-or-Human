"""
Reusable classifier module for all three questions.

Usage as module:
    from src.ml.classifier import TextClassifier
    clf = TextClassifier()
    result = clf.predict("Your text here")
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np


class TextClassifier:
    """Classify text on three questions using trained baseline models."""
    
    def __init__(self, 
                 sparse_dir: str = "SPARSE_REPRESENTATION",
                 models_dir: str = "MODELS"):
        """
        Initialize classifier and load models.
        
        Args:
            sparse_dir: Path to SPARSE_REPRESENTATION folder
            models_dir: Path to MODELS folder
        """
        self.sparse_dir = Path(sparse_dir)
        self.models_dir = Path(models_dir)
        
        tfidf_path = self.sparse_dir / "tfidf_clean.joblib"
        model_5class_path = self.models_dir / "lr_baseline_5class_clean.joblib"
        model_6class_path = self.models_dir / "lr_baseline_q3_6class_clean.joblib"
        
        for path in [tfidf_path, model_5class_path, model_6class_path]:
            if not path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
        
        self.vectorizer = joblib.load(tfidf_path)
        self.model_5class = joblib.load(model_5class_path)
        self.model_6class = joblib.load(model_6class_path)
    
    def preprocess(self, text: str, n_words: int = 150) -> str:
        """Cut text to first n_words."""
        return " ".join(text.split()[:n_words])
    
    def predict(self, text: str) -> dict:
        """
        Predict all three questions.
        
        Args:
            text: Input text to classify
            
        Returns:
            dict with keys:
            - q1_answer: 'human' or 'ai'
            - q1_confidence: float in [0, 1]
            - q2_answer: task name or None
            - q2_confidence: float or None
            - q3_answer: LLM model name or None
            - q3_confidence: float or None
            - text: input text (first 100 chars)
        """
        text_clean = self.preprocess(text)
        X = self.vectorizer.transform([text_clean]).tocsr()
        
        # Q1 & Q2: 5-class model
        pred_5class = self.model_5class.predict(X)[0]
        proba_5class = self.model_5class.predict_proba(X)[0]
        
        q1_answer = "human" if pred_5class == "human" else "ai"
        q1_confidence = float(np.max(proba_5class))
        
        q2_answer = None
        q2_confidence = None
        if q1_answer == "ai":
            q2_answer = pred_5class
            q2_confidence = float(np.max(proba_5class))
        
        # Q3: 6-class model (AI only)
        q3_answer = None
        q3_confidence = None
        if q1_answer == "ai":
            pred_6class = self.model_6class.predict(X)[0]
            proba_6class = self.model_6class.predict_proba(X)[0]
            q3_answer = pred_6class
            q3_confidence = float(np.max(proba_6class))
        
        return {
            "text": text[:100] + "..." if len(text) > 100 else text,
            "q1_answer": q1_answer,
            "q1_confidence": q1_confidence,
            "q2_answer": q2_answer,
            "q2_confidence": q2_confidence,
            "q3_answer": q3_answer,
            "q3_confidence": q3_confidence,
        }
    
    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Predict for multiple texts."""
        return [self.predict(text) for text in texts]


if __name__ == "__main__":
    # Quick test
    clf = TextClassifier()
    result = clf.predict("Machine learning is a subset of artificial intelligence.")
    print(result)
