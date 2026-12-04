from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import joblib


DEFAULT_MODEL_PATH = Path("artifacts") / "models" / "tfidf_logreg_pipeline.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast text prediction using a pre-trained TF-IDF + Logistic Regression model."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to a saved model pipeline (.joblib).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single sentence/paragraph to classify.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive mode to classify multiple inputs quickly.",
    )
    return parser.parse_args()


def predict_once(model, text: str) -> None:
    pred_label = model.predict([text])[0]

    print("\nPrediction")
    print(f"Label: {pred_label}")

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0]
        classes = list(model.classes_)
        pred_index = classes.index(pred_label)
        confidence = float(proba[pred_index])
        print(f"Confidence: {confidence:.4f}")


def run_interactive(model) -> None:
    print("Interactive mode is on.")
    print("Type your sentence/paragraph and press Enter.")
    print("Type 'exit' to quit.\n")

    while True:
        user_text = input("> ").strip()
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("Exiting interactive mode.")
            break

        predict_once(model, user_text)


def main() -> None:
    args = parse_args()

    if not args.model_path.exists():
        print(f"Model not found at {args.model_path}. Training once to create it...")
        subprocess.run(
            [
                sys.executable,
                "src/ml/train.py",
                "--save-model",
            ],
            check=True,
        )

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model creation failed. Expected file not found: {args.model_path}")

    model = joblib.load(args.model_path)

    if args.text is not None:
        predict_once(model, args.text)
        return

    # Keep usage simple: if no text is passed, start interactive mode by default.
    run_interactive(model)


if __name__ == "__main__":
    main()
