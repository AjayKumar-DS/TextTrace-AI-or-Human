from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42
DEFAULT_DATASETS = [
    Path("data") / "raw" / "train_A_peer_elephant.parquet",
    Path("data") / "raw" / "train_B_peer_elephant_dig.parquet",
]
DEFAULT_MODEL_PATH = Path("artifacts") / "models" / "tfidf_logreg_pipeline.joblib"


def load_and_validate_data(file_paths: list[Path]) -> pd.DataFrame:
    """Load one or more parquet files and keep only rows needed for training."""
    frames: list[pd.DataFrame] = []
    for file_path in file_paths:
        df = pd.read_parquet(file_path)
        df = df.copy()
        df["dataset_file"] = file_path.name
        frames.append(df)

    if not frames:
        raise ValueError("At least one input parquet file is required.")

    df = pd.concat(frames, ignore_index=True)
    required_cols = ["text", "label", "group_id"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    clean_df = df.dropna(subset=required_cols).copy()
    return clean_df


def group_train_val_split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create train/validation split without leaking group_id across splits."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    train_idx, val_idx = next(splitter.split(df, groups=df["group_id"]))

    train_df = df.iloc[train_idx].copy()
    val_df = df.iloc[val_idx].copy()
    return train_df, val_df


def build_features_and_labels(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[TfidfVectorizer, object, object, pd.Series, pd.Series]:
    """Build TF-IDF features for training and validation."""
    tfidf = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        stop_words="english",
    )

    x_train = tfidf.fit_transform(train_df["text"].astype(str))
    x_val = tfidf.transform(val_df["text"].astype(str))

    y_train = train_df["label"]
    y_val = val_df["label"]
    return tfidf, x_train, x_val, y_train, y_val


def train_model(x_train, y_train) -> LogisticRegression:
    """Train a simple, strong baseline classifier."""
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(x_train, y_train)
    return model


def build_pipeline() -> Pipeline:
    """Build a single pipeline for easy training + prediction."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    min_df=2,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
            ),
        ]
    )


def train_full_pipeline(df: pd.DataFrame) -> Pipeline:
    """Train pipeline on full dataset for deployment-style prediction."""
    model = build_pipeline()
    model.fit(df["text"].astype(str), df["label"])
    return model


def save_pipeline(model: Pipeline, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)


def load_pipeline(model_path: Path) -> Pipeline:
    return joblib.load(model_path)


def predict_single_text(model: Pipeline, text: str) -> tuple[object, float | None]:
    """Predict one text and return label + optional confidence."""
    pred_label = model.predict([text])[0]
    confidence = None

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0]
        classes = list(model.classes_)
        pred_index = classes.index(pred_label)
        confidence = float(proba[pred_index])

    return pred_label, confidence


def evaluate_global(y_true: pd.Series, y_pred) -> dict[str, object]:
    """Compute overall evaluation metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }


def evaluate_by_source(val_df: pd.DataFrame, y_pred) -> pd.DataFrame:
    """Compute per-source metrics when the source column exists."""
    if "source" not in val_df.columns:
        return pd.DataFrame()

    eval_df = val_df[["source", "label"]].copy()
    eval_df["prediction"] = y_pred

    rows = []
    for source in eval_df["source"].dropna().unique():
        subset = eval_df[eval_df["source"] == source]
        rows.append(
            {
                "source": source,
                "samples": len(subset),
                "accuracy": accuracy_score(subset["label"], subset["prediction"]),
                "macro_f1": f1_score(subset["label"], subset["prediction"], average="macro"),
            }
        )

    return pd.DataFrame(rows).sort_values("samples", ascending=False).reset_index(drop=True)


def print_split_summary(train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
    print(f"Training rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Overlapping groups: {len(set(train_df['group_id']) & set(val_df['group_id']))}")
    if "dataset_file" in train_df.columns and "dataset_file" in val_df.columns:
        print("\nTraining rows by dataset:")
        print(train_df["dataset_file"].value_counts())
        print("\nValidation rows by dataset:")
        print(val_df["dataset_file"].value_counts())


def save_results(
    output_dir: Path,
    by_source_df: pd.DataFrame,
    global_metrics: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "tfidf_logreg_metrics.txt"
    with metrics_path.open("w", encoding="utf-8") as f:
        f.write(f"Accuracy: {global_metrics['accuracy']:.6f}\n\n")
        f.write("Classification Report:\n")
        f.write(str(global_metrics["classification_report"]))
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(global_metrics["confusion_matrix"]))
        f.write("\n")

    if not by_source_df.empty:
        by_source_path = output_dir / "tfidf_logreg_by_source.csv"
        by_source_df.to_csv(by_source_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate a TF-IDF + Logistic Regression baseline.")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=DEFAULT_DATASETS,
        help="One or more parquet files to train from. Defaults to Dataset A and B.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts") / "metrics",
        help="Directory to save text/csv outputs.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.20,
        help="Validation split size (0 to 1).",
    )
    parser.add_argument(
        "--predict-text",
        type=str,
        default=None,
        help="Predict label for one input sentence/paragraph.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to saved pipeline model for inference.",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Save an inference-ready pipeline trained on the full input dataset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not 0 < args.val_size < 1:
        raise ValueError("--val-size must be between 0 and 1.")

    if args.predict_text:
        if args.model_path.exists():
            model = load_pipeline(args.model_path)
        else:
            print(f"Model not found at {args.model_path}. Training once on full data and saving it...")
            df_full = load_and_validate_data(args.data)
            model = train_full_pipeline(df_full)
            save_pipeline(model, args.model_path)

        pred_label, confidence = predict_single_text(model, args.predict_text)
        print("\nInput text prediction:")
        print(f"Predicted label: {pred_label}")
        if confidence is not None:
            print(f"Confidence: {confidence:.4f}")
        return

    df = load_and_validate_data(args.data)
    train_df, val_df = group_train_val_split(df, test_size=args.val_size)
    print_split_summary(train_df, val_df)

    _, x_train, x_val, y_train, y_val = build_features_and_labels(train_df, val_df)
    model = train_model(x_train, y_train)

    y_pred = model.predict(x_val)

    global_metrics = evaluate_global(y_val, y_pred)
    by_source_df = evaluate_by_source(val_df, y_pred)

    print(f"\nAccuracy: {global_metrics['accuracy']:.4f}")
    print("\nClassification Report:")
    print(global_metrics["classification_report"])
    print("Confusion Matrix:")
    print(global_metrics["confusion_matrix"])

    if not by_source_df.empty:
        print("\nPer-source metrics:")
        print(by_source_df.round(4))
    else:
        print("\nNo 'source' column found, so per-source metrics were skipped.")

    save_results(args.output_dir, by_source_df, global_metrics)
    print(f"\nSaved outputs to: {args.output_dir}")

    if args.save_model:
        model_full = train_full_pipeline(df)
        save_pipeline(model_full, args.model_path)
        print(f"Saved inference model to: {args.model_path}")


if __name__ == "__main__":
    main()
