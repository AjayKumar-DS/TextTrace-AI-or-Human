"""Build the files behind the app's corpus views (overview + Question 1 across the dataset).

Runs the TF-IDF detector once over every held-out test text (B-test + SIG, never used in training) and saves
app_data/corpus_predictions.parquet: one row per text with its metadata, the detector's AI score and its answers to
Question 2 (writing task: best of the four AI tasks) and Question 3 (model: the 6-class model), for the confusion
matrices.

Run from the repo root (needs DATA/ and SPARSE_REPRESENTATION/):  python -m app_data.make_corpus_views
"""

import numpy as np
import pandas as pd

from src.ml.classifier import TextClassifier

N_BINS = 20            # AI-score bins of width 0.05; the app's brushing works at this resolution
BATCH = 4000

clf = TextClassifier()
meta = pd.read_parquet("SPARSE_REPRESENTATION/meta_tfidf.parquet")
for c in meta.columns:
    meta[c] = meta[c].astype(object)
test = meta[meta["part"].isin(["B-test", "SIG"])].reset_index(drop=True)

texts = pd.concat(
    pd.read_parquet(f"DATA/package_all_feature_removed/{f}", columns=["id", "text"])
    for f in ["train_B_feature_cleaned.parquet", "extra_testset_SIG_feature_cleaned.parquet"]
)
texts["id"] = texts["id"].astype(object)
test = test.merge(texts, on="id", how="left")
assert test["text"].notna().all(), "some test texts are missing from DATA/"

model = clf.model_5class
h = list(model.classes_).index("human")
tasks = np.array([c != "human" for c in model.classes_])
p_human, is_ai, pred_task, pred_model = [], [], [], []
for start in range(0, len(test), BATCH):
    cut = [clf.preprocess(t) for t in test["text"].iloc[start : start + BATCH]]  # first 150 words, as in the app
    X = clf.vectorizer.transform(cut)
    proba = model.predict_proba(X)
    p_human.append(proba[:, h])
    is_ai.append(proba.argmax(axis=1) != h)  # same rule as the evaluation and the scanner
    pred_task.append(model.classes_[tasks][proba[:, tasks].argmax(axis=1)])  # best of the four AI tasks, as in Q2
    pred_model.append(clf.model_6class.predict(X))
    print(f"{min(start + BATCH, len(test))}/{len(test)}", flush=True)

test["p_ai"] = 1 - np.concatenate(p_human)
test["pred_ai"] = np.concatenate(is_ai)
test["pred_task"] = np.concatenate(pred_task)
test["pred_model"] = np.concatenate(pred_model)
test["bin"] = np.minimum((test["p_ai"] * N_BINS).astype(int), N_BINS - 1)
test["model"] = test["model"].fillna("")

cols = ["id", "source", "dataset", "label", "model", "task5", "part", "p_ai", "pred_ai", "pred_task", "pred_model", "bin"]
test[cols].rename(columns={"task5": "task"}).to_parquet("app_data/corpus_predictions.parquet", index=False)

print(len(test), "texts")
print("agreement of 'AI score >= 0.5' with the model's own rule:", f"{((test.p_ai >= .5) == test.pred_ai).mean():.4f}")
print(test.groupby("label")["pred_ai"].mean().rename("share flagged as AI").to_string())
