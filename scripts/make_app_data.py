"""Build the two small data files the app reads, from the raw data and the trained TF-IDF detector.

- data/app_inputs/sig_sample.parquet: 240 SIG test texts (never used in training) for the "Random SIG text" button,
  balanced: 5 models x 3 tasks x 12 AI texts + 60 human texts.
- data/app_inputs/corpus_predictions.parquet: the detector's answers for all 59,039 held-out test texts (B-test + SIG), for
  the confusion matrix: AI score (Q1), writing task (Q2, best of the four AI tasks) and model (Q3).

Run from the repo root (needs data/raw/ and data/tfidf_features/):  python -m scripts.make_app_data
"""

import numpy as np
import pandas as pd

from models.classifier import TextClassifier

RAW = "data/raw/package_all_feature_removed/"
PER_MODEL_TASK, N_HUMAN, SEED = 12, 60, 42
BATCH = 4000

meta = pd.read_parquet("data/tfidf_features/meta_tfidf.parquet").astype(object)
texts = pd.concat(pd.read_parquet(RAW + f, columns=["id", "text"]).astype({"id": object})
                  for f in ["train_B_feature_cleaned.parquet", "extra_testset_SIG_feature_cleaned.parquet"])

# 1. balanced SIG sample
sig = meta[meta["part"] == "SIG"]
ai = sig[sig["label"] != "human"].groupby(["model", "task5"]).sample(PER_MODEL_TASK, random_state=SEED)
human = sig[sig["label"] == "human"].sample(N_HUMAN, random_state=SEED)
sample = (pd.concat([ai, human])[["id", "is_ai", "task5", "model"]]
          .rename(columns={"is_ai": "label", "task5": "task"}).merge(texts, on="id"))
sample["model"] = sample["model"].where(sample["label"] != "human", None)
sample.sample(frac=1, random_state=SEED).reset_index(drop=True).to_parquet("data/app_inputs/sig_sample.parquet", index=False)

# 2. the detector's answers for every held-out test text (first 150 words, as in the app)
clf = TextClassifier()
test = meta[meta["part"].isin(["B-test", "SIG"])].reset_index(drop=True).merge(texts, on="id", how="left")
assert test["text"].notna().all(), "some test texts are missing from data/raw/"
model = clf.model_5class
h = list(model.classes_).index("human")
is_task = np.array([c != "human" for c in model.classes_])
p_human, pred_task, pred_model = [], [], []
for start in range(0, len(test), BATCH):
    X = clf.vectorizer.transform([clf.preprocess(t) for t in test["text"].iloc[start : start + BATCH]])
    proba = model.predict_proba(X)
    p_human.append(proba[:, h])
    pred_task.append(model.classes_[is_task][proba[:, is_task].argmax(axis=1)])  # best of the four AI tasks (Q2)
    pred_model.append(clf.model_6class.predict(X))
test["p_ai"] = 1 - np.concatenate(p_human)
test["pred_task"] = np.concatenate(pred_task)
test["pred_model"] = np.concatenate(pred_model)
test["model"] = test["model"].fillna("")
cols = ["id", "source", "part", "label", "task5", "model", "p_ai", "pred_task", "pred_model"]
test[cols].rename(columns={"task5": "task"}).to_parquet("data/app_inputs/corpus_predictions.parquet", index=False)
print(len(sample), "SIG sample texts,", len(test), "test texts")
