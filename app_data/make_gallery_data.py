"""Build the files behind the app's gallery of extra views for Questions 2 and 3.

Uses the held-out test texts (B-test + SIG, never used in training) and the TF-IDF detector, like make_corpus_views.

- app_data/gallery_probs.parquet: one row per AI test text with its true task / model and every class probability of
  the 5-class model (p5_*: human + four tasks) and the 6-class model (p6_*: the six LLMs).
- app_data/gallery_style.parquet: simple writing-style measurements for a fixed random sample of test texts per
  model (and human), measured on the full cleaned text.

Run from the repo root (needs DATA/ and SPARSE_REPRESENTATION/):  python -m app_data.make_gallery_data
"""

import re

import numpy as np
import pandas as pd

from src.ml.classifier import TextClassifier

BATCH = 4000
PER_GROUP = 400  # texts per model (and human) in the style sample
WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
FIRST_PERSON = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"}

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
test["model"] = test["model"].fillna("")

# --- class probabilities for every AI test text ---------------------------------------------------------------------
ai = test[test["label"] != "human"].reset_index(drop=True)
p5, p6 = [], []
for start in range(0, len(ai), BATCH):
    X = clf.vectorizer.transform([clf.preprocess(t) for t in ai["text"].iloc[start : start + BATCH]])
    p5.append(clf.model_5class.predict_proba(X))
    p6.append(clf.model_6class.predict_proba(X))
    print(f"probabilities {min(start + BATCH, len(ai))}/{len(ai)}", flush=True)
probs = ai[["id", "source", "part", "label", "task5", "model"]].rename(columns={"task5": "task"})
probs[[f"p5_{c}" for c in clf.model_5class.classes_]] = np.vstack(p5)
probs[[f"p6_{c}" for c in clf.model_6class.classes_]] = np.vstack(p6)
probs.to_parquet("app_data/gallery_probs.parquet", index=False)


# --- writing style per text -----------------------------------------------------------------------------------------
def style(text):
    words = WORD.findall(text.casefold())
    n = max(len(words), 1)
    sentences = [s for s in re.split(r"[!?]+|(?<!\d)\.+|\.+(?!\d)|\n", text) if WORD.search(s)]
    head = words[:150]
    return dict(
        words=len(words),
        sentence_len=n / max(len(sentences), 1),
        word_len=float(np.mean([len(w) for w in words])) if words else 0.0,
        richness=len(set(head)) / max(len(head), 1),  # unique share of the first 150 words: fair across lengths
        commas=100 * text.count(",") / n,
        dashes=100 * len(re.findall(r"[—–]| - ", text)) / n,
        colons=100 * len(re.findall(r"[:;]", text)) / n,
        first_person=100 * sum(w in FIRST_PERSON for w in words) / n,
        paragraphs=len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]),
    )


test["group"] = np.where(test["label"] == "human", "human", test["model"])
sample = pd.concat(
    g.sample(min(PER_GROUP, len(g)), random_state=7) for _, g in test.groupby("group", sort=True)
)
rows = pd.DataFrame([style(t) for t in sample["text"]], index=sample.index)
out = pd.concat([sample[["id", "group", "label", "task5", "source", "part"]].rename(columns={"task5": "task"}),
                 rows], axis=1)
out.to_parquet("app_data/gallery_style.parquet", index=False)
print(len(probs), "AI texts with probabilities;", len(out), "texts in the style sample")
print(out.groupby("group")[["sentence_len", "word_len", "richness", "dashes", "first_person"]].mean().round(2))
