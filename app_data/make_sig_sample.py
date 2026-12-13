"""Build app_data/sig_sample.parquet: a small, balanced set of SIG test texts for the app's "Random SIG text" button.

SIG is held out from training, so every text here is new to all detectors.
Run from the repo root (needs DATA/ and SPARSE_REPRESENTATION/):  python app_data/make_sig_sample.py
"""

import pandas as pd

PER_MODEL_TASK = 12   # AI: 5 models x 3 tasks x 12 = 180 texts
N_HUMAN = 60
SEED = 42

meta = pd.read_parquet("SPARSE_REPRESENTATION/meta_tfidf.parquet")
for c in meta.columns:
    meta[c] = meta[c].astype(object)
sig = meta[meta["part"] == "SIG"]
text = pd.read_parquet("DATA/package_all_feature_removed/extra_testset_SIG_feature_cleaned.parquet",
                       columns=["id", "text"])
text["id"] = text["id"].astype(object)

ai = sig[sig["label"] != "human"].groupby(["model", "task5"]).sample(PER_MODEL_TASK, random_state=SEED)
human = sig[sig["label"] == "human"].sample(N_HUMAN, random_state=SEED)
out = (pd.concat([ai, human])[["id", "is_ai", "task5", "model"]]
       .rename(columns={"is_ai": "label", "task5": "task"}).merge(text, on="id"))
out["model"] = out["model"].where(out["label"] != "human", None)
out = out.sample(frac=1, random_state=SEED).reset_index(drop=True)
out.to_parquet("app_data/sig_sample.parquet", index=False)
print(len(out), "rows")
print(out.groupby(["label", "task"]).size().to_string())
