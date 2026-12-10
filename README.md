# AI vs Human Text Detection

Combined project for Applied Machine Learning and Visualization.

Flow: Input text -> Q1 (AI or human?) -> Q2 (which writing task?) / Q3 (which LLM?) -> Streamlit app.

## Structure

| Folder                       | Purpose                                              |
| ---------------------------- | ---------------------------------------------------- |
| `data/raw`, `data/processed` | Original and cleaned datasets                        |
| `notebooks/`                 | Experiments only                                     |
| `src/ml/`                    | Model training (`train.py`) and the classifier used by the app (`classifier.py`) |
| `app.py`                     | Streamlit app (see [App](#app) below)                |
| `artifacts/`                 | Models, metrics, predictions, figures (outputs only) |

> The `data/raw`, `data/processed` rows above come from the original template. The experiment data now lives in `DATA/` (see below).

## Data and features

`DATA/` is not in git. Download it from Google Drive.

```text
DATA/                                   # not in git — download from Google Drive
├── initial_cleaned_saperated_data/     # per-source cleaned files (empty; cleaning will not be re-run)
├── package_all_feature_include/        # raw: structure only, no text cleaning
│   ├── train_B_peer_elephant_dig.parquet          [431M] 340,643 rows — training pool
│   └── extra_testset_SIG.parquet                  [ 32M]  49,911 rows — held-out test set
├── package_all_feature_removed/        # clean: all 7 text-cleaning steps
│   ├── train_B_feature_cleaned.parquet
│   └── extra_testset_SIG_feature_cleaned.parquet
└── package_with_markdown/              # with_markdown: steps 4–5 skipped (markdown kept)
    ├── train_B_with_markdown_feature_cleaned.parquet
    └── extra_testset_SIG_with_markdown_feature_cleaned.parquet
SPARSE_REPRESENTATION/
├── meta_tfidf.parquet                  # split: one row per text, part = train / B-val / B-test / SIG
├── tfidf_raw.joblib                    # TF-IDF fitted on train only (word 1–2 + char_wb 3–5, 400k features)
├── tfidf_clean.joblib
├── tfidf_with_markdown.joblib
└── config.json                         # which 2 text files belong to each version, n_words = 150
```

- The split is grouped by `group_id` (70 / 15 / 15), so texts about the same paper, question or original text never appear in two parts.
- The six parquet files have exactly the same `id`s in the same row order.
- The parquet files hold 340,643 + 49,911 rows. Only 6 models (`gpt_4o, claude, gemini, qwen, llama, deepseek`) plus all human texts are kept, so `meta_tfidf.parquet` has 293,316 rows.
- Raw source data (PEER / ELEPHANT / MIRAGE) is not included. The notebooks in `notebooks/01_initial_data_cleaning/` are kept for reference only.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python src/ml/train.py --save-model        # train, evaluate, save model to artifacts/
streamlit run app.py                        # AI Scanner app (http://localhost:8501)
```

Datasets are expected in `data/raw/`.

## App

`app.py` is a one-page Streamlit app that answers three questions about a text:

1. Was it written by AI or a human?
2. If AI, which writing task produced it (generate, polish, rewrite, scratch)?
3. If AI, which model most likely wrote it?

`.streamlit/config.toml` keeps the app in light mode even when your system uses dark mode.

Paste text into the box on the left. The **Paragraph details** panel on the right updates when you leave
the box: counts, vocabulary richness, key words, word-length mix, a sentence-size donut (short 1–8,
medium 9–20, long 21+ words) and sentence rhythm.

Select **Scan** to see the answers. Question 1 gets a verdict ring, a dot grid of how each word "voted",
the strongest signal words, the text highlighted word by word (green = pushes toward human, coral =
toward AI), a word tug-of-war, and a sentence heatmap that quotes the most AI-like and most human-like
sentence. Questions 2 and 3 appear as cards below.

Word strengths come straight from the logistic-regression weights on the TF-IDF features the model
actually sees. The model reads only the first 150 words; anything after that is greyed out.

The app uses `src/ml/classifier.py`, `SPARSE_REPRESENTATION/tfidf_clean.joblib`,
`MODELS/lr_baseline_5class_clean.joblib` (questions 1 and 2) and
`MODELS/lr_baseline_q3_6class_clean.joblib` (question 3).
