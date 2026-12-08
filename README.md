# AI vs Human Text Detection

Combined project for Applied Machine Learning and Visualization.

Flow: Input text -> Step 1 (AI or Human?) -> Step 2 (which LLM?) / Step 3 (% AI vs Human) -> Streamlit dashboard.

## Structure

| Folder                       | Purpose                                              |
| ---------------------------- | ---------------------------------------------------- |
| `data/raw`, `data/processed` | Original and cleaned datasets                        |
| `notebooks/`                 | Experiments only                                     |
| `src/pipeline/`              | The three steps of the detection flow                |
| `src/ml/`                    | Preprocess, train, predict, evaluate                 |
| `src/viz/`                   | Chart and colour helpers                             |
| `app/`                       | Streamlit UI                                         |
| `artifacts/`                 | Models, metrics, predictions, figures (outputs only) |
| `tests/`                     | Smoke tests                                          |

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
python src/ml/predict.py --text "Some text" # quick prediction
streamlit run app/app.py                    # dashboard
python -m pytest                            # tests
```

Datasets are expected in `data/raw/`.
