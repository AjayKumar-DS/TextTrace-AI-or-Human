# AI vs Human Text Detection

Combined project for Applied Machine Learning and Visualization.

Flow: Input text -> Q1 (AI or human?) -> Q2 (which writing task?) / Q3 (which LLM?) -> Streamlit app.

## Structure

| Path                   | Purpose                                                                       |
| ---------------------- | ----------------------------------------------------------------------------- |
| `app.py`               | Streamlit app: page layout and wiring only (see [App](#app) below)            |
| `models/`              | Trained TF-IDF + logistic-regression models, `classifier.py`, `reading_path.py` |
| `calculations/`        | Numbers behind the views: `scan.py` (runs the detector on a text), `accuracy.py`, `word_evidence.py` |
| `visuals/`             | What the screen shows, one folder per part (below)                            |
| `scripts/`             | Offline: `make_app_data.py` builds `data/app_inputs/` (needs `data/raw/`)     |
| `data/tfidf_features/` | TF-IDF vectorizer and `meta_tfidf.parquet` (one row per text, with its split) |
| `data/app_inputs/`     | Small files the app reads (built by `scripts/make_app_data.py`)               |
| `data/raw/`            | Cleaned text data, not in git (only needed to rebuild `data/app_inputs/`)     |

The `visuals/` folders (each question has the same files: `colours.py`, `*_chart.py`, `html_parts.py`, `panels.py`, `style.css`):

| Folder                | Shows                                                                 |
| --------------------- | --------------------------------------------------------------------- |
| `q1_ai_or_human/`     | Question 1: prediction gauge, word tug-of-war (cloud or bars), verdict chart, text coloured word by word |
| `q2_writing_task/`    | Question 2: the ruler of AI involvement                               |
| `q3_which_model/`     | Question 3: hexagon path, model stream, logos and legend              |
| `detector_accuracy/`  | How often the detector is right (confusion matrix)                    |
| `input_box/`          | The input box and its buttons                                         |
| `hover_links/`        | `hover_links.js`: hovering a chart marks the word in the text         |
| `shared/`             | Colours, screen layout, helpers, the reading-stream chart, base `style.css` |

- The split is grouped by `group_id` (70 / 15 / 15), so texts about the same paper, question or original text never appear in two parts.
- Only 6 models (`gpt_4o, claude, gemini, qwen, llama, deepseek`) plus all human texts are kept, so `meta_tfidf.parquet` has 293,316 rows.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
streamlit run app.py                        # AI Scanner app (http://localhost:8501)
python -m scripts.make_app_data             # optional: rebuild data/app_inputs/ (needs data/raw/)
```

## App

`app.py` is a one-page Streamlit app that answers three questions about a text:

1. Was it written by AI or a human?
2. If AI, which writing task produced it (generate, polish, rewrite, scratch)?
3. If AI, which model most likely wrote it?

`.streamlit/config.toml` keeps the app in light mode even when your system uses dark mode.

The page opens with **Explore the data**, a dashboard over all 293,316 texts.
A header strip shows the split (training, validation, test, SIG). Source, model and task filters, a
threshold slider and a score-range slider drive every view below.

- Row 1, what is in the data: the **training set** (a donut of labels that follows the filters, plus AI writing
  task and AI model bars you can drag across to filter) next to
  **(A)** a large Sankey flow from source to text type.
- Row 2, per source: **(B)** the 59,039 held-out test texts (B-test + SIG, never used in training) and
  **(C)** error rates, with the sources in the same order.
- Row 3: **(D)** the TF-IDF detector's AI-score distributions with the threshold and the wrong side shaded.

Dragging across the task and model bars, B, C or D selects too, and every view updates. Blue means human, light orange AI-modified
and dark orange AI-generated throughout; writing tasks take the colour of the label they produce. Training
and split counts come from `data/tfidf_features/meta_tfidf.parquet`; detector scores come from
`data/app_inputs/corpus_predictions.parquet`, built with `python -m scripts.make_app_data` (needs `data/raw/`).

Below it, the scanner checks a single text. Paste text into the box on the left. The **All at a glance**
panel on the right updates when you leave the box: counts, a key-word cloud (words used more than once; bigger
and darker = used more often) and a sentence-rhythm line chart (words per sentence, in reading order).

Select **Scan** to see the answers. Question 1 gets a verdict ring, a dot grid of how each word "voted",
the strongest signal words, the text highlighted word by word (blue = pushes toward human, orange =
toward AI), a word tug-of-war, and a sentence heatmap that quotes the most AI-like and most human-like
sentence. Questions 2 and 3 appear below.

Word strengths come straight from the logistic-regression weights on the TF-IDF features the model
actually sees. The model reads only the first 150 words; anything after that is greyed out.

The app uses `models/classifier.py`, `data/tfidf_features/tfidf_clean.joblib`,
`models/lr_baseline_5class_clean.joblib` (questions 1 and 2) and
`models/lr_baseline_q3_6class_clean.joblib` (question 3).
