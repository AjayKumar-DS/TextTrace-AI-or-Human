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

The `visuals/` folders (files have the same name in every folder: `colours.py`, `*_chart.py`, `html_parts.py`, `panels.py`, `style.css`):

| Folder               | Shows                                                                                  |
| -------------------- | -------------------------------------------------------------------------------------- |
| `summary/`           | Top left: the title and the short answers to Questions 2 and 3                          |
| `input_box/`         | The input box and its buttons                                                           |
| `windows/`           | The toolbar and the windows: `views.py` lists them, `windows.js` moves and resizes them |
| `q1_ai_or_human/`    | Question 1: prediction gauge, strongest words (cloud or tug-of-war bars), verdict chart, coloured text |
| `q2_writing_task/`   | Question 2: the ruler of AI involvement                                                 |
| `q3_which_model/`    | Question 3: hexagon path and the six models' shares                                     |
| `detector_accuracy/` | How often the detector is right (confusion matrix)                                      |
| `dataset_explorer/`  | Filters on all test texts, and the wrong answers per source and per year                |
| `hover_links/`       | `hover_links.js`: pointing at something in one view marks the same words in all views      |
| `shared/`            | Colours, small page parts, the area chart, base `style.css`                             |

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
streamlit run app.py                        # the app (http://localhost:8501)
python -m scripts.make_app_data             # optional: rebuild data/app_inputs/ (needs data/raw/)
```

## App

`app.py` is a one-page Streamlit app that answers three questions about a text:

1. Was it written by AI or a human?
2. If AI, which writing task produced it (generate, polish, rewrite, scratch)?
3. If AI, which model most likely wrote it?

Paste a text on the left and select **Scan**, or try a **Random SIG text** (the app then also shows its true label).
The left side gives the three answers and the text coloured word by word: blue pushes toward human, orange toward AI.
The right side shows seven views as windows:

| Window                | Shows                                                                       |
| --------------------- | --------------------------------------------------------------------------- |
| Most Notable Words    | The words that push hardest, as a word cloud or as tug-of-war bars            |
| Writing task          | The ruler human → polish → rewrite → generate → scratch, with the reading trail |
| Hexagon               | How the closest model changes while the text is read                          |
| Human vs AI           | P(human) and P(AI) after every word                                           |
| Model Distribution    | The six models' shares after every word                                       |
| Confusion Matrix      | How often the detector is right on 59,039 held-out test texts                 |
| Explore the Dataset   | Wrong answers per source and per year; what you choose here filters the confusion matrix |

The bar above the windows opens and closes them. Drag a window by its title bar, resize it from any edge, double-click the bar for full screen (closing a
window gives its space to the others, opening it again brings the old layout back; **Tidy up** restores the grid), and use ⓘ to read how
the view is calculated. All views are linked: point at a word, a chart point, a bar, a hexagon
corner or a matrix cell, and the same words are marked in the text and in every other window.
**Drag** over words or points, or click one, to keep them marked (Esc or × clears). With the keyboard: Tab to the text or a
chart, arrow keys to move, Shift + arrows to select, Enter to keep. Letters are at least 12 px with a contrast of 4.5 to 1. The writing-task and model views
close when a text reads as human. Word strengths come straight from the logistic-regression weights. Texts are read in
150-word parts, at most 1,500 words; anything after that is greyed out.

The app uses `models/classifier.py`, `data/tfidf_features/tfidf_clean.joblib`,
`models/lr_baseline_5class_clean.joblib` (questions 1 and 2) and
`models/lr_baseline_q3_6class_clean.joblib` (question 3).
