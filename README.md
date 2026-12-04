# AI vs Human Text Detection

Combined project for Applied Machine Learning and Visualization.

Flow: Input text -> Step 1 (AI or Human?) -> Step 2 (which LLM?) / Step 3 (% AI vs Human) -> Streamlit dashboard.

## Structure

| Folder | Purpose |
| --- | --- |
| `data/raw`, `data/processed` | Original and cleaned datasets |
| `notebooks/` | Experiments only |
| `src/pipeline/` | The three steps of the detection flow |
| `src/ml/` | Preprocess, train, predict, evaluate |
| `src/viz/` | Chart and colour helpers |
| `app/` | Streamlit UI |
| `artifacts/` | Models, metrics, predictions, figures (outputs only) |
| `tests/` | Smoke tests |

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
