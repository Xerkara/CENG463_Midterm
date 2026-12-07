# CENG463 – Take-Home Midterm (Fall 2026–27)

End-to-end, reproducible study for all five questions.

| Question | Dataset | Script |
|---|---|---|
| Q1 data preparation & leakage | UCI Adult (OpenML `adult` v2) | `src/q1_data_leakage.py` |
| Q2 classification & error analysis | UCI Adult | `src/q2_classification.py` |
| Q3 regression & regularisation | California Housing | `src/q3_regression.py` |
| Q4 trees, bagging, boosting | UCI Adult | `src/q4_trees_ensembles.py` |
| Q5 robustness & model selection (+ single test evaluation) | UCI Adult | `src/q5_selection.py` |

Shared code: `src/common.py` (seed, data loading, fixed split, leakage-safe pipelines, metrics, plot style),
`src/models.py` (model factory used to rebuild frozen configurations), `src/env_info.py` (environment summary).

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py           # ~15-25 min on an 8-core laptop CPU
```

Single question: `python src/run_all.py q3_regression` (Q4 needs Q2's artifacts, Q5 needs Q2 and Q4's).
Google Colab / Jupyter: open `CENG463_Midterm_Colab.ipynb` (set `REPO_URL` or upload the zip).

Datasets are downloaded on first run and cached in `data/`.

## Outputs

- `results/tables/` – every table as CSV and as a LaTeX fragment (`\input` by the report)
- `results/figures/` – every figure (PNG, 200 dpi)
- `results/artifacts/` – selected hyper-parameters (`q2_best_params.json`, `q3_best_params.json`,
  `q4_best_params.json`), the frozen selection (`frozen.json`), CV folds, robustness data
- `results/environment.txt` – hardware/software summary
- `report/main.tex` – LaTeX report (compile with `pdflatex` twice, or upload the `report/` folder to Overleaf)

## Protocol

Seed 42 everywhere. Adult: exact duplicates removed, then a stratified 60/20/20 split. All preprocessing is
fitted inside scikit-learn pipelines on training data only. Hyper-parameters are chosen on the validation
partition (Q2, Q4) or by 5-fold CV on train (Q3); the test partitions are evaluated once, after the
configurations and the selection rule are frozen (`results/artifacts/frozen.json`).
