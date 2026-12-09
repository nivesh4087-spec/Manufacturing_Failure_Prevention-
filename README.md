# Manufacturing Failure Prevention

A predictive-maintenance demo for Novella's ceiling-fan production brief. Enter a product type and five sensor readings to open the equipment dashboard. Review recorded failures, model alerts, missed failures, and false alarms on the held-out test set or the training set. The dataset represents synthetic equipment readings.

## Quick start

Use CPython 3.12 and run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/train_pipeline.py --mode baseline
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

## Data and training

The bundled [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C) comes from the UCI Machine Learning Repository, with attribution to S. Matzka. The original CSV is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It contains 10,000 synthetic observations with 339 recorded failures and no missing values or duplicate sensor records. The model uses product grade, air and process temperatures, rotational speed, torque, and tool wear. The pipeline excludes record identifiers and five failure-mode flags. It uses the published binary failure label, which differs from the union of those flags on 27 rows.

The baseline fits a class-weighted Random Forest and HistGradientBoosting model. It uses a stratified split with seed 42, fits feature engineering and scaling on training data, and selects by validation F1 with average precision as the tiebreaker. It calibrates the winning classifier with isotonic regression using training folds and measures the calibrated model on the held-out test set at a 50% decision threshold.

The training run writes the model and preprocessing bundle to `models/model.joblib`. Its evaluation appears in `reports/results/metrics.json`. The app reads both the model and its evaluation from the trained bundle. Use `--skip-plots` for a quicker run without figures. The `fast` and `full` profiles run hyperparameter search. Those profiles also generate SHAP plots when the optional SHAP package is installed.

The dashboard computes exact SHAP values for its calibrated probability by varying the six original inputs against 64 training reference readings. It recomputes derived features for each combination. The reference probability plus the signed contributions equals the displayed reading's probability before rounding. This dashboard explanation uses the standard dependencies. See the [feature guide](presentation/system-pipeline-and-features.md#reading-an-assessment).

The equipment dashboard also compares mean absolute SHAP values for sampled failed and normal readings from the selected split. The detail for a submitted reading, selected equipment row, or uploaded CSV row shows the direction and size of each contribution.

## Held-out results

The calibrated Random Forest won on validation F1. On 1,500 held-out readings it detected 46 of 51 failures and raised 4 false alarms.

| Accuracy | Precision | Recall | F1 | Average precision | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.9940 | 0.9200 | 0.9020 | 0.9109 | 0.9279 | 0.9807 |

The [published evaluation](reports/metrics.json) includes the validation comparison, dependency versions, and confusion matrix. AI4I is a synthetic benchmark. Evaluating the model for plant use requires a time-based test on local sensor readings and observed failures.

## Repository layout

| Path | Contents |
| --- | --- |
| `app/` | Streamlit input, batch scoring and results views |
| `src/` | Data loading, preprocessing, model fitting, inference and reporting |
| `config/` | Training settings, prediction threshold and form input limits |
| `data/raw/` | Original AI4I training CSV |
| `models/` | Generated model bundle |
| `reports/` | Evaluation snapshot and generated figures and results |
| [`presentation/`](presentation/) | Project submissions, charts and report-generation commands |
| `tests/` | Data, preprocessing, inference and app smoke tests |

After training, run `.\.venv\Scripts\python.exe -m pytest -q`.

See [LICENSE](LICENSE) for the project code terms.
