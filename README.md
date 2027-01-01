# Transaction Anomaly Detection

A risk analytics and anomaly detection case study with an offline interactive threshold dashboard. Compare an unsupervised-style detector trained on known normal transactions, supervised classifier and simple amount baseline.

## Run (Windows PowerShell, Python 3.11 or 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Start-Process artifacts\dashboard.html
```

Linux/macOS: use `python3 -m venv .venv` and `.venv/bin/python`.

## Workflow

1. Generate 12,000 deterministic simulated transactions with noisy, overlapping anomaly labels.
2. Split by chronology: 60% train, 20% validation, 20% test.
3. Fit preprocessing on training only; compare Isolation Forest (normal-only fit), class-weighted logistic regression and raw amount baseline.
4. Choose thresholds on validation by minimizing hypothetical alert/false-negative costs, then freeze them.
5. Evaluate later data with average precision, ROC-AUC, precision, recall, confusion counts, alert rate and simulated cost.
6. Export scores, trained models and dashboard.

**Data provenance:** Original synthetic generator in `data.py`; not a bank dataset and contains no personal information. Hypothetical costs default to 5 units per false alert and 100 units per missed anomaly; change them with `--false-positive-cost` and `--false-negative-cost`.

## External data

`python main.py --csv transactions.csv`

Required columns: timestamp (unique, UTC-compatible), amount, account_age_days, transactions_last_hour, distance_from_usual_km, new_device (0/1), hour (0–23), is_anomaly (0/1). All features must be available at decision time; labels must be independently established later. Do not use sensitive raw account identifiers. Both classes are required in every temporal partition.

## Artifacts

- `metrics.json` — frozen threshold results on the held-out test.
- `test_predictions.csv` — labelled test transactions and model scores.
- `models.joblib` — fitted models; only load trusted local files.
- `dashboard.html` — model comparison and retrospective threshold exploration.

## Limitations

Synthetic performance does not establish fraud or bank performance. No production latency or drift evidence, customer-level grouping, regulatory compliance or real-world cost estimates. Isolation Forest scores are not probabilities. The interactive test slider is descriptive, not a tuning protocol. No automatic financial decisions are made.

CI runs Python 3.11/3.12 tests and the end-to-end workflow.

## Verified local demonstration

| Held-out model | Average precision | ROC-AUC | Recall at frozen threshold | Precision |
|---|---:|---:|---:|---:|
| Isolation Forest | 0.519 | 0.903 | 69.9% | 29.8% |
| Logistic regression | 0.817 | 0.937 | 81.4% | 56.8% |
| Amount baseline | 0.139 | 0.710 | 62.8% | 8.5% |

6 of 6 local tests passed. 12,000 synthetic records, including 2,400 held-out transactions. No real fraud detection performance is claimed.

Full measured metrics: [demo_metrics.json](reports/demo_metrics.json). Local runtime versions: [environment.json](reports/environment.json). [GitHub Actions verification](https://github.com/yogesh-codess/transaction-anomaly-detection/actions/runs/53084894161): dependency installation, tests and the complete training workflow passed on Python 3.11 and 3.12.
