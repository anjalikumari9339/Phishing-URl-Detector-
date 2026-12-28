# Phishing URL Detector

A Python, Flask, and Machine Learning project that detects phishing URLs by combining **offline lexical feature engineering**, a **saved scikit-learn hybrid model**, and a **rule-based checker**.

## Key Features

- **43 Lexical URL Features** ([`features.py`](features.py)) — Offline URL parsing covering length metrics, character ratios, Shannon entropy, HTTPS status, dangerous schemes, raw/obfuscated IP addresses (including legacy octal, hex, decimal, and IPv6), `@` userinfo tricks, punycode (`xn--`), Unicode Cyrillic/Greek homoglyphs, multi-part public suffixes (e.g., `.co.in`, `.co.uk`), suspicious TLDs, URL shorteners, executable extensions, open redirects, percent-encoding, subdomain depth, security keywords, and brand spoofing/typosquatting (including `rn`/`vv` digraph spoofs with boundary checks for short brands).
- **Curated Balanced Dataset** ([`data/urls.csv`](data/urls.csv)) — 632 unique URLs (316 safe, 316 phishing across 545 unique domains) designed to reduce trivial shortcuts by including legitimate SaaS login pages, benign URLs on modern TLDs (`.shop`, `.info`, `.online`, `.live`, `.site`), subdomains containing short brand substrings, benign `http://` pages, dangerous schemes (`javascript:`, `data:`, `vbscript:`, `file:`, `blob:`), obfuscated IPs, homographs, opaque URL shorteners, and common-TLD phishing examples.
- **Model Comparison & Persistence** ([`train.py`](train.py)) — Compares three scikit-learn pipelines using both 5-fold stratified URL CV and leakage-resistant 5-fold domain-grouped CV (`StratifiedGroupKFold`), selects the best model by domain-grouped CV F1 (tie-broken by stratified CV F1 and domain-grouped ROC-AUC), evaluates it on the untouched holdout test set, and saves:
  - `models/phishing_model.joblib` — Serialized winning pipeline
  - `models/metrics.json` — Stratified & domain-grouped CV comparison, holdout metrics, confusion matrix, and top lexical feature weights
- **Flask Web App & API** ([`app.py`](app.py)) — Serves an interactive UI (live `/health` status pill, quick sample URL chips, recent check history, and collapsible `/metrics` evaluation panel) and provides validated `/check`, `/metrics`, and `/health` endpoints.
- **CLI Scanner** ([`main.py`](main.py)) — Supports interactive mode, single-URL checks, `--json` output, and `--metrics` inspection.

## Model Evaluation Summary

Trained on `data/urls.csv` (632 unique URLs across 545 unique domains: 505 train / 127 holdout test, 5-fold CV):

### Stratified CV (URL split)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression_hybrid` *(selected)* | **0.9881** | **0.9885** | **0.9881** | **0.9882** | **0.9993** |
| `random_forest_lexical` | 0.9802 | 0.9769 | 0.9841 | 0.9803 | 0.9980 |
| `gradient_boosting_lexical` | 0.9762 | 0.9802 | 0.9723 | 0.9762 | 0.9977 |

### Domain-Grouped CV (leakage-resistant)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression_hybrid` *(selected)* | **0.9921** | **0.9938** | **0.9905** | **0.9920** | **0.9992** |
| `random_forest_lexical` | 0.9841 | 0.9761 | 0.9937 | 0.9846 | 0.9988 |
| `gradient_boosting_lexical` | 0.9810 | 0.9814 | 0.9810 | 0.9811 | 0.9989 |

Holdout test metrics (`logistic_regression_hybrid`, 127 unseen URLs):
- **Accuracy:** `1.0000` | **Precision:** `1.0000` | **Recall:** `1.0000` | **F1:** `1.0000` | **ROC-AUC:** `1.0000`
- **Confusion Matrix:** `TN: 64, FP: 0, FN: 0, TP: 63`

> **Note on Dataset Scope:** `data/urls.csv` is a curated illustrative benchmark dataset for offline reproducibility. Scores on large, noisy real-world feeds (such as PhishTank, OpenPhish, or Tranco) will be lower. You can retrain with any `url,label` CSV using `python train.py --data path/to/your_dataset.csv`.

## Project Structure

```text
Phishing-URl-Detector-/
├── app.py                     # Flask backend (/, /check, /metrics, /health)
├── detector.py                # Rule-based heuristic checker
├── features.py                # 43 lexical URL features + sklearn transformers
├── ml_model.py                # Saved model loader & detailed inference helper
├── train.py                   # Training, 5-fold stratified & grouped CV, and export
├── main.py                    # CLI tool (interactive, single URL, --json, --metrics)
├── data/
│   └── urls.csv               # Curated balanced dataset (632 unique URLs)
├── models/
│   ├── phishing_model.joblib  # Saved winning pipeline
│   └── metrics.json           # Evaluation metrics & feature weights
├── templates/
│   └── index.html             # Web UI template
├── static/
│   ├── script.js              # Frontend fetch, history, metrics & safe DOM rendering
│   └── style.css              # Responsive styling & probability meter
├── tests/
│   └── test_ml_pipeline.py    # pytest suite (features, model, API, CLI)
└── requirements.txt
```

## Getting Started

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Web App

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

API endpoints:
- `POST /check` with `{"url": "https://example.com"}` — Returns rule-based score/reasons plus `ml_prediction`, `ml_probability`, `ml_confidence`, `ml_risk_level`, `ml_model`, `ml_signals`, and `combined_verdict`
- `GET /metrics` — Returns `models/metrics.json`
- `GET /health` — Returns service and model status

### 3. Run the CLI

```bash
# Interactive mode
python main.py

# Single URL check
python main.py "https://paypa1.com/login"

# JSON output
python main.py "https://paypa1.com/login" --json

# Show saved model evaluation metrics
python main.py --metrics
```

### 4. Retrain the Model

```bash
python train.py
# Or supply a custom CSV with 'url' and binary 'label' (0 = safe, 1 = phishing) columns:
python train.py --data path/to/dataset.csv
```

### 5. Run Tests

```bash
pytest -v
```

## Limitations

This detector performs **offline lexical analysis only**. It does not fetch live pages, verify TLS certificates, inspect DOM content, or query live threat-intelligence blocklists. Treat predictions as decision support and verify unexpected links before entering credentials.
