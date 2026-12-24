# Phishing URL Detector

A Python, Flask, and Machine Learning project that detects phishing URLs by combining **offline lexical feature engineering**, a **saved scikit-learn hybrid model**, and a **rule-based checker**.

## Key Features

- **43 Lexical URL Features** ([`features.py`](features.py)) — Offline URL parsing covering length metrics, character ratios, Shannon entropy, HTTPS status, dangerous schemes, raw/obfuscated IP addresses, `@` userinfo tricks, punycode (`xn--`), multi-part public suffixes (e.g., `.co.in`, `.co.uk`), suspicious TLDs, URL shorteners, executable extensions, open redirects, percent-encoding, subdomain depth, security keywords, and brand spoofing/typosquatting.
- **Curated Balanced Dataset** ([`data/urls.csv`](data/urls.csv)) — 430 unique URLs (215 safe, 215 phishing) designed to reduce trivial shortcuts by including legitimate login pages on real brands, hyphenated technical blogs/docs, benign `http://` URLs, HTTPS phishing links, short typosquats, and common-TLD phishing examples.
- **Model Comparison & Persistence** ([`train.py`](train.py)) — Compares three scikit-learn pipelines using 5-fold stratified cross-validation on an 80/20 stratified split, selects the best model by CV F1 (tie-broken by ROC-AUC), evaluates it on the untouched holdout test set, and saves:
  - `models/phishing_model.joblib` — Serialized winning pipeline
  - `models/metrics.json` — CV comparison, holdout metrics, confusion matrix, and top lexical feature weights
- **Flask Web App & API** ([`app.py`](app.py)) — Serves the interactive UI and provides `/check`, `/metrics`, and `/health` endpoints.
- **CLI Scanner** ([`main.py`](main.py)) — Supports interactive mode, single-URL checks, `--json` output, and `--metrics` inspection.

## Model Evaluation Summary

Trained on `data/urls.csv` (430 unique URLs: 344 train / 86 holdout test, 5-fold stratified CV):

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `logistic_regression_hybrid` *(selected)* | **0.9826** | **1.0000** | **0.9650** | **0.9820** | **0.9988** |
| `gradient_boosting_lexical` | 0.9797 | 0.9943 | 0.9650 | 0.9792 | 0.9988 |
| `random_forest_lexical` | 0.9768 | 0.9886 | 0.9650 | 0.9763 | 0.9987 |

Holdout test metrics (`logistic_regression_hybrid`, 86 unseen URLs):
- **Accuracy:** `1.0000` | **Precision:** `1.0000` | **Recall:** `1.0000` | **F1:** `1.0000` | **ROC-AUC:** `1.0000`
- **Confusion Matrix:** `TN: 43, FP: 0, FN: 0, TP: 43`

> **Note on Dataset Scope:** `data/urls.csv` is a curated illustrative benchmark dataset for offline reproducibility. Scores on large, noisy real-world feeds (such as PhishTank, OpenPhish, or Tranco) will be lower. You can retrain with any `url,label` CSV using `python train.py --data path/to/your_dataset.csv`.

## Project Structure

```text
Phishing-URl-Detector-/
├── app.py                     # Flask backend (/, /check, /metrics, /health)
├── detector.py                # Rule-based heuristic checker
├── features.py                # 43 lexical URL features + sklearn transformers
├── ml_model.py                # Saved model loader & detailed inference helper
├── train.py                   # Training, 5-fold CV comparison, and export script
├── main.py                    # CLI tool (interactive, single URL, --json, --metrics)
├── data/
│   └── urls.csv               # Curated balanced dataset (430 unique URLs)
├── models/
│   ├── phishing_model.joblib  # Saved winning pipeline
│   └── metrics.json           # Evaluation metrics & feature weights
├── templates/
│   └── index.html             # Web UI template
├── static/
│   ├── script.js              # Frontend fetch & safe DOM rendering
│   └── style.css              # Responsive styling & probability meter
├── tests/
│   └── test_ml_pipeline.py    # pytest suite (features, model, API)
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
- `POST /check` with `{"url": "https://example.com"}` — Returns rule-based score/reasons plus `ml_prediction`, `ml_probability`, `ml_confidence`, `ml_risk_level`, `ml_model`, and `ml_signals`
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
