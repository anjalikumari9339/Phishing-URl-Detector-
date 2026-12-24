"""Inference helper for the saved phishing URL detection ML model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from features import extract_features, summarize_signals

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "phishing_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

_model_bundle: Optional[Dict[str, Any]] = None


def load_model(model_path: Path = MODEL_PATH, force_reload: bool = False) -> Dict[str, Any]:
    """Load and cache the serialized scikit-learn model bundle."""
    global _model_bundle
    if _model_bundle is None or force_reload or model_path != MODEL_PATH:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python train.py` to create it."
            )
        bundle = joblib.load(model_path)
        if model_path == MODEL_PATH:
            _model_bundle = bundle
        return bundle
    return _model_bundle


def get_model_metrics(metrics_path: Path = METRICS_PATH) -> Dict[str, Any]:
    """Return the saved training and evaluation metrics dictionary."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at {metrics_path}. Run `python train.py` to generate it."
        )
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _risk_level_from_probability(prob: float) -> str:
    if prob >= 0.75:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def predict_url_detailed(url: str) -> Dict[str, Any]:
    """Predict phishing likelihood with confidence, risk tier, and lexical signals."""
    if not url or not isinstance(url, str) or not url.strip():
        return {
            "url": "",
            "prediction": "Invalid URL",
            "label": -1,
            "phishing_probability": 0.0,
            "confidence": 0.0,
            "risk_level": "Unknown",
            "model_name": None,
            "signals": [],
            "features": {},
        }

    cleaned = url.strip()
    bundle = load_model()
    pipeline = bundle["pipeline"]
    threshold = float(bundle.get("threshold", 0.5))
    model_name = bundle.get("model_name", "unknown")

    phishing_prob = float(pipeline.predict_proba([cleaned])[0][1])
    label = int(phishing_prob >= threshold)
    prediction = "Phishing" if label == 1 else "Safe"
    confidence = phishing_prob if label == 1 else (1.0 - phishing_prob)

    return {
        "url": cleaned,
        "prediction": prediction,
        "label": label,
        "phishing_probability": round(phishing_prob, 4),
        "confidence": round(confidence, 4),
        "risk_level": _risk_level_from_probability(phishing_prob),
        "model_name": model_name,
        "signals": summarize_signals(cleaned),
        "features": extract_features(cleaned),
    }


def predict_url(url: str) -> str:
    """Backward-compatible helper returning 'Phishing', 'Safe', or 'Invalid URL'."""
    return str(predict_url_detailed(url)["prediction"])
