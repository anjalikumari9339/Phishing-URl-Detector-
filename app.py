"""Flask web server for the Phishing URL Detector."""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from detector import detect_phishing
from ml_model import get_model_metrics, load_model, predict_url_detailed

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB limit for API requests
MAX_URL_LENGTH = 2048


def _compute_combined_verdict(rule_result: str, ml_prediction: str, ml_risk_level: str) -> str:
    if ml_prediction == "Phishing" or rule_result == "High phishing risk":
        return "High phishing risk"
    if rule_result == "Suspicious" or ml_risk_level == "Medium":
        return "Suspicious"
    return "Safe"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    try:
        bundle = load_model()
        return jsonify({
            "status": "ok",
            "model_loaded": True,
            "model_name": bundle.get("model_name"),
            "dataset_size": bundle.get("dataset_size"),
            "test_metrics": bundle.get("test_metrics"),
        })
    except FileNotFoundError as exc:
        return jsonify({
            "status": "degraded",
            "model_loaded": False,
            "error": str(exc),
        }), 503


@app.route("/metrics", methods=["GET"])
def metrics():
    try:
        return jsonify(get_model_metrics())
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404


@app.route("/check", methods=["POST"])
def check_url():
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object with a 'url' field"}), 400

    raw_url = data.get("url")
    if raw_url is None or not isinstance(raw_url, str):
        return jsonify({"error": "Please enter a valid URL string"}), 400

    url = raw_url.strip()
    if not url:
        return jsonify({"error": "Please enter a URL"}), 400

    if len(url) > MAX_URL_LENGTH:
        return jsonify({"error": f"URL is too long (maximum {MAX_URL_LENGTH} characters)"}), 400

    try:
        result, reasons, score = detect_phishing(url)
        ml_details = predict_url_detailed(url)
        combined = _compute_combined_verdict(
            result,
            ml_details["prediction"],
            ml_details["risk_level"],
        )

        return jsonify({
            "url": url,
            "rule_based_result": result,
            "risk_score": score,
            "reasons": reasons,
            "ml_prediction": ml_details["prediction"],
            "ml_probability": ml_details["phishing_probability"],
            "ml_confidence": ml_details["confidence"],
            "ml_risk_level": ml_details["risk_level"],
            "ml_model": ml_details["model_name"],
            "ml_signals": ml_details["signals"],
            "combined_verdict": combined,
        })
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Unexpected error while checking URL")
        return jsonify({"error": "URL checking failed"}), 500


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=debug_enabled, port=port)
