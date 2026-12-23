
from flask import Flask, request, jsonify, render_template
from detector import detect_phishing
from ml_model import predict_url

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/check", methods=["POST"])
def check_url():

    data = request.get_json(silent=True) or {}
    url = data.get("url", "").strip()

    if not url:
        return jsonify({
            "error": "Please enter a URL"
        }), 400

    try:
        result, reasons, score = detect_phishing(url)
        ml_result = predict_url(url)

        return jsonify({
            "url": url,
            "rule_based_result": result,
            "risk_score": score,
            "reasons": reasons,
            "ml_prediction": ml_result
        })

    except Exception as e:
        return jsonify({
            "error": "URL checking failed"
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
