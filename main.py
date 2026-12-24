"""Command-line interface for the Phishing URL Detector."""

from __future__ import annotations

import argparse
import json

from detector import detect_phishing
from ml_model import get_model_metrics, predict_url_detailed


def _print_result(url: str) -> None:
    rule_result, reasons, score = detect_phishing(url)
    ml = predict_url_detailed(url)

    print(f"\nURL: {url}")
    print(f"Rule-based Result : {rule_result} (score: {score})")
    print(f"ML Prediction     : {ml['prediction']} ({ml['risk_level']} risk)")
    print(f"Phishing Prob.    : {ml['phishing_probability'] * 100:.1f}%")
    print(f"Confidence        : {ml['confidence'] * 100:.1f}%")
    print(f"Model             : {ml['model_name']}")

    if reasons:
        print("Rule-based Reasons:")
        for reason in reasons:
            print(f"  - {reason}")

    if ml["signals"]:
        print("ML Lexical Signals:")
        for signal in ml["signals"]:
            print(f"  - {signal}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze URLs for phishing risk.")
    parser.add_argument("url", nargs="?", help="Optional URL to check once and exit")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    parser.add_argument("--metrics", action="store_true", help="Display saved model evaluation metrics")
    args = parser.parse_args()

    if args.metrics:
        print(json.dumps(get_model_metrics(), indent=2))
        return

    if args.url:
        if args.json:
            rule_result, reasons, score = detect_phishing(args.url)
            ml = predict_url_detailed(args.url)
            print(json.dumps({
                "url": args.url.strip(),
                "rule_based_result": rule_result,
                "risk_score": score,
                "reasons": reasons,
                "ml": {
                    k: ml[k]
                    for k in ("prediction", "phishing_probability", "confidence", "risk_level", "model_name", "signals")
                },
            }, indent=2))
        else:
            _print_result(args.url)
        return

    print("Phishing URL Detector (type 'exit' to quit)")
    while True:
        try:
            url = input("\nEnter URL: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not url:
            continue
        if url.lower() == "exit":
            break

        _print_result(url)


if __name__ == "__main__":
    main()
