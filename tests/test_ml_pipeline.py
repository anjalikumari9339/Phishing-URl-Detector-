"""Unit and integration tests for the phishing URL detection ML pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import app
from detector import detect_phishing
from features import (
    FEATURE_NAMES,
    extract_feature_matrix,
    extract_features,
    summarize_signals,
)
from ml_model import (
    METRICS_PATH,
    MODEL_PATH,
    get_model_metrics,
    load_model,
    predict_url,
    predict_url_detailed,
)

DATA_PATH = REPO_ROOT / "data" / "urls.csv"


class TestFeatureExtractor:
    def test_returns_all_named_features(self):
        feats = extract_features("https://www.google.com/search?q=flask")
        assert list(feats.keys()) == FEATURE_NAMES
        assert feats["uses_https"] == 1.0
        assert feats["has_ip_address"] == 0.0
        assert feats["brand_spoof_indicator"] == 0.0

    def test_empty_and_whitespace_inputs(self):
        feats = extract_features("   ")
        assert len(feats) == len(FEATURE_NAMES)
        assert all(val == 0.0 for val in feats.values())

    def test_detects_ip_and_non_standard_port(self):
        feats = extract_features("http://185.220.101.44:8080/bank/login")
        assert feats["has_ip_address"] == 1.0
        assert feats["has_non_standard_port"] == 1.0
        assert feats["uses_https"] == 0.0

    def test_detects_userinfo_brand_spoofing(self):
        feats = extract_features("https://microsoft.com@evil-login.net/auth")
        assert feats["has_at_symbol"] == 1.0
        assert feats["brand_spoof_indicator"] == 1.0

    def test_detects_typosquatting_and_punycode(self):
        assert extract_features("https://paypa1.com/login")["brand_spoof_indicator"] == 1.0
        assert extract_features("https://xn--pypal-4ve.com/signin")["has_punycode"] == 1.0

    def test_multipart_tld_does_not_flag_official_bank(self):
        feats = extract_features("https://www.sbi.co.in/web/personal-banking")
        assert feats["subdomain_depth"] == 0.0
        assert feats["brand_spoof_indicator"] == 0.0

    def test_detects_open_redirect_and_executable(self):
        assert extract_features("https://example.net/go?next=http://evil.xyz")["has_open_redirect_param"] == 1.0
        assert extract_features("https://example.xyz/files/patch.exe")["has_executable_ext"] == 1.0

    def test_detects_octal_and_hex_obfuscated_ips(self):
        assert extract_features("http://0177.0.0.1/bank/login")["has_ip_address"] == 1.0
        assert extract_features("http://0x7f.0x0.0x0.0x1/login")["has_ip_address"] == 1.0
        assert extract_features("http://2130706433/login")["has_ip_address"] == 1.0
        assert extract_features("http://089.example.com/login")["has_ip_address"] == 0.0

    @pytest.mark.parametrize("url", [
        "https://groups.myforum.org/topics/python",
        "https://first.newsroom.org/articles",
        "https://backups.internal-docs.org/guide",
        "https://meetups.localdev.io/events",
        "https://upstream.opensource.org/releases",
    ])
    def test_short_brands_do_not_false_positive_in_ordinary_words(self, url):
        assert extract_features(url)["brand_spoof_indicator"] == 0.0

    @pytest.mark.parametrize("url", [
        "https://instagrarn.net/verify",
        "https://vvellsfargo.net/login",
        "https://www.p\u0430ypal.net/signin",
        "https://\u0430pple.net/account",
    ])
    def test_detects_digraph_and_unicode_homoglyph_spoofs(self, url):
        assert extract_features(url)["brand_spoof_indicator"] == 1.0

    def test_feature_matrix_shape(self):
        matrix = extract_feature_matrix(["https://example.com", "http://10.0.0.1/login"])
        assert matrix.shape == (2, len(FEATURE_NAMES))

    def test_summarize_signals_returns_readable_warnings(self):
        signals = summarize_signals("http://google.com@185.220.101.44:8080/login.exe")
        assert any("userinfo" in s for s in signals)
        assert any("IP address" in s for s in signals)
        assert any("executable" in s for s in signals)


class TestDatasetAndArtifacts:
    def test_dataset_is_valid_unique_and_balanced(self):
        df = pd.read_csv(DATA_PATH)
        assert {"url", "label"}.issubset(df.columns)
        assert len(df) >= 600
        assert df["url"].nunique() == len(df)
        assert set(df["label"].unique()) == {0, 1}
        counts = df["label"].value_counts().to_dict()
        assert abs(counts[0] - counts[1]) <= 10

    def test_saved_model_and_metrics_exist(self):
        assert MODEL_PATH.exists()
        assert METRICS_PATH.exists()
        bundle = load_model()
        assert "pipeline" in bundle
        assert bundle["model_name"]
        metrics = get_model_metrics()
        assert metrics["selected_model"] == bundle["model_name"]
        assert 0.0 <= metrics["test_metrics"]["f1"] <= 1.0
        assert metrics["dataset"]["total_urls"] >= 600
        assert "model_comparison_group_cv" in metrics
        assert metrics["dataset"]["unique_domains"] >= 400


class TestPredictions:
    def test_invalid_url_handled_gracefully(self):
        assert predict_url("") == "Invalid URL"
        assert predict_url("   ") == "Invalid URL"
        details = predict_url_detailed("")
        assert details["prediction"] == "Invalid URL"
        assert details["label"] == -1

    @pytest.mark.parametrize("url", [
        "https://github.com/login",
        "https://myaccount.google.com/security",
        "https://www.amazon.in/ap/signin",
        "https://blog.my-awesome-startup.io/how-to-verify-email-in-python",
        "https://docs.aws.amazon.com/IAM/latest/UserGuide/id_credentials_passwords.html",
        "https://groups.myforum.org/topics/python",
        "https://first.newsroom.org/articles",
        "https://green-tea-house.shop/products/oolong",
        "https://trail-maps.info/routes/alps",
        "https://course-notes.online/week-3",
        "https://weather-radar.live/mumbai",
    ])
    def test_unseen_legitimate_urls_predicted_safe(self, url):
        details = predict_url_detailed(url)
        assert details["prediction"] == "Safe"
        assert 0.0 <= details["phishing_probability"] < 0.5
        assert 0.5 <= details["confidence"] <= 1.0

    @pytest.mark.parametrize("url", [
        "https://paypal-account-resolution.com/signin/verify",
        "https://www.google.com.security-notice.xyz/check",
        "http://198.51.100.42/login",
        "http://0177.0.0.1/account",
        "https://paypa1.com/login",
        "https://instagrarn.net/verify",
        "https://vvellsfargo.net/login",
        "https://www.p\u0430ypal.net/signin",
        "https://microsoft.com@evil-login.net/auth",
        "https://xn--pypal-4ve.com/signin",
        "https://app-billing-invoice-verify.com/docs/invoice.exe",
        "https://bonus-sheet-viewer.com/docs/report.exe",
        "https://sso-verify-center.net/go?next=https://bad.org/login",
        "https://bit.ly/9qZ4kLm",
        "javascript:alert(99)",
        "data:text/html,<form>login</form>",
        "file:///Users/alice/.ssh/id_rsa",
    ])
    def test_unseen_phishing_urls_predicted_phishing(self, url):
        details = predict_url_detailed(url)
        assert details["prediction"] == "Phishing"
        assert 0.5 <= details["phishing_probability"] <= 1.0
        assert 0.5 <= details["confidence"] <= 1.0

    def test_legacy_rule_based_detector_contract(self):
        result, reasons, score = detect_phishing("http://192.168.1.1/login/verify")
        assert isinstance(result, str)
        assert isinstance(reasons, list)
        assert isinstance(score, int)
        assert score >= 3

    def test_rule_based_detector_handles_dangerous_schemes_and_empty_input(self):
        result, reasons, score = detect_phishing("javascript:alert(1)")
        assert result == "High phishing risk"
        assert score >= 4
        assert any("dangerous URL scheme" in r for r in reasons)

        empty_result, _, empty_score = detect_phishing("   ")
        assert empty_result == "Invalid URL"
        assert empty_score == 0


class TestFlaskAPI:
    def setup_method(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_home_page_loads(self):
        resp = self.client.get("/")
        assert resp.status_code == 200
        assert b"Phishing URL Detector" in resp.data
        assert b"metrics-panel" in resp.data

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["dataset_size"] >= 600

    def test_metrics_endpoint(self):
        resp = self.client.get("/metrics")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert "model_comparison_cv" in data
        assert "model_comparison_group_cv" in data
        assert "test_metrics" in data

    @pytest.mark.parametrize("payload", [
        {"url": "   "},
        {"url": None},
        {"url": 12345},
        ["https://example.com"],
        {"url": "https://example.com/" + "a" * 2100},
    ])
    def test_check_endpoint_rejects_invalid_payloads(self, payload):
        resp = self.client.post("/check", json=payload)
        assert resp.status_code == 400
        assert "error" in json.loads(resp.data)

    def test_check_endpoint_valid_and_dangerous_urls(self):
        ok = self.client.post("/check", json={"url": "https://paypa1.com/login"})
        assert ok.status_code == 200
        data = json.loads(ok.data)
        assert {"url", "rule_based_result", "risk_score", "reasons", "ml_prediction"}.issubset(data)
        assert {
            "ml_probability",
            "ml_confidence",
            "ml_risk_level",
            "ml_model",
            "ml_signals",
            "combined_verdict",
        }.issubset(data)
        assert data["ml_prediction"] == "Phishing"
        assert data["combined_verdict"] == "High phishing risk"

        danger = self.client.post("/check", json={"url": "javascript:alert(1)"})
        assert danger.status_code == 200
        danger_data = json.loads(danger.data)
        assert danger_data["ml_prediction"] == "Phishing"
        assert danger_data["rule_based_result"] == "High phishing risk"
        assert danger_data["combined_verdict"] == "High phishing risk"


class TestCLI:
    def test_cli_json_and_metrics_modes(self):
        import subprocess

        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py"), "https://paypa1.com/login", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(res.stdout)
        assert payload["ml"]["prediction"] == "Phishing"

        metrics_res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py"), "--metrics"],
            capture_output=True,
            text=True,
            check=True,
        )
        metrics_payload = json.loads(metrics_res.stdout)
        assert "model_comparison_group_cv" in metrics_payload
