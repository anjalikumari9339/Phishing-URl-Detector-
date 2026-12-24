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
        assert len(df) >= 400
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
        assert metrics["dataset"]["total_urls"] >= 400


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
        "https://paypa1.com/login",
        "https://microsoft.com@evil-login.net/auth",
        "https://xn--pypal-4ve.com/signin",
        "https://app-billing-invoice-verify.com/docs/invoice.exe",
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


class TestFlaskAPI:
    def setup_method(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_home_page_loads(self):
        resp = self.client.get("/")
        assert resp.status_code == 200
        assert b"Phishing URL Detector" in resp.data

    def test_health_endpoint(self):
        resp = self.client.get("/health")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["status"] == "ok"
        assert data["model_loaded"] is True

    def test_metrics_endpoint(self):
        resp = self.client.get("/metrics")
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert "model_comparison_cv" in data
        assert "test_metrics" in data

    def test_check_endpoint_valid_and_invalid(self):
        bad = self.client.post("/check", json={"url": "   "})
        assert bad.status_code == 400

        ok = self.client.post("/check", json={"url": "https://paypa1.com/login"})
        assert ok.status_code == 200
        data = json.loads(ok.data)
        # Legacy fields preserved
        assert {"url", "rule_based_result", "risk_score", "reasons", "ml_prediction"}.issubset(data)
        # Upgraded ML fields present
        assert {"ml_probability", "ml_confidence", "ml_risk_level", "ml_model", "ml_signals"}.issubset(data)
        assert data["ml_prediction"] == "Phishing"
