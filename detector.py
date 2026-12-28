"""Rule-based heuristic phishing URL detector."""

from __future__ import annotations

from features import extract_features

suspicious_words = [
    "login",
    "verify",
    "update",
    "secure",
    "bank",
    "account",
]


def detect_phishing(url: str):
    """Analyze a URL using heuristic rules and return (result, reasons, score)."""
    if not isinstance(url, str) or not url.strip():
        return "Invalid URL", ["URL is empty"], 0

    cleaned = url.strip()
    lower_url = cleaned.lower()
    feats = extract_features(cleaned)

    score = 0
    reasons = []

    if feats["has_dangerous_scheme"]:
        score += 4
        reasons.append("Uses a dangerous URL scheme (e.g., javascript/data/file)")
    elif not feats["uses_https"]:
        score += 1
        reasons.append("Not using HTTPS")

    if feats["url_length"] > 75:
        score += 1
        reasons.append("URL is very long")

    if feats["has_ip_address"]:
        score += 2
        reasons.append("Uses IP address instead of domain")

    if feats["has_at_symbol"]:
        score += 2
        reasons.append("Contains '@' userinfo authority trick")

    if feats["brand_spoof_indicator"]:
        score += 2
        reasons.append("Possible brand impersonation or typosquatting")

    if feats["has_punycode"]:
        score += 1
        reasons.append("Uses punycode (xn--) domain label")

    if feats["has_non_ascii"]:
        score += 1
        reasons.append("Contains non-ASCII characters (possible homograph)")

    if feats["has_executable_ext"]:
        score += 2
        reasons.append("Links directly to an executable or script download")

    if feats["has_open_redirect_param"]:
        score += 1
        reasons.append("Contains an external redirect query parameter")

    if feats["subdomain_depth"] >= 3:
        score += 1
        reasons.append("Too many subdomains")

    for word in suspicious_words:
        if word in lower_url:
            score += 1
            reasons.append(f"Contains suspicious word: {word}")

    if score <= 1:
        result = "Safe"
    elif score <= 3:
        result = "Suspicious"
    else:
        result = "High phishing risk"

    return result, reasons, score
