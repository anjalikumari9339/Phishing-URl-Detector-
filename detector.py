
import re
from urllib.parse import urlparse

suspicious_words = [
    "login",
    "verify",
    "update",
    "secure",
    "bank",
    "account"
]


def detect_phishing(url):

    score = 0
    reasons = []

    url = url.strip()
    parsed = urlparse(url if "://" in url else "https://" + url)

    if len(url) > 75:
        score += 1
        reasons.append("URL is very long")

    if re.search(r"\d+\.\d+\.\d+\.\d+", parsed.netloc):
        score += 1
        reasons.append("Uses IP address instead of domain")

    if parsed.netloc.count(".") > 4:
        score += 1
        reasons.append("Too many subdomains")

    for word in suspicious_words:
        if word in url.lower():
            score += 1
            reasons.append(f"Contains suspicious word: {word}")

    if parsed.scheme != "https":
        score += 1
        reasons.append("Not using HTTPS")

    if score <= 1:
        result = "Safe"
    elif score <= 3:
        result = "Suspicious"
    else:
        result = "High phishing risk"

    return result, reasons, score
