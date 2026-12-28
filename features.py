"""Lexical URL feature extraction for phishing detection.

All checks are strictly offline (no network requests or DNS lookups).
Contains scikit-learn compatible transformers so saved joblib pipelines
can be loaded cleanly from any entrypoint.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

MULTI_PART_SUFFIXES = frozenset({
    "co.uk", "org.uk", "gov.uk", "ac.uk", "me.uk", "net.uk",
    "co.in", "org.in", "gov.in", "ac.in", "net.in", "res.in", "gen.in",
    "com.au", "net.au", "org.au", "edu.au", "gov.au",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
    "co.nz", "org.nz", "govt.nz", "ac.nz",
    "com.br", "org.br", "gov.br", "edu.br",
    "com.sg", "org.sg", "edu.sg", "gov.sg",
    "co.za", "org.za", "gov.za", "ac.za",
    "com.mx", "org.mx", "edu.mx", "gob.mx",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
    "com.tr", "org.tr", "gov.tr", "edu.tr",
    "com.hk", "org.hk", "edu.hk", "gov.hk",
    "co.id", "or.id", "go.id", "ac.id",
    "co.kr", "or.kr", "go.kr", "ac.kr",
    "com.my", "org.my", "gov.my", "edu.my",
    "com.pk", "org.pk", "gov.pk", "edu.pk",
    "co.th", "or.th", "go.th", "ac.th",
})

SUSPICIOUS_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "zip", "mov",
    "work", "icu", "buzz", "support", "rest", "fit", "cam", "surf", "loan",
    "download", "racing", "review", "date", "stream", "gdn", "kim", "men",
    "party", "trade", "win", "bid", "accountant", "cricket", "faith",
    "science", "vip", "monster", "quest", "cfd", "sbs", "cyou", "shop",
    "info", "club", "online", "site", "website", "space", "live", "ru", "cn",
})

URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rb.gy", "cutt.ly", "shorturl.at", "rebrand.ly", "tiny.cc", "lnkd.in",
    "db.tt", "qr.ae", "bit.do", "mcaf.ee", "s.id", "v.gd", "x.co",
})

EXECUTABLE_EXTENSIONS = (
    ".exe", ".apk", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".msi",
    ".dmg", ".jar", ".hta", ".pif", ".com", ".reg", ".sh", ".iso", ".dll",
)

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "sign-in", "log-in", "verify", "verification",
    "update", "secure", "security", "account", "bank", "banking",
    "password", "passwd", "credential", "confirm", "suspend", "suspended",
    "locked", "unlock", "billing", "invoice", "payment", "wallet", "kyc",
    "otp", "bonus", "gift", "prize", "winner", "free", "urgent", "alert",
    "webscr", "recover", "recovery", "auth", "authenticate", "token",
    "refund", "tax", "payroll", "support", "helpdesk", "claim",
)

OPEN_REDIRECT_PARAMS = frozenset({
    "url", "redirect", "redirect_url", "redirect_uri", "next", "return",
    "return_to", "returnurl", "goto", "dest", "destination", "target",
    "continue", "forward", "redir", "out", "link", "ref", "to",
})

DANGEROUS_SCHEMES = frozenset({"javascript", "data", "vbscript", "file", "blob"})

# Maps well-known brand tokens to their legitimate registrable domain roots.
BRAND_ROOTS: Dict[str, Tuple[str, ...]] = {
    "paypal": ("paypal.com",),
    "google": ("google.com", "google.co.in", "google.co.uk", "googleapis.com"),
    "apple": ("apple.com", "icloud.com"),
    "microsoft": ("microsoft.com", "microsoftonline.com", "live.com", "office.com", "outlook.com"),
    "amazon": ("amazon.com", "amazon.in", "amazon.co.uk", "amazonaws.com"),
    "netflix": ("netflix.com",),
    "facebook": ("facebook.com", "fb.com"),
    "instagram": ("instagram.com",),
    "whatsapp": ("whatsapp.com",),
    "linkedin": ("linkedin.com",),
    "github": ("github.com", "github.io"),
    "dropbox": ("dropbox.com",),
    "adobe": ("adobe.com",),
    "chase": ("chase.com",),
    "wellsfargo": ("wellsfargo.com",),
    "citibank": ("citi.com", "citibank.com"),
    "bankofamerica": ("bankofamerica.com",),
    "hdfcbank": ("hdfcbank.com",),
    "icicibank": ("icicibank.com",),
    "statebank": ("sbi.co.in", "onlinesbi.sbi"),
    "paytm": ("paytm.com",),
    "phonepe": ("phonepe.com",),
    "binance": ("binance.com",),
    "coinbase": ("coinbase.com",),
    "steam": ("steampowered.com", "steamcommunity.com"),
    "dhl": ("dhl.com",),
    "fedex": ("fedex.com",),
    "ups": ("ups.com",),
    "usps": ("usps.com",),
    "irs": ("irs.gov",),
    "twitter": ("twitter.com", "x.com"),
    "stripe": ("stripe.com",),
}

LEET_TRANS = str.maketrans({
    "0": "o",
    "1": "l",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "8": "b",
    "@": "a",
    "$": "s",
})

# Common Cyrillic and Greek confusable characters used in IDN homograph attacks.
CONFUSABLE_TRANS = str.maketrans({
    "\u0430": "a",  # Cyrillic а
    "\u0435": "e",  # Cyrillic е
    "\u043e": "o",  # Cyrillic о
    "\u0440": "p",  # Cyrillic р
    "\u0441": "c",  # Cyrillic с
    "\u0443": "y",  # Cyrillic у
    "\u0445": "x",  # Cyrillic х
    "\u0456": "i",  # Cyrillic і
    "\u0455": "s",  # Cyrillic ѕ
    "\u0458": "j",  # Cyrillic ј
    "\u04bb": "h",  # Cyrillic һ
    "\u0501": "d",  # Cyrillic ԁ
    "\u03b1": "a",  # Greek α
    "\u03b5": "e",  # Greek ε
    "\u03bf": "o",  # Greek ο
    "\u03c1": "p",  # Greek ρ
    "\u03b9": "i",  # Greek ι
    "\u03ba": "k",  # Greek κ
    "\u03c4": "t",  # Greek τ
    "\u03c5": "u",  # Greek υ
    "\u03bd": "v",  # Greek ν
    "\u0131": "i",  # Latin dotless ı
    "\u0142": "l",  # Latin ł
})

FEATURE_NAMES: List[str] = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "longest_label_len",
    "avg_label_len",
    "dot_count",
    "hyphen_count",
    "hostname_hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "ampersand_count",
    "equal_count",
    "at_count",
    "percent_count",
    "tilde_count",
    "digit_count",
    "hostname_digit_count",
    "special_char_count",
    "digit_ratio",
    "hostname_digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "uses_https",
    "has_dangerous_scheme",
    "has_ip_address",
    "has_at_symbol",
    "has_double_slash_path",
    "has_non_standard_port",
    "has_punycode",
    "has_suspicious_tld",
    "is_url_shortener",
    "has_executable_ext",
    "has_open_redirect_param",
    "has_encoded_authority_or_path",
    "subdomain_depth",
    "suspicious_keyword_count",
    "suspicious_host_keyword_count",
    "brand_spoof_indicator",
    "url_entropy",
    "hostname_entropy",
    "has_non_ascii",
]

_IPV4_OBFUSCATED_RE = re.compile(
    r"^(?:0x[0-9a-f]+|0[0-7]*|\d+)(?:\.(?:0x[0-9a-f]+|0[0-7]*|\d+)){0,3}$",
    re.IGNORECASE,
)


def normalize_url(url: str) -> str:
    """Return a trimmed lowercase-normalized URL string suitable for TF-IDF."""
    if not isinstance(url, str):
        return ""
    cleaned = url.strip()
    if not cleaned:
        return ""
    return cleaned.lower()


def _parse_url(raw_url: str):
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return None, ""

    # Detect explicit scheme (including dangerous ones without //)
    scheme_match = re.match(r"^([a-zA-Z][a-zA-Z0-9+.\-]*):", cleaned)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        target = cleaned
    else:
        scheme = ""
        target = "https://" + cleaned

    try:
        parsed = urlparse(target)
    except ValueError:
        return None, scheme

    if not scheme:
        scheme = parsed.scheme.lower()
    return parsed, scheme


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _split_domain(hostname: str) -> Tuple[str, str, str]:
    """Split hostname into (subdomain, registrable_domain, tld)."""
    host = hostname.lower().strip(".")
    if not host:
        return "", "", ""

    labels = host.split(".")
    if len(labels) == 1:
        return "", host, ""

    tld = labels[-1]
    last_two = ".".join(labels[-2:])
    if len(labels) >= 3 and last_two in MULTI_PART_SUFFIXES:
        registrable = ".".join(labels[-3:])
        subdomain = ".".join(labels[:-3])
    else:
        registrable = last_two
        subdomain = ".".join(labels[:-2])

    return subdomain, registrable, tld


def get_registrable_domain(url: str) -> str:
    """Return the normalized registrable domain (or empty string) for grouping."""
    parsed, scheme = _parse_url(url)
    if parsed is None or scheme in DANGEROUS_SCHEMES:
        return ""
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return ""
    _, registrable, _ = _split_domain(hostname)
    return registrable or hostname


def _parse_ipv4_part(part: str) -> int | None:
    """Parse a decimal, hex (0x...), or legacy octal (0...) IPv4 component."""
    lower = part.lower()
    try:
        if lower.startswith("0x"):
            return int(lower, 16)
        if lower.startswith("0") and len(lower) > 1:
            return int(lower, 8)
        return int(lower, 10)
    except ValueError:
        return None


def _is_ip_host(hostname: str) -> bool:
    host = hostname.strip("[]")
    if not host:
        return False

    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass

    # Check obfuscated IPv4 forms (hex, legacy octal like 0177.0.0.1, decimal integer)
    if _IPV4_OBFUSCATED_RE.match(host):
        parts = host.split(".")
        if len(parts) == 1:
            val = _parse_ipv4_part(parts[0])
            if val is None:
                return False
            return 0 <= val <= 0xFFFFFFFF and (parts[0].lower().startswith("0x") or len(parts[0]) >= 8)
        vals = [_parse_ipv4_part(p) for p in parts]
        if any(v is None for v in vals):
            return False
        int_vals = [v for v in vals if v is not None]
        return all(v >= 0 for v in int_vals) and int_vals[-1] <= 0xFFFFFFFF

    return False


def _has_open_redirect(query: str) -> bool:
    if not query:
        return False
    params = parse_qs(query, keep_blank_values=False)
    for key, values in params.items():
        if key.lower() in OPEN_REDIRECT_PARAMS:
            for val in values:
                decoded = unquote(val).strip().lower()
                if decoded.startswith(("http://", "https://", "//")):
                    return True
    return False


def _normalize_brand_text(text: str) -> str:
    """Normalize leetspeak and common Unicode homoglyphs to ASCII approximations."""
    return text.translate(CONFUSABLE_TRANS).translate(LEET_TRANS)


def _is_brand_spoof(hostname: str, subdomain: str, registrable: str) -> bool:
    if not hostname:
        return False
    host_lower = hostname.lower()
    sub_lower = subdomain.lower()
    reg_lower = registrable.lower()

    host_normalized = _normalize_brand_text(host_lower)
    sub_normalized = _normalize_brand_text(sub_lower)
    reg_label = reg_lower.split(".")[0] if reg_lower else ""
    reg_label_norm = _normalize_brand_text(reg_label)
    reg_label_digraph = reg_label_norm.replace("rn", "m").replace("vv", "w")

    for brand, valid_roots in BRAND_ROOTS.items():
        if any(reg_lower == root or reg_lower.endswith("." + root) for root in valid_roots):
            continue

        # Require token boundaries for short brands (e.g., "ups", "irs", "dhl") so
        # words like "groups", "backups", "meetups", or "first" are not flagged.
        boundary_pattern = rf"(^|[.\-_]){re.escape(brand)}([.\-_]|$)"
        if len(brand) < 5:
            if re.search(boundary_pattern, sub_normalized):
                return True
            continue

        # Direct or homoglyph brand token in subdomain (e.g., paypal.com.verify.xyz)
        if brand in sub_lower or re.search(boundary_pattern, sub_normalized):
            return True

        # Brand token, leetspeak, homoglyph, or visual digraph spoof (rn->m, vv->w)
        # inside the registrable domain label (e.g., paypa1, instagrarn, vvellsfargo).
        if (
            brand in reg_label
            or brand in reg_label_norm
            or brand in reg_label_digraph
        ):
            return True

        if brand in host_normalized and host_lower != reg_lower:
            if re.search(boundary_pattern, host_normalized):
                return True

    return False


def extract_features(url: str) -> Dict[str, float]:
    """Extract a deterministic dict of lexical URL features."""
    raw = (url or "").strip()
    parsed, scheme = _parse_url(raw)

    if parsed is None:
        return {name: 0.0 for name in FEATURE_NAMES}

    has_dangerous_scheme = scheme in DANGEROUS_SCHEMES
    hostname = (parsed.hostname or "").lower()
    netloc = parsed.netloc or ""
    path = parsed.path or ""
    query = parsed.query or ""

    if has_dangerous_scheme:
        hostname = ""
        subdomain, registrable, tld = "", "", ""
    else:
        subdomain, registrable, tld = _split_domain(hostname)

    labels = [lbl for lbl in hostname.split(".") if lbl]
    longest_label_len = max((len(lbl) for lbl in labels), default=0)
    avg_label_len = sum(len(lbl) for lbl in labels) / len(labels) if labels else 0.0

    url_len = len(raw)
    host_len = len(hostname)
    path_len = len(path)
    query_len = len(query)

    digit_count = sum(ch.isdigit() for ch in raw)
    host_digit_count = sum(ch.isdigit() for ch in hostname)
    letter_count = sum(ch.isalpha() for ch in raw)
    special_char_count = sum(not ch.isalnum() for ch in raw)

    has_non_standard_port = False
    try:
        port = parsed.port
        if port is not None and port not in (80, 443):
            has_non_standard_port = True
    except ValueError:
        has_non_standard_port = True

    lower_raw = raw.lower()
    lower_host = hostname.lower()
    lower_path = unquote(path).lower()

    has_encoded_authority_or_path = bool(
        re.search(r"%2f|%40|%5c|%00", lower_raw)
        or lower_raw.count("%") >= 4
    )

    # Ignore leading "www" when counting subdomain depth.
    sub_parts = [p for p in subdomain.split(".") if p and p != "www"]
    subdomain_depth = len(sub_parts)

    keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_raw)
    host_keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_host)

    has_double_slash_path = "//" in path.lstrip("/") if path else False
    has_exec_ext = any(lower_path.endswith(ext) for ext in EXECUTABLE_EXTENSIONS)
    has_punycode = "xn--" in lower_host
    has_non_ascii = any(ord(ch) > 127 for ch in raw)
    is_shortener = registrable in URL_SHORTENERS or hostname in URL_SHORTENERS
    has_ip = _is_ip_host(hostname)
    brand_spoof = _is_brand_spoof(hostname, subdomain, registrable)

    has_at_symbol = "@" in netloc
    userinfo = netloc.split("@", 1)[0].lower() if has_at_symbol else ""
    if not brand_spoof and userinfo:
        brand_spoof = any(brand in userinfo for brand in BRAND_ROOTS)

    return {
        "url_length": float(url_len),
        "hostname_length": float(host_len),
        "path_length": float(path_len),
        "query_length": float(query_len),
        "longest_label_len": float(longest_label_len),
        "avg_label_len": float(avg_label_len),
        "dot_count": float(raw.count(".")),
        "hyphen_count": float(raw.count("-")),
        "hostname_hyphen_count": float(hostname.count("-")),
        "underscore_count": float(raw.count("_")),
        "slash_count": float(raw.count("/")),
        "question_count": float(raw.count("?")),
        "ampersand_count": float(raw.count("&")),
        "equal_count": float(raw.count("=")),
        "at_count": float(raw.count("@")),
        "percent_count": float(raw.count("%")),
        "tilde_count": float(raw.count("~")),
        "digit_count": float(digit_count),
        "hostname_digit_count": float(host_digit_count),
        "special_char_count": float(special_char_count),
        "digit_ratio": float(digit_count / url_len) if url_len else 0.0,
        "hostname_digit_ratio": float(host_digit_count / host_len) if host_len else 0.0,
        "letter_ratio": float(letter_count / url_len) if url_len else 0.0,
        "special_char_ratio": float(special_char_count / url_len) if url_len else 0.0,
        "uses_https": float(scheme == "https"),
        "has_dangerous_scheme": float(has_dangerous_scheme),
        "has_ip_address": float(has_ip),
        "has_at_symbol": float(has_at_symbol),
        "has_double_slash_path": float(has_double_slash_path),
        "has_non_standard_port": float(has_non_standard_port),
        "has_punycode": float(has_punycode),
        "has_suspicious_tld": float(tld in SUSPICIOUS_TLDS),
        "is_url_shortener": float(is_shortener),
        "has_executable_ext": float(has_exec_ext),
        "has_open_redirect_param": float(_has_open_redirect(query)),
        "has_encoded_authority_or_path": float(has_encoded_authority_or_path),
        "subdomain_depth": float(subdomain_depth),
        "suspicious_keyword_count": float(keyword_count),
        "suspicious_host_keyword_count": float(host_keyword_count),
        "brand_spoof_indicator": float(brand_spoof),
        "url_entropy": float(_shannon_entropy(lower_raw)),
        "hostname_entropy": float(_shannon_entropy(hostname)),
        "has_non_ascii": float(has_non_ascii),
    }


def extract_feature_matrix(urls: Iterable[str]) -> np.ndarray:
    """Convert an iterable of URL strings into a 2D numpy float array."""
    rows = []
    for url in urls:
        feats = extract_features(url)
        rows.append([feats[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)


def summarize_signals(url: str) -> List[str]:
    """Return human-readable risk signals derived from lexical features."""
    feats = extract_features(url)
    signals: List[str] = []

    if feats["has_dangerous_scheme"]:
        signals.append("Uses a dangerous URL scheme (e.g., javascript/data/file)")
    if feats["has_at_symbol"]:
        signals.append("Contains '@' userinfo authority trick")
    if feats["brand_spoof_indicator"]:
        signals.append("Possible brand impersonation or typosquatting in hostname")
    if feats["has_ip_address"]:
        signals.append("Uses raw or obfuscated IP address instead of a domain")
    if feats["has_punycode"]:
        signals.append("Uses punycode (xn--) internationalized domain label")
    if feats["has_non_ascii"]:
        signals.append("Contains non-ASCII characters (possible homograph)")
    if feats["has_executable_ext"]:
        signals.append("Links directly to an executable or script download")
    if feats["has_suspicious_tld"]:
        signals.append("Uses a frequently abused top-level domain (TLD)")
    if feats["is_url_shortener"]:
        signals.append("Uses a URL shortening service that hides the destination")
    if feats["has_open_redirect_param"]:
        signals.append("Contains an external redirect query parameter")
    if feats["has_double_slash_path"]:
        signals.append("Contains '//' inside the URL path")
    if feats["has_non_standard_port"]:
        signals.append("Uses a non-standard port")
    if feats["has_encoded_authority_or_path"]:
        signals.append("Contains suspicious percent-encoded characters")
    if feats["subdomain_depth"] >= 2:
        signals.append(f"Deep subdomain nesting (depth {int(feats['subdomain_depth'])})")
    if feats["suspicious_host_keyword_count"] >= 1:
        signals.append(
            f"Contains {int(feats['suspicious_host_keyword_count'])} security/urgency keyword(s) in hostname"
        )
    if feats["hostname_entropy"] >= 4.15:
        signals.append(f"High hostname entropy ({feats['hostname_entropy']:.2f})")
    if feats["url_length"] > 75:
        signals.append(f"Long URL ({int(feats['url_length'])} characters)")
    if not feats["uses_https"] and not feats["has_dangerous_scheme"]:
        signals.append("Does not use HTTPS")

    return signals


class URLFeatureExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn transformer converting URL strings to lexical feature vectors."""

    def __init__(self) -> None:
        self.feature_names_ = list(FEATURE_NAMES)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return extract_feature_matrix(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)


class URLNormalizer(BaseEstimator, TransformerMixin):
    """scikit-learn transformer normalizing URLs for text vectorization."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize_url(u) for u in X]
