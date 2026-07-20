"""
features.py
-----------
Extracts hand-crafted numerical features from a raw URL string.
These features capture structural patterns that distinguish phishing
URLs from legitimate ones far better than raw text alone.
"""

import math
import re
from urllib.parse import urlparse

# Words that commonly appear in phishing URLs
SUSPICIOUS_WORDS = [
    "login", "verify", "account", "secure", "update", "confirm",
    "bank", "paypal", "signin", "webscr", "ebayisapi", "submit",
    "password", "suspend", "alert", "billing", "locked", "expire",
    "notification", "validation", "authenticate", "wallet",
]


def _entropy(text: str) -> float:
    """Shannon entropy of a string – higher values ≈ more random / encoded."""
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def _has_ip(url: str) -> int:
    """1 if the URL contains a raw IPv4 address, 0 otherwise."""
    ipv4 = re.compile(
        r"(?:^|[/\.@])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?:[/:\?#]|$)"
    )
    return 1 if ipv4.search(url) else 0


def extract_features(url: str) -> dict:
    """
    Given a *raw* URL string, return a dict of engineered features.

    The features are intentionally cheap to compute so they can run
    at prediction time inside the Flask app without noticeable latency.
    """
    url_lower = url.lower()

    # ---- Parse the URL ---------------------------------------------------
    # Add scheme if missing so urlparse works correctly
    parseable = url if url.startswith(("http://", "https://")) else f"http://{url}"
    try:
        parsed = urlparse(parseable)
        hostname = parsed.hostname or ""
        path = parsed.path or ""
        query = parsed.query or ""
    except (ValueError, UnicodeError):
        # Some URLs have invalid IPv6 brackets or encoding — gracefully degrade
        hostname = ""
        path = ""
        query = ""

    # ---- Length features --------------------------------------------------
    url_length = len(url)
    hostname_length = len(hostname)
    path_length = len(path)
    query_length = len(query)

    # ---- Count features ---------------------------------------------------
    num_dots = url.count(".")
    num_hyphens = url.count("-")
    num_underscores = url.count("_")
    num_slashes = url.count("/")
    num_question_marks = url.count("?")
    num_equals = url.count("=")
    num_at = url.count("@")
    num_ampersand = url.count("&")
    num_percent = url.count("%")
    num_hash = url.count("#")
    num_digits = sum(c.isdigit() for c in url)
    num_letters = sum(c.isalpha() for c in url)
    num_subdomains = hostname.count(".") if hostname else 0

    # ---- Ratio features ---------------------------------------------------
    digit_ratio = num_digits / url_length if url_length else 0.0
    letter_ratio = num_letters / url_length if url_length else 0.0
    special_ratio = 1.0 - digit_ratio - letter_ratio

    # ---- Boolean features -------------------------------------------------
    has_https = 1 if url_lower.startswith("https") else 0
    has_ip = _has_ip(url)
    has_at_sign = 1 if num_at > 0 else 0
    has_double_slash_redirect = 1 if "//" in url[8:] else 0  # after scheme

    # ---- Suspicious-word features -----------------------------------------
    suspicious_word_count = sum(
        1 for w in SUSPICIOUS_WORDS if w in url_lower
    )
    has_suspicious_word = 1 if suspicious_word_count > 0 else 0

    # ---- Entropy ----------------------------------------------------------
    url_entropy = _entropy(url)
    hostname_entropy = _entropy(hostname)

    return {
        "url_length": url_length,
        "hostname_length": hostname_length,
        "path_length": path_length,
        "query_length": query_length,
        "num_dots": num_dots,
        "num_hyphens": num_hyphens,
        "num_underscores": num_underscores,
        "num_slashes": num_slashes,
        "num_question_marks": num_question_marks,
        "num_equals": num_equals,
        "num_at": num_at,
        "num_ampersand": num_ampersand,
        "num_percent": num_percent,
        "num_hash": num_hash,
        "num_digits": num_digits,
        "num_letters": num_letters,
        "num_subdomains": num_subdomains,
        "digit_ratio": digit_ratio,
        "letter_ratio": letter_ratio,
        "special_ratio": special_ratio,
        "has_https": has_https,
        "has_ip": has_ip,
        "has_at_sign": has_at_sign,
        "has_double_slash_redirect": has_double_slash_redirect,
        "suspicious_word_count": suspicious_word_count,
        "has_suspicious_word": has_suspicious_word,
        "url_entropy": url_entropy,
        "hostname_entropy": hostname_entropy,
    }


# Ordered list of feature names — must match at train AND predict time
FEATURE_NAMES = list(extract_features("http://example.com").keys())
