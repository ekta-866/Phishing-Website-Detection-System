"""
app.py
------
Flask web application for phishing website detection.

Supports two model generations:
  v1  – TF-IDF only  (original model)
  v2  – TF-IDF + 28 engineered features  (improved model)

If the v2 artefacts exist in Dataset/, the app uses them automatically.
Otherwise it falls back to the original v1 model.
"""

import os
import re
import logging
import pickle

import numpy as np
from scipy.sparse import hstack, csr_matrix

from flask import Flask, render_template, request, jsonify
from flask_wtf import CSRFProtect
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App initialisation
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "FLASK_SECRET_KEY",
    "change-me-in-production-use-a-long-random-string",
)

csrf = CSRFProtect(app)
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://",
)

# ---------------------------------------------------------------------------
# Model loading — auto-detect v2 (improved) or fall back to v1 (original)
# ---------------------------------------------------------------------------
V2_MODEL_PATH = os.path.join("Dataset", "phishing_v2.pkl")
V2_VECTORIZER_PATH = os.path.join("Dataset", "vectorizer_v2.pkl")
V2_FEATURES_PATH = os.path.join("Dataset", "feature_names_v2.pkl")

V1_MODEL_PATH = os.path.join("Dataset", "phishing.pkl")
V1_VECTORIZER_PATH = os.path.join("Dataset", "vectorizer.pkl")

USE_V2 = all(
    os.path.exists(p) for p in [V2_MODEL_PATH, V2_VECTORIZER_PATH, V2_FEATURES_PATH]
)

if USE_V2:
    logger.info("Loading v2 model (TF-IDF + engineered features) …")
    with open(V2_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(V2_VECTORIZER_PATH, "rb") as f:
        vector = pickle.load(f)
    with open(V2_FEATURES_PATH, "rb") as f:
        feature_names = pickle.load(f)
    # Import the feature extractor
    from features import extract_features
    logger.info("v2 model loaded  (%d engineered features)", len(feature_names))
else:
    logger.info("v2 artefacts not found — falling back to v1 model …")
    with open(V1_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(V1_VECTORIZER_PATH, "rb") as f:
        vector = pickle.load(f)
    feature_names = None
    logger.info("v1 model loaded")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
MAX_URL_LENGTH = 2048

# A set of known safe domains to prevent false positives on major websites.
# Note: We do not whitelist all subdomains (e.g. docs.google.com) since
# attackers often abuse user-generated content platforms.
TRUSTED_DOMAINS = {
    "google.com", "www.google.com",
    "youtube.com", "www.youtube.com",
    "facebook.com", "www.facebook.com",
    "twitter.com", "www.twitter.com",
    "x.com", "www.x.com",
    "instagram.com", "www.instagram.com",
    "linkedin.com", "www.linkedin.com",
    "apple.com", "www.apple.com",
    "microsoft.com", "www.microsoft.com",
    "github.com", "www.github.com",
    "amazon.com", "www.amazon.com",
    "netflix.com", "www.netflix.com",
    "wikipedia.org", "en.wikipedia.org", "www.wikipedia.org",
    "yahoo.com", "www.yahoo.com",
    "reddit.com", "www.reddit.com"
}


def clean_url(raw_url: str) -> str:
    """Strip the scheme and optional www. prefix."""
    return re.sub(r"^https?://(www\.)?", "", raw_url)


def validate_url(raw_url: str) -> str | None:
    """Return an error message if the URL is obviously invalid."""
    if not raw_url or not raw_url.strip():
        return "Please enter a URL to check."
    if len(raw_url) > MAX_URL_LENGTH:
        return f"URL is too long (max {MAX_URL_LENGTH} characters)."
    return None


def predict_url(raw_url: str) -> tuple[str, float]:
    """
    Run the model on a single URL.

    Returns
    -------
    label : str   – "bad" or "good"
    confidence : float  – probability of the predicted class (0–1)
    """
    if not raw_url.startswith("http://") and not raw_url.startswith("https://"):
        raw_url = "https://" + raw_url
        
    # Whitelist check for known trusted domains
    try:
        from urllib.parse import urlparse
        hostname = urlparse(raw_url).hostname
        if hostname and hostname.lower() in TRUSTED_DOMAINS:
            return "good", 1.0
    except Exception:
        pass

    cleaned = clean_url(raw_url)

    # TF-IDF features
    X_tfidf = vector.transform([cleaned])

    if USE_V2 and feature_names is not None:
        # Engineered features
        feat = extract_features(raw_url)
        X_eng = np.array([[feat[n] for n in feature_names]], dtype=np.float64)
        X = hstack([X_tfidf, csr_matrix(X_eng)])
    else:
        X = X_tfidf

    label = model.predict(X)[0]

    # Confidence score (probability)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        confidence = float(max(proba))
    else:
        confidence = 1.0  # model doesn't support probabilities

    return label, confidence


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
@limiter.limit("30 per minute")
def index():
    predict_msg = None
    error = None
    checked_url = None
    confidence = None
    is_phishing = None

    if request.method == "POST":
        raw_url = request.form.get("url", "").strip()
        checked_url = raw_url
        error = validate_url(raw_url)

        if error is None:
            try:
                label, conf = predict_url(raw_url)
                confidence = round(conf * 100, 1)

                if label == "bad":
                    is_phishing = True
                    predict_msg = f"This is a Phishing Website !! ({confidence}% confidence)"
                elif label == "good":
                    is_phishing = False
                    predict_msg = f"This is a healthy and good website !! ({confidence}% confidence)"
                else:
                    predict_msg = "Something went wrong!!"

            except Exception:
                logger.exception("Prediction failed for URL: %s", raw_url)
                error = "An error occurred while analysing the URL. Please try again."

    return render_template(
        "index.html",
        predict=predict_msg,
        error=error,
        checked_url=checked_url,
        is_phishing=is_phishing,
        confidence=confidence,
        model_version="v2" if USE_V2 else "v1",
    )


# ---------------------------------------------------------------------------
# API endpoint  (JSON, for programmatic use)
# ---------------------------------------------------------------------------
@app.route("/api/check", methods=["POST"])
@csrf.exempt  # API clients send a token in a different way
@limiter.limit("60 per minute")
def api_check():
    data = request.get_json(silent=True) or {}
    raw_url = (data.get("url") or "").strip()

    error = validate_url(raw_url)
    if error:
        return jsonify({"error": error}), 400

    try:
        label, conf = predict_url(raw_url)
        return jsonify({
            "url": raw_url,
            "prediction": label,
            "is_phishing": label == "bad",
            "confidence": round(conf * 100, 1),
            "model_version": "v2" if USE_V2 else "v1",
        })
    except Exception:
        logger.exception("API prediction failed for URL: %s", raw_url)
        return jsonify({"error": "Prediction failed."}), 500


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug_mode)