"""
train_model.py
--------------
Trains an improved phishing-detection model that combines:
  1. TF-IDF text features   (what the original model used)
  2. Engineered URL features (new — 28 numerical signals)

Models trained:
  - Logistic Regression  (baseline, same as original)
  - Random Forest         (usually better for mixed features)

The best model + vectorizer + feature list are saved to the Dataset/ folder
so that app.py can load them at startup.

Usage:
    python train_model.py
"""

import os
import pickle
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from features import extract_features, FEATURE_NAMES

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join("Dataset", "phishing_site_urls.csv")
OUTPUT_DIR = "Dataset"

MODEL_PATH = os.path.join(OUTPUT_DIR, "phishing_v2.pkl")
VECTORIZER_PATH = os.path.join(OUTPUT_DIR, "vectorizer_v2.pkl")
FEATURE_NAMES_PATH = os.path.join(OUTPUT_DIR, "feature_names_v2.pkl")


def clean_url(url: str) -> str:
    """Strip scheme + www. — same logic as the original notebook."""
    import re
    return re.sub(r"^https?://(www\.)?", "", str(url))


def build_engineered_features(urls: pd.Series) -> np.ndarray:
    """Extract the 28 numerical features for every URL in the Series."""
    print(f"  Extracting {len(FEATURE_NAMES)} engineered features for "
          f"{len(urls):,} URLs ...")
    t0 = time.time()
    rows = []
    for url in urls:
        feat = extract_features(str(url))
        rows.append([feat[name] for name in FEATURE_NAMES])
    arr = np.array(rows, dtype=np.float64)
    print(f"  Done in {time.time() - t0:.1f}s  ->  shape {arr.shape}")
    return arr


def main():
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print("\n[1/6] Loading dataset ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Rows: {len(df):,}  |  Columns: {list(df.columns)}")
    print(f"  Label distribution:\n{df['Label'].value_counts().to_string()}\n")

    X_raw = df["URL"]
    y = df["Label"]

    # ------------------------------------------------------------------
    # 2. Text features  (TF-IDF on cleaned URL tokens)
    # ------------------------------------------------------------------
    print("[2/6] Building TF-IDF features ...")
    X_cleaned = X_raw.apply(clean_url)

    tfidf = TfidfVectorizer(
        analyzer="char_wb",   # character n-grams -- catches token fragments
        ngram_range=(3, 5),   # tri- to penta-grams
        max_features=75_000,  # cap vocabulary size for speed
    )
    X_tfidf = tfidf.fit_transform(X_cleaned)
    print(f"  TF-IDF shape: {X_tfidf.shape}")

    # ------------------------------------------------------------------
    # 3. Engineered features
    # ------------------------------------------------------------------
    print("[3/6] Building engineered features ...")
    X_eng = build_engineered_features(X_raw)

    # ------------------------------------------------------------------
    # 4. Combine
    # ------------------------------------------------------------------
    print("[4/6] Combining feature matrices ...")
    X_combined = hstack([X_tfidf, csr_matrix(X_eng)])
    print(f"  Combined shape: {X_combined.shape}")

    # ------------------------------------------------------------------
    # 5. Train & evaluate
    # ------------------------------------------------------------------
    print("[5/6] Training models with 3-fold stratified CV ...\n")

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",   # handles class imbalance
            solver="saga",
            n_jobs=1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=50,
            max_depth=15,
            class_weight="balanced",   # handles class imbalance
            n_jobs=1,
            random_state=42,
        ),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    best_name, best_score, best_model = None, -1, None

    for name, clf in models.items():
        print(f"  Training {name} ...")
        t0 = time.time()
        scores = cross_val_score(clf, X_combined, y, cv=cv,
                                 scoring="f1_macro", n_jobs=-1)
        elapsed = time.time() - t0
        mean_f1 = scores.mean()
        print(f"    CV F1-macro: {mean_f1:.4f}  (+/-{scores.std():.4f})  "
              f"[{elapsed:.1f}s]")

        if mean_f1 > best_score:
            best_name, best_score, best_model = name, mean_f1, clf

    print(f"\n  [*] Best model: {best_name}  (F1-macro = {best_score:.4f})")

    # Retrain best model on full data
    print(f"\n  Fitting {best_name} on the full dataset ...")
    best_model.fit(X_combined, y)

    # Quick sanity check on training data
    y_pred = best_model.predict(X_combined)
    print("\n  Classification report (training set -- expect near-perfect):")
    print(classification_report(y, y_pred, target_names=["bad", "good"]))

    # ------------------------------------------------------------------
    # 6. Save artefacts
    # ------------------------------------------------------------------
    print("[6/6] Saving model artefacts ...")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    print(f"  [OK] Model        -> {MODEL_PATH}")

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(tfidf, f)
    print(f"  [OK] Vectorizer   -> {VECTORIZER_PATH}")

    with open(FEATURE_NAMES_PATH, "wb") as f:
        pickle.dump(FEATURE_NAMES, f)
    print(f"  [OK] Feature list -> {FEATURE_NAMES_PATH}")

    print("\nDone!  Update app.py paths to the _v2 files to use the new model.\n")


if __name__ == "__main__":
    main()
