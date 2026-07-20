# Phishing Website Detection System 🎣🛡️

An advanced Machine Learning web application designed to detect malicious phishing URLs in real-time. This project combines Natural Language Processing (TF-IDF) with engineered heuristic features to provide highly accurate predictions.

## 🌟 Features

- **Dual-Layer Machine Learning Pipeline:** 
  - **Textual Analysis:** Extracts character n-grams using TF-IDF to identify suspicious text patterns.
  - **Heuristic Engineering:** Calculates 28 custom numerical features (e.g., entropy, symbol ratios, suspicious word counts, IP presence).
- **Fast Web Interface:** Built with Flask, featuring a responsive, modern UI for quick URL scanning.
- **RESTful API:** Provides an `/api/check` endpoint for programmatic access.
- **Trusted Domain Whitelist:** Reduces false positives by instantly clearing known safe domains (e.g., google.com, apple.com).
- **Robust Security:** Includes rate limiting (Flask-Limiter) and CSRF protection (Flask-WTF).

---

## 🏗️ Architecture overview

The prediction system relies on an ensemble `RandomForestClassifier` trained on a dataset of over 500,000 URLs. 

1. **Input:** User submits a URL string.
2. **Preprocessing:** Scheme formatting and domain extraction.
3. **Whitelist Check:** Instantly flags top-tier global domains as secure to avoid false positives.
4. **Feature Extraction:**
   - **TF-IDF Vectorizer:** Creates a sparse matrix of char-based n-grams.
   - **Custom Feature Extractor:** Computes length ratios, special character counts, and Shannon entropy for both the full URL and the hostname.
5. **Prediction:** The vectors are combined and fed into the Random Forest model, which returns a binary classification and a confidence probability.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Git

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/phishing-website-detection.git
cd "phishing website detection system"
```

### 2. Set up a virtual environment (Recommended)

**Windows:**
```cmd
python -m venv env
env\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv env
source env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

To run the Flask application locally:

```bash
python app.py
```

The web app will be available at: [http://127.0.0.1:5000](http://127.0.0.1:5000)

---

## 🐳 Docker Deployment

To make deployment seamless, this project is fully containerized.

Ensure you have [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/) installed.

1. Build and run the container:
   ```bash
   docker-compose up -d --build
   ```
2. The app is now running at `http://localhost:5000`.
3. To stop the container:
   ```bash
   docker-compose down
   ```

---

## 🧠 Model Training

If you want to retrain the model with new data or test different hyperparameters:

1. Ensure you have the dataset `Dataset/phishing_site_urls.csv`.
2. Run the training script:
   ```bash
   python train_model.py
   ```
3. The script will automatically train a Logistic Regression and a Random Forest model using 3-fold cross-validation. It saves the highest performing model, the vectorizer, and the feature list directly to the `Dataset/` folder.
4. The web app (`app.py`) will automatically load the new `_v2` model artifacts on the next startup.

---

## 🧪 Testing

The project includes an automated test suite utilizing `pytest`.

To run the tests:
1. Ensure `pytest` is installed (`pip install pytest`).
2. Run the command:
   ```bash
   pytest tests/
   ```
This will test the Flask API endpoints, routing logic, and the URL feature extraction heuristics.

---

## 📡 API Usage

You can interact with the detection model programmatically using the JSON API.

**Endpoint:** `POST /api/check`

**Request:**
```bash
curl -X POST http://127.0.0.1:5000/api/check \
     -H "Content-Type: application/json" \
     -d '{"url": "http://secure-login-paypal-update.com"}'
```

**Response:**
```json
{
  "url": "http://secure-login-paypal-update.com",
  "prediction": "bad",
  "is_phishing": true,
  "confidence": 98.4,
  "model_version": "v2"
}
```

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
