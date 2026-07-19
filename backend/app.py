"""
Spam / Scam Detection - Flask Backend
======================================
HOW TO RUN:
  1. Open terminal in VS Code
  2. cd backend
  3. pip install flask flask-cors scikit-learn pandas joblib numpy
  4. python app.py
  5. Visit http://localhost:5000/api/health to confirm it works
"""

import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

# ─── File Paths ───────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "myModel5.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "spam.tsv")

model = None


# ─── Train Model ─────────────────────────────────────────────────────────────
def train_and_save_model():
    """Train a fresh model from spam.tsv and save it."""
    if not os.path.exists(DATA_PATH):
        print(f"[ERROR] Data file not found: {DATA_PATH}")
        return None
    try:
        print("[INFO] Training model from spam.tsv ...")
        df = pd.read_csv(DATA_PATH, sep="\t")

        ham_df  = df[df["label"] == "ham"]
        spam_df = df[df["label"] == "spam"]

        # Balance classes
        min_size = min(len(ham_df), len(spam_df))
        ham_df   = ham_df.sample(min_size,  random_state=42)
        spam_df  = spam_df.sample(min_size, random_state=42)

        final_df = pd.concat([ham_df, spam_df], ignore_index=True)

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("svc",   SVC(C=1000, gamma="auto"))
        ])
        pipeline.fit(final_df["message"], final_df["label"])
        joblib.dump(pipeline, MODEL_PATH)
        print(f"[INFO] Model saved → {MODEL_PATH}")
        return pipeline

    except Exception as e:
        print(f"[ERROR] Training failed: {e}")
        return None


# ─── Load or Train ────────────────────────────────────────────────────────────
def load_or_train_model():
    """Load saved model; retrain if missing or corrupt."""
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            print(f"[INFO] Model loaded ✔  ({MODEL_PATH})")
            return
        except Exception as e:
            print(f"[WARNING] Load failed: {e}  → retraining ...")
    model = train_and_save_model()
    if model is None:
        print("[WARNING] No model available. /api/predict will return 500.")


load_or_train_model()


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """
    Health check.
    Open http://localhost:5000/api/health in browser to confirm server is running.
    """
    return jsonify({
        "status":       "ok",
        "model_loaded": model is not None
    }), 200


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Classify text as spam or ham.
    Body JSON: { "text": "your message", "algorithm": "Algo-1" }
    """
    if model is None:
        return jsonify({"error": "Model not loaded", "status": "error"}), 500

    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({"error": "Invalid or missing JSON body", "status": "error"}), 400

        text      = str(data.get("text", "")).strip()
        algorithm = str(data.get("algorithm", "Algo-1"))

        if not text:
            return jsonify({"error": "text field is required", "status": "error"}), 400

        prediction = model.predict([text])[0]

        confidence = None
        if hasattr(model, "decision_function"):
            confidence = float(model.decision_function([text])[0])

        return jsonify({
            "text":       text,
            "algorithm":  algorithm,
            "prediction": prediction,
            "confidence": confidence,
            "status":     "success"
        }), 200

    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500


@app.route("/api/demo", methods=["GET"])
def demo():
    """Quick demo — returns prediction for a sample spam message."""
    sample = "Congratulations! You have won a FREE prize. Click now to claim it!"

    if model is None:
        return jsonify({
            "text": sample, "algorithm": "demo",
            "prediction": "spam", "confidence": 0.5, "status": "demo"
        }), 200

    try:
        pred       = model.predict([sample])[0]
        confidence = float(model.decision_function([sample])[0]) \
                     if hasattr(model, "decision_function") else None
        return jsonify({
            "text": sample, "algorithm": "demo",
            "prediction": pred, "confidence": confidence, "status": "success"
        }), 200
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  SPD Flask Backend")
    print("  http://localhost:5000/api/health")
    print("  Open index.html with Live Server (port 5501)")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
