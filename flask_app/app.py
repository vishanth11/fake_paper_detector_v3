"""
Fake Academic Paper Detector — Flask Web App
Run:  python flask_app/app.py
"""

import os, re, pickle
import numpy as np
from flask import Flask, request, jsonify, render_template
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# ── SignalFeatures must be defined here so pickle can deserialise the model ────
AI_SIGNALS = [
    r"\bit is worth noting\b", r"\bplays a pivotal role\b", r"\bin the realm of\b",
    r"\bfurthermore\b", r"\bmoreover\b", r"\bnevertheless\b", r"\bnotwithstanding\b",
    r"\bin conclusion\b", r"\bin summary\b", r"\bto summarize\b",
    r"\bin this (paper|study|work|article)\b",
    r"\bthe (proposed|presented|developed) (method|approach|framework|model|system)\b",
    r"\bstate-of-the-art\b", r"\bsignificant(ly)?\b", r"\bsubstantial(ly)?\b",
    r"\bcomprehensive\b", r"\brobust\b", r"\bnovel\b", r"\binnovative\b",
    r"\bchallenging\b", r"\bin recent years\b",
    r"\brapidly (evolving|growing|advancing)\b", r"\bwide(ly)? (used|adopted|applied)\b",
    r"\bthis (paper|study|work) (presents|proposes|introduces|describes|investigates)\b",
    r"\bexperimental results (show|demonstrate|indicate|suggest)\b",
    r"\bto the best of our knowledge\b", r"\bholds (great|significant|immense) promise\b",
    r"\bpave(s)? the way\b", r"\bright (direction|approach|track)\b",
]

HUMAN_SIGNALS = [
    r"\bwe (found|observed|noted|saw)\b", r"\bour (results|data|findings|analysis)\b",
    r"\binterestingly\b", r"\bunexpectedly\b", r"\bsurprisingly\b",
    r"\bwe (argue|suggest|hypothesize|believe|think)\b",
    r"\bit (seems|appears|looks like)\b", r"\bwhereas\b",
    r"\bhowever\b", r"\balthough\b",
]

class SignalFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return np.array([self._featurise(t) for t in X])
    @staticmethod
    def _featurise(text):
        t = text.lower(); words = t.split(); n_w = max(len(words), 1)
        sents = re.split(r'[.!?]+', t); n_s = max(len([s for s in sents if s.strip()]), 1)
        ai  = sum(1 for p in AI_SIGNALS    if re.search(p, t, re.I))
        hum = sum(1 for p in HUMAN_SIGNALS if re.search(p, t, re.I))
        uniq = len(set(words)) / n_w
        awl  = np.mean([len(w) for w in words]) if words else 0
        pas  = len(re.findall(r'\b(is|are|was|were|be|been|being)\s+\w+ed\b', t))
        hdg  = len(re.findall(r'\b(may|might|could|possibly|perhaps|likely|probably)\b', t))
        fp   = len(re.findall(r'\b(i|we|our|my)\b', t))
        con  = len(re.findall(r'\b(however|therefore|thus|hence|consequently|furthermore|moreover)\b', t))
        return [ai, hum, ai-hum, uniq, awl, n_w/n_s, pas/n_s, hdg/n_w, fp/n_w, con/n_s, len(text)]

# ── Load model ─────────────────────────────────────────────────────────────────
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "best_pipeline.pkl")

pipeline = None
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)
    print(f"Model loaded from {MODEL_PATH}")
else:
    print(f"WARNING: model not found at {MODEL_PATH} — run notebooks/eda_and_train.py first")


def analyse_text(text: str) -> dict:
    """Return prediction dict for a given text snippet."""
    if pipeline is None:
        return {"error": "Model not loaded. Run notebooks/eda_and_train.py first."}

    t = text.lower()
    words = t.split()
    n_w   = max(len(words), 1)

    ai_matches    = [p for p in AI_SIGNALS    if re.search(p, t, re.I)]
    human_matches = [p for p in HUMAN_SIGNALS if re.search(p, t, re.I)]

    prob     = pipeline.predict_proba([text])[0]
    pred     = int(pipeline.predict([text])[0])
    conf     = float(max(prob))
    is_ai    = pred == 1

    verdict  = "AI-GENERATED" if is_ai else "HUMAN-WRITTEN"
    colour   = "#e74c3c"       if is_ai else "#2ecc71"

    # Risk tier
    if conf >= 0.90:
        tier = "High Confidence"
    elif conf >= 0.70:
        tier = "Moderate Confidence"
    else:
        tier = "Low Confidence"

    return {
        "verdict":       verdict,
        "colour":        colour,
        "tier":          tier,
        "confidence":    round(conf * 100, 1),
        "prob_human":    round(float(prob[0]) * 100, 1),
        "prob_ai":       round(float(prob[1]) * 100, 1),
        "ai_signals":    len(ai_matches),
        "human_signals": len(human_matches),
        "word_count":    n_w,
        "char_count":    len(text),
        "is_ai":         is_ai,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if len(text) < 50:
        return jsonify({"error": "Please enter at least 50 characters."}), 400
    return jsonify(analyse_text(text))


if __name__ == "__main__":
    app.run(debug=True, port=5000)
