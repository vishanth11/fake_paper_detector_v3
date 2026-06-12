"""
Fake Academic Paper Detector — Gradio App for HuggingFace Spaces
"""

import os, re, pickle
import numpy as np
import gradio as gr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "models/best_pipeline.pkl"
DATA_PATH  = "data/papers.csv"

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
    r"\bpave(s)? the way\b",
]
HUMAN_SIGNALS = [
    r"\bwe (found|observed|noted|saw)\b", r"\bour (results|data|findings|analysis)\b",
    r"\binterestingly\b", r"\bunexpectedly\b", r"\bsurprisingly\b",
    r"\bwe (argue|suggest|hypothesize|believe|think)\b",
    r"\bit (seems|appears|looks like)\b", r"\bwhereas\b", r"\bhowever\b", r"\balthough\b",
]

class SignalFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X): return np.array([self._f(t) for t in X])
    @staticmethod
    def _f(text):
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

_pipeline = None

def _load_or_train():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _pipeline = pickle.load(f)
        return _pipeline
    import pandas as pd
    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    df   = pd.read_csv(DATA_PATH).dropna(subset=["text"])
    X, y = df["text"].tolist(), df["label"].tolist()
    pipe = Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=6000,
                                     sublinear_tf=True, min_df=2)),
            ("signals", Pipeline([("sf", SignalFeatures()), ("sc", StandardScaler())])),
        ])),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ])
    pipe.fit(X, y)
    os.makedirs("models", exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)
    _pipeline = pipe
    return _pipeline

def predict(text: str) -> str:
    text = (text or "").strip()
    if len(text) < 50:
        return "⚠️ Please enter at least 50 characters."
    pipe = _load_or_train()
    prob = pipe.predict_proba([text])[0]
    pred = int(pipe.predict([text])[0])
    conf = float(max(prob))
    t = text.lower()
    ai_hits  = sum(1 for p in AI_SIGNALS    if re.search(p, t, re.I))
    hum_hits = sum(1 for p in HUMAN_SIGNALS if re.search(p, t, re.I))
    verdict = "🤖 AI-GENERATED" if pred == 1 else "✍️ HUMAN-WRITTEN"
    tier    = "High Confidence" if conf >= 0.90 else ("Moderate Confidence" if conf >= 0.70 else "Low Confidence")
    return f"""## {verdict}

| Metric | Value |
|--------|-------|
| **Verdict** | {verdict} |
| **Confidence** | {conf*100:.1f}% — {tier} |
| **P(Human)** | {prob[0]*100:.1f}% |
| **P(AI-Generated)** | {prob[1]*100:.1f}% |
| **AI-style signals found** | {ai_hits} |
| **Human-style signals found** | {hum_hits} |
| **Word count** | {len(text.split())} |

---
*Trained on the AIGTxt Kaggle dataset — 7,214 paragraphs across 10 scientific domains.*"""

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        lines=10,
        placeholder="Paste a scientific abstract or paragraph here…",
        label="Input Text",
    ),
    outputs=gr.Markdown(label="Detection Result"),
    title="🔬 Fake Academic Paper Detector",
    description=(
        "Detects whether a scientific text was written by a **human** or generated by **ChatGPT**. "
        "Trained on the AIGTxt Kaggle dataset — 7,214 paragraphs across 10 scientific domains."
    ),
    examples=[
        ["The proposed framework leverages state-of-the-art transformer architectures to achieve significant improvements. Furthermore, our comprehensive experimental results demonstrate that the model outperforms existing approaches, paving the way for future research in this realm."],
        ["We found that the mutation rate varied significantly across populations, which was unexpected given prior work. Interestingly, samples collected in winter showed higher variance. Although our dataset is limited, the trend warrants further investigation."],
    ],
    theme=gr.themes.Soft(),
    cache_examples=False,   # ← prevents startup crash on HuggingFace
)

demo.launch(
    server_name="0.0.0.0",  # ← required for HuggingFace Spaces
    ssr_mode=False,          # ← fixes the SSR 500 error you saw
)
