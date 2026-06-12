"""
Fake Academic Paper Detector — EDA & Training
Uses the Kaggle AIGTxt dataset (Human-Generated vs ChatGPT-Generated scientific text).
Run from the project root:  python notebooks/eda_and_train.py
"""

import os, re, warnings, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA   = os.path.join(ROOT, "data",   "papers.csv")
OUTDIR = os.path.join(ROOT, "outputs", "visualizations")
MODDIR = os.path.join(ROOT, "models")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(MODDIR, exist_ok=True)

# ── ChatGPT linguistic signals (tuned to the AIGTxt corpus) ───────────────────
AI_SIGNALS = [
    r"\bit is worth noting\b",
    r"\bplays a pivotal role\b",
    r"\bin the realm of\b",
    r"\bfurthermore\b",
    r"\bmoreover\b",
    r"\bnevertheless\b",
    r"\bnotwithstanding\b",
    r"\bin conclusion\b",
    r"\bin summary\b",
    r"\bto summarize\b",
    r"\bin this (paper|study|work|article)\b",
    r"\bthe (proposed|presented|developed) (method|approach|framework|model|system)\b",
    r"\bstate-of-the-art\b",
    r"\bsignificant(ly)?\b",
    r"\bsubstantial(ly)?\b",
    r"\bcomprehensive\b",
    r"\brobust\b",
    r"\bnovel\b",
    r"\binnovative\b",
    r"\bchallenging\b",
    r"\bin recent years\b",
    r"\brapidly (evolving|growing|advancing)\b",
    r"\bwide(ly)? (used|adopted|applied)\b",
    r"\bthis (paper|study|work) (presents|proposes|introduces|describes|investigates)\b",
    r"\bexperimental results (show|demonstrate|indicate|suggest)\b",
    r"\bto the best of our knowledge\b",
    r"\bholds (great|significant|immense) promise\b",
    r"\bpave(s)? the way\b",
    r"\bright (direction|approach|track)\b",
]

HUMAN_SIGNALS = [
    r"\bwe (found|observed|noted|saw)\b",
    r"\bour (results|data|findings|analysis)\b",
    r"\binterestingly\b",
    r"\bunexpectedly\b",
    r"\bsurprisingly\b",
    r"\bwe (argue|suggest|hypothesize|believe|think)\b",
    r"\bit (seems|appears|looks like)\b",
    r"\bwhereas\b",
    r"\bhowever\b",
    r"\balthough\b",
]


# ── Feature transformer ────────────────────────────────────────────────────────
class SignalFeatures(BaseEstimator, TransformerMixin):
    """Hand-crafted numeric features based on writing-style signals."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([self._featurise(t) for t in X])

    @staticmethod
    def _featurise(text: str) -> list:
        t = text.lower()
        words  = t.split()
        n_w    = max(len(words), 1)
        sents  = re.split(r'[.!?]+', t)
        n_s    = max(len([s for s in sents if s.strip()]), 1)

        ai_hits    = sum(1 for p in AI_SIGNALS    if re.search(p, t, re.I))
        human_hits = sum(1 for p in HUMAN_SIGNALS if re.search(p, t, re.I))

        unique_ratio  = len(set(words)) / n_w
        avg_word_len  = np.mean([len(w) for w in words]) if words else 0
        avg_sent_len  = n_w / n_s
        passive_count = len(re.findall(
            r'\b(is|are|was|were|be|been|being)\s+\w+ed\b', t))
        hedge_count   = len(re.findall(
            r'\b(may|might|could|possibly|perhaps|likely|probably)\b', t))
        first_person  = len(re.findall(r'\b(i|we|our|my)\b', t))
        list_count    = len(re.findall(r'\b(first(ly)?|second(ly)?|third(ly)?|finally)\b', t))
        connector_cnt = len(re.findall(
            r'\b(however|therefore|thus|hence|consequently|furthermore|moreover)\b', t))

        return [
            ai_hits, human_hits, ai_hits - human_hits,
            unique_ratio, avg_word_len, avg_sent_len,
            passive_count / n_s, hedge_count / n_w,
            first_person / n_w, list_count / n_s,
            connector_cnt / n_s, len(text),
        ]


# ── Load data ──────────────────────────────────────────────────────────────────
print("Loading dataset …")
df = pd.read_csv(DATA)
df = df.dropna(subset=["text"]).reset_index(drop=True)
print(f"  {len(df):,} rows  |  label 0 = human, 1 = AI")
print(df["label"].value_counts())

# ══════════════════════════════════════════════════════════════════════════════
# 1. CLASS DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 4))
counts = df["label"].value_counts().sort_index()
bars = ax.bar(["Human-Written (0)", "AI-Generated (1)"], counts.values,
              color=["#2ecc71", "#e74c3c"], edgecolor="white", width=0.5)
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 30,
            f"{b.get_height():,}", ha="center", fontsize=11, fontweight="bold")
ax.set_title("Class Distribution — AIGTxt Kaggle Dataset", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of Samples")
ax.set_ylim(0, counts.max() * 1.15)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz1_class_distribution.png"), dpi=150)
plt.close()
print("  viz1 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 2. DOMAIN DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
domain_counts = df[df["label"]==0]["domain"].value_counts()
fig, ax = plt.subplots(figsize=(10, 5))
domain_counts.plot(kind="barh", ax=ax, color="#3498db")
ax.set_title("Samples per Scientific Domain (Human texts)", fontsize=13, fontweight="bold")
ax.set_xlabel("Count")
ax.invert_yaxis()
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz2_domain_distribution.png"), dpi=150)
plt.close()
print("  viz2 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 3. WORD CLOUDS
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, lbl, title, color in zip(
        axes, [0, 1],
        ["Human-Written Text", "ChatGPT-Generated Text"],
        ["Greens", "Reds"]):
    corpus = " ".join(df[df["label"]==lbl]["text"].dropna().tolist())
    wc = WordCloud(width=600, height=300, background_color="white",
                   colormap=color, max_words=120).generate(corpus)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
plt.suptitle("Most Frequent Words by Class", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz3_wordclouds.png"), dpi=150)
plt.close()
print("  viz3 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 4. TEXT LENGTH DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════
df["text_len"] = df["text"].str.len()
fig, ax = plt.subplots(figsize=(8, 4))
for lbl, color, name in [(0, "#2ecc71", "Human"), (1, "#e74c3c", "AI")]:
    sub = df[df["label"]==lbl]["text_len"]
    ax.hist(sub, bins=50, alpha=0.6, color=color, label=f"{name} (μ={sub.mean():.0f})")
ax.set_xlabel("Character Count")
ax.set_ylabel("Frequency")
ax.set_title("Text Length Distribution by Class", fontsize=13, fontweight="bold")
ax.legend()
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz4_text_length.png"), dpi=150)
plt.close()
print("  viz4 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 5. AI vs HUMAN SIGNAL COUNTS
# ══════════════════════════════════════════════════════════════════════════════
sf = SignalFeatures()
feats = sf.transform(df["text"].tolist())
df["ai_hits"]    = feats[:, 0]
df["human_hits"] = feats[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col, title, color in zip(
        axes,
        ["ai_hits", "human_hits"],
        ["AI-Signal Hits per Text", "Human-Signal Hits per Text"],
        ["#e74c3c", "#2ecc71"]):
    for lbl, alpha, name in [(0, 0.6, "Human"), (1, 0.9, "AI")]:
        ax.hist(df[df["label"]==lbl][col], bins=20, alpha=alpha,
                color=color if lbl==1 else "#95a5a6", label=name)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Hit count")
    ax.legend()
    sns.despine(ax=ax)
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz5_signal_hits.png"), dpi=150)
plt.close()
print("  viz5 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 6. TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════════
print("\nTraining models …")
X = df["text"].tolist()
y = df["label"].tolist()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

def build_pipeline(clf):
    return Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2), max_features=8000,
                sublinear_tf=True, min_df=2)),
            ("signals", Pipeline([
                ("sf", SignalFeatures()),
                ("sc", StandardScaler()),
            ])),
        ])),
        ("clf", clf),
    ])

candidates = {
    "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
    "RandomForest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "GradientBoosting":   GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
}

results = {}
for name, clf in candidates.items():
    pipe = build_pipeline(clf)
    cv   = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1", n_jobs=-1)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    results[name] = {"pipe": pipe, "cv_f1": cv.mean(), "auc": auc, "y_pred": y_pred, "y_prob": y_prob}
    print(f"  {name:25s}  CV-F1={cv.mean():.4f}  AUC={auc:.4f}")

best_name = max(results, key=lambda n: results[n]["auc"])
best      = results[best_name]
print(f"\nBest model: {best_name}")
print(classification_report(y_test, best["y_pred"], target_names=["Human", "AI-Generated"]))

# Per-domain accuracy
X_test_df = pd.DataFrame({"text": X_test, "label": y_test,
                           "pred": best["y_pred"],
                           "domain": df.loc[df["text"].isin(X_test), "domain"].values[:len(X_test)]})
print("\nPer-domain accuracy:")
for dom, grp in X_test_df.groupby("domain"):
    acc = (grp["label"] == grp["pred"]).mean()
    print(f"  {dom:50s}  {acc:.2%}  (n={len(grp)})")

# ══════════════════════════════════════════════════════════════════════════════
# 7. CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════
cm = confusion_matrix(y_test, best["y_pred"])
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Human", "AI"], yticklabels=["Human", "AI"], ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz6_confusion_matrix.png"), dpi=150)
plt.close()
print("  viz6 saved")

# ══════════════════════════════════════════════════════════════════════════════
# 8. ROC CURVE
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 5))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")
ax.plot([0,1],[0,1],"k--", linewidth=0.8)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — All Models", fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
sns.despine()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "viz7_roc_curves.png"), dpi=150)
plt.close()
print("  viz7 saved")

# ── Save best pipeline ─────────────────────────────────────────────────────────
model_path = os.path.join(MODDIR, "best_pipeline.pkl")
with open(model_path, "wb") as f:
    pickle.dump(best["pipe"], f)
print(f"\nModel saved → {model_path}")
print("Done ✓")
