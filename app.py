"""Live Interactive Multi-Class News Article Classifier (FlipItNews NLP)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "flipitnews-data.csv"
OUTPUTS_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="FlipItNews Multi-Class NLP Classifier",
    page_icon="📰",
    layout="wide",
)


@st.cache_resource
def train_news_classifier():
    df = pd.read_csv(DATA_CSV)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["Article"].astype(str),
        df["Category"].astype(str),
        test_size=0.25,
        random_state=42,
        stratify=df["Category"],
    )
    vec = TfidfVectorizer(stop_words="english", max_features=12000)
    X_tr_v = vec.fit_transform(X_tr)
    X_te_v = vec.transform(X_te)
    clf = MultinomialNB().fit(X_tr_v, y_tr)
    acc = float(accuracy_score(y_te, clf.predict(X_te_v)))
    return df, vec, clf, acc


df, vec, clf, acc = train_news_classifier()
st.title("FlipItNews Multi-Class Financial & News NLP Classifier")
st.caption("TF-IDF Vectorization + Multinomial Naive Bayes · Real-Time Article Category Scoring")

k1, k2, k3 = st.columns(3)
k1.metric("Corpus Articles", f"{len(df):,}")
k2.metric("Target Verticals", f"{df['Category'].nunique()}")
k3.metric("Test Accuracy (TF-IDF + NB)", f"{acc * 100:.2f}%")

t1, t2 = st.tabs(["1. Live Article Classifier", "2. Category Distribution & Confusion Matrices"])
with t1:
    sample_text = st.text_area(
        "Paste any news headline or article excerpt to classify:",
        value="Central bank signals rate pause as quarterly corporate bond yields steady across technology issuers.",
        height=120,
    )
    if sample_text.strip():
        vec_in = vec.transform([sample_text])
        pred_cls = clf.predict(vec_in)[0]
        probs = clf.predict_proba(vec_in)[0]
        prob_df = pd.DataFrame({"Category": clf.classes_, "Probability": probs}).sort_values("Probability", ascending=False)
        st.success(f"Predicted Vertical: **{pred_cls}** ({prob_df.iloc[0]['Probability'] * 100:.1f}% confidence)")
        st.bar_chart(prob_df.set_index("Category")["Probability"])

with t2:
    cat_counts = df["Category"].value_counts().rename_axis("Category").reset_index(name="Articles")
    st.bar_chart(cat_counts.set_index("Category")["Articles"])
    imgs = sorted(OUTPUTS_DIR.glob("*.png")) if OUTPUTS_DIR.exists() else []
    for i in range(0, len(imgs), 2):
        cols = st.columns(2)
        for j, p in enumerate(imgs[i : i + 2]):
            cols[j].image(str(p), caption=p.name, use_container_width=True)
