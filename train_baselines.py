# train_baselines.py
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("mca21_synthetic_comments_large.csv")
X, y = df["Comment_Text"], df["Sentiment_Label"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

pipelines = {
    "logreg": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2))), ("clf", LogisticRegression(max_iter=2000))]),
    "linsvm": Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2))), ("clf", LinearSVC())]),
    "rf":     Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2))), ("clf", RandomForestClassifier(n_estimators=400, random_state=42))]),
}

for name, pipe in pipelines.items():
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    print(f"\n=== {name} ===")
    print(classification_report(y_te, preds))
    print(confusion_matrix(y_te, preds))
