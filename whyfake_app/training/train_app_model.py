"""
Train the WhyFake short-view model (formerly "app v3").

Why a separate app model?
    The thesis models (scripts/6_full_evaluation.py) were trained on FULL articles.
    App users usually paste a headline or a few sentences. On headlines alone the
    full-article model scores only ~60% F1, close to guessing. This script trains on
    the kind of text users actually paste.

What it does:
    1. Reads ISOT True.csv and Fake.csv (label 1 = real, 0 = fake).
    2. Cleans every article with textprep.preprocess() (v2 debiasing + boilerplate removal).
    3. Drops empty and duplicate articles, then splits 80/20 by ARTICLE (stratified,
       random_state=42), BEFORE making any short samples, so no article leaks into test.
    4. Training set: each training article gives 4 samples - full text, title only,
       first 2 sentences, first 4 sentences (duplicates and samples under 3 words dropped).
    5. Trains TF-IDF (5000 uni/bigrams, min_df=5, max_df=0.8) + LogisticRegression(max_iter=1000).
       Also trains the same model on full articles only, as the baseline.
    6. Evaluates both on the test articles in 5 views: full, title, title (only titles
       not seen in training), first 2 sentences, first 4 sentences.

Reads:  <data_dir>/True.csv, <data_dir>/Fake.csv
Writes: models/app_model.pkl, models/app_vectorizer.pkl,
        results/app_model_metrics.csv  (accuracy, precision, recall, F1 per model x view)

Run from the whyfake_app folder (reads ../data, i.e. fake_news_detection/data, by default):
    python training/train_app_model.py
"""
import os
import sys
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from textprep import preprocess, lead  # noqa: E402

TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8)
SEED = 42


def load(data_dir):
    t = pd.read_csv(os.path.join(data_dir, "True.csv"))
    f = pd.read_csv(os.path.join(data_dir, "Fake.csv"))
    t["label"], f["label"] = 1, 0
    df = pd.concat([t, f], ignore_index=True).fillna("")
    df["clean"] = (df["title"] + " . " + df["text"]).map(preprocess)
    n0 = len(df)
    df = df[df["clean"].str.len() > 0].drop_duplicates("clean").reset_index(drop=True)
    print(f"Articles: {n0:,} -> {len(df):,} after removing empty/duplicate "
          f"(real {int((df.label == 1).sum()):,}, fake {int((df.label == 0).sum()):,})")
    return df


def views(d):
    return {
        "full": d["clean"],
        "title": d["title"].map(preprocess),
        "lead2": d["text"].map(lambda x: preprocess(lead(x, 2))),
        "lead4": d["text"].map(lambda x: preprocess(lead(x, 4))),
    }


def augmented(train):
    parts = [pd.DataFrame({"x": s.values, "y": train["label"].values}) for s in views(train).values()]
    a = pd.concat(parts, ignore_index=True)
    a = a[a["x"].str.split().str.len() >= 3].drop_duplicates("x")
    return a["x"], a["y"]


def fit(x, y):
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    model = LogisticRegression(max_iter=1000).fit(vec.fit_transform(x), y)
    return vec, model


def evaluate(name, vec, model, test, train_titles):
    rows = []
    v = views(test)
    v["title_unseen"] = v["title"][~test["title"].map(preprocess).isin(train_titles)]
    for view, s in v.items():
        s = s[s.str.len() > 0]
        y = test.loc[s.index, "label"]
        p = model.predict(vec.transform(s))
        rows.append({"model": name, "view": view, "n": len(s),
                     "accuracy": round(accuracy_score(y, p) * 100, 2),
                     "precision": round(precision_score(y, p) * 100, 2),
                     "recall": round(recall_score(y, p) * 100, 2),
                     "f1": round(f1_score(y, p) * 100, 2)})
    return rows


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "data")
    df = load(data_dir)
    train, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    train_titles = set(train["title"].map(preprocess))

    rows = []
    vec_b, m_b = fit(train["clean"], train["label"])
    rows += evaluate("baseline_full_articles", vec_b, m_b, test, train_titles)

    x_a, y_a = augmented(train)
    print(f"Training samples: {len(train):,} articles -> {len(x_a):,} samples (full, title, lead2, lead4)")
    vec_a, m_a = fit(x_a, y_a)
    rows += evaluate("app_v3_augmented", vec_a, m_a, test, train_titles)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "app_model_metrics.csv"), index=False)
    print(out.pivot(index="view", columns="model", values="f1"))

    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    with open(os.path.join(ROOT, "models", "app_model.pkl"), "wb") as f:
        pickle.dump(m_a, f)
    with open(os.path.join(ROOT, "models", "app_vectorizer.pkl"), "wb") as f:
        pickle.dump(vec_a, f)
    print("Saved models/app_model.pkl and models/app_vectorizer.pkl")


if __name__ == "__main__":
    main()
