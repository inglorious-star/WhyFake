"""
6_full_evaluation.py  --  FYDP Phase-II, experiment M1
=======================================================
Reproducible evaluation of 4 models x 3 dataset versions (12 runs).

Dataset versions
  original : title + text, as downloaded
  v1       : opening "CITY (Reuters) -" dateline removed from the text
  v2       : v1 + every remaining "Reuters" mention removed (title and text)

Models
  Logistic Regression, Multinomial Naive Bayes, Random Forest, Linear SVM

Outputs (all under results/ and models/)
  results/results.csv              one row per (version, model): every number the book cites
  results/dataset_summary.csv      article counts, duplicates removed, train/test sizes
  results/figures/cm_<ver>_<model>.png    real confusion matrices
  results/figures/roc_<ver>.png           ROC curves, all 4 models per version
  models/<ver>/<model>.pkl + models/<ver>/vectorizer.pkl   for the app's compare mode and M4

Run from the scripts/ folder:
  python 6_full_evaluation.py
First run preprocesses each version once (a few minutes each) and caches it in data/.
"""

import os
import re
import time
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

# ----------------------------------------------------------------------------
# Settings -- keep these identical to Phase-I so results are comparable
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
DEDUPLICATE = True          # drop articles whose cleaned text is an exact duplicate
TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
for d in (RESULTS_DIR, FIG_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)

STOP_WORDS = set(stopwords.words("english"))


# ----------------------------------------------------------------------------
# Preprocessing -- EXACT copy of preprocess_text() from 2_preprocessing.py / app.py
# ----------------------------------------------------------------------------
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


# Ablation rules, applied to the RAW text before preprocessing.
# Dateline: anything up to ~120 chars at the start that ends in "(Reuters) -",
# e.g. "WASHINGTON (Reuters) - ", "LONDON/PARIS (Reuters) - ", "(Reuters) - ".
DATELINE_RE = re.compile(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", re.IGNORECASE)
REUTERS_RE = re.compile(r"reuters", re.IGNORECASE)


def strip_dateline(text):
    return DATELINE_RE.sub("", str(text), count=1)


def strip_all_reuters(text):
    return REUTERS_RE.sub(" ", str(text))


def build_raw_versions():
    """Load True.csv / Fake.csv and return {version: DataFrame(raw, label)}."""
    true_df = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    fake_df = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    true_df["label"] = 1   # 1 = real
    fake_df["label"] = 0   # 0 = fake
    df = pd.concat([true_df, fake_df], ignore_index=True)
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")

    versions = {}
    versions["original"] = pd.DataFrame({
        "raw": df["title"] + " " + df["text"], "label": df["label"]})

    text_v1 = df["text"].apply(strip_dateline)
    versions["v1"] = pd.DataFrame({
        "raw": df["title"] + " " + text_v1, "label": df["label"]})

    versions["v2"] = pd.DataFrame({
        "raw": (df["title"] + " " + text_v1).apply(strip_all_reuters), "label": df["label"]})

    n_dateline = (df["label"].eq(1) & df["text"].str.contains(DATELINE_RE)).sum()
    print(f"  Real articles with a Reuters dateline: {n_dateline:,} of {df['label'].eq(1).sum():,}")
    return versions


def load_or_preprocess(version, raw_df):
    """Preprocess one version once; cache to data/clean_<version>.csv."""
    cache = os.path.join(DATA_DIR, f"clean_{version}.csv")
    if os.path.exists(cache):
        print(f"  [{version}] using cached {os.path.basename(cache)}")
        return pd.read_csv(cache)
    print(f"  [{version}] preprocessing {len(raw_df):,} articles (one-time, a few minutes)...")
    t0 = time.time()
    out = pd.DataFrame({"cleaned_text": raw_df["raw"].apply(preprocess_text),
                        "label": raw_df["label"]})
    out.to_csv(cache, index=False)
    print(f"  [{version}] done in {time.time() - t0:.0f}s -> {os.path.basename(cache)}")
    return out


def clean_and_dedupe(df):
    """Drop empty texts and (optionally) exact duplicates. Returns df + counts."""
    n_start = len(df)
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]
    n_empty = n_start - len(df)
    n_dup = 0
    if DEDUPLICATE:
        before = len(df)
        df = df.drop_duplicates(subset="cleaned_text", keep="first")
        n_dup = before - len(df)
    return df.reset_index(drop=True), n_empty, n_dup


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }


def scores_for_roc(model, X):
    """Probability of 'real' if the model has it, else the SVM decision score."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def slug(name):
    return name.lower().replace(" ", "_")


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    labels = ["Fake (0)", "Real (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_roc(curves, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", linewidth=1.6)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    print("=" * 70)
    print("M1 - FULL EVALUATION: 4 models x 3 dataset versions")
    print("=" * 70)

    print("\n[1/3] Building dataset versions...")
    raw_versions = build_raw_versions()

    results, summary = [], []
    print("\n[2/3] Preprocessing, training, evaluating...")
    for version, raw_df in raw_versions.items():
        df = load_or_preprocess(version, raw_df)
        df, n_empty, n_dup = clean_and_dedupe(df)

        X_train_txt, X_test_txt, y_train, y_test = train_test_split(
            df["cleaned_text"], df["label"], test_size=TEST_SIZE,
            stratify=df["label"], random_state=RANDOM_STATE)

        # Fit TF-IDF on the training split only (no test-set vocabulary leakage)
        vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
        X_train = vectorizer.fit_transform(X_train_txt)
        X_test = vectorizer.transform(X_test_txt)

        ver_dir = os.path.join(MODELS_DIR, version)
        os.makedirs(ver_dir, exist_ok=True)
        with open(os.path.join(ver_dir, "vectorizer.pkl"), "wb") as f:
            pickle.dump(vectorizer, f)

        summary.append({
            "version": version, "articles_used": len(df),
            "empty_removed": n_empty, "duplicates_removed": n_dup,
            "real": int((df["label"] == 1).sum()), "fake": int((df["label"] == 0).sum()),
            "train_size": X_train.shape[0], "test_size": X_test.shape[0],
            "vocabulary_size": len(vectorizer.vocabulary_),
        })
        print(f"\n  [{version}] {len(df):,} articles (removed {n_empty} empty, {n_dup:,} duplicates); "
              f"train {X_train.shape[0]:,} / test {X_test.shape[0]:,}")

        roc_curves = {}
        for name, model in get_models().items():
            t0 = time.time()
            model.fit(X_train, y_train)
            train_s = time.time() - t0

            y_pred = model.predict(X_test)
            y_score = scores_for_roc(model, X_test)
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            auc = roc_auc_score(y_test, y_score)
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_curves[name] = (fpr, tpr, auc)

            row = {
                "version": version, "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, pos_label=1),
                "recall": recall_score(y_test, y_pred, pos_label=1),
                "f1": f1_score(y_test, y_pred, pos_label=1),
                "roc_auc": auc,
                "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                "train_seconds": round(train_s, 1),
            }
            results.append(row)
            print(f"    {name:<20} acc {row['accuracy']*100:6.2f}%  P {row['precision']*100:6.2f}%  "
                  f"R {row['recall']*100:6.2f}%  F1 {row['f1']*100:6.2f}%  AUC {auc:.4f}  ({train_s:.0f}s)")

            plot_confusion(cm, f"{name} - {version}",
                           os.path.join(FIG_DIR, f"cm_{version}_{slug(name)}.png"))
            with open(os.path.join(ver_dir, f"{slug(name)}.pkl"), "wb") as f:
                pickle.dump(model, f)

        plot_roc(roc_curves, f"ROC curves - {version} dataset",
                 os.path.join(FIG_DIR, f"roc_{version}.png"))

    print("\n[3/3] Saving tables...")
    res_df = pd.DataFrame(results)
    pct_cols = ["accuracy", "precision", "recall", "f1"]
    res_df[pct_cols] = (res_df[pct_cols] * 100).round(2)
    res_df["roc_auc"] = res_df["roc_auc"].round(4)
    res_df.to_csv(os.path.join(RESULTS_DIR, "results.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(RESULTS_DIR, "dataset_summary.csv"), index=False)

    # F1 change from original, per model -- the ablation table for Chapter 5
    pivot = res_df.pivot(index="model", columns="version", values="f1")[["original", "v1", "v2"]]
    pivot["v1_change"] = (pivot["v1"] - pivot["original"]).round(2)
    pivot["v2_change"] = (pivot["v2"] - pivot["original"]).round(2)
    pivot.to_csv(os.path.join(RESULTS_DIR, "ablation_f1.csv"))

    print("\nF1 (%) by model and dataset version:")
    print(pivot.to_string())
    print("\n" + "=" * 70)
    print("DONE. Files written:")
    print("  results/results.csv, results/dataset_summary.csv, results/ablation_f1.csv")
    print("  results/figures/cm_*.png (12), results/figures/roc_*.png (3)")
    print("  models/original|v1|v2/*.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()