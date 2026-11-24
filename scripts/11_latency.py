"""
11_latency.py  --  FYDP Phase-II, experiment M5 (latency)
==========================================================
Question this answers
  Is the system fast enough to be called "real-time"? We measure how long ONE
  prediction takes, from raw text to a probability, for the two models a user
  can get from WhyFake:
    - v2 Logistic Regression (thesis model, models/v2/)
        raw text -> v2 Reuters stripping -> preprocess_text() (NLTK) -> TF-IDF -> LR
    - short-view model (formerly "WhyFake model"; augmented model in whyfake_app/)
        raw text -> textprep.preprocess() (its own, no NLTK) -> TF-IDF -> LR

How
  1. Take 1,000 articles from the McIntire set (same cleaning as M4 in
     9_out_of_distribution.py: empty bodies and exact duplicates dropped), chosen
     at random with random_state=42. Input = title + " " + text, i.e. a full
     pasted article. These are long texts (several hundred words), so the times
     are close to the worst case for text input; a headline is faster.
  2. Load each model once (load time reported separately; it is paid only
     when the server starts).
  3. Warm up with 50 predictions that are not counted (the first call loads
     NLTK data and fills caches).
  4. Predict the 1,000 texts ONE AT A TIME, as the web app does, timing each
     with time.perf_counter(). Each prediction is split into two stages:
     preprocessing, and vectorize + predict_proba.
  5. Report mean, median, 95th percentile and maximum in milliseconds.
  Only the model pipeline is timed: no Flask/HTTP overhead, and no URL
  download (URL input is not built yet; its time will be dominated by the
  network and the website, not the model).

Reads
  data/fake_or_real_news.csv
  models/v2/vectorizer.pkl, models/v2/logistic_regression.pkl
  whyfake_app/textprep.py, models/app_model.pkl, models/app_vectorizer.pkl
Writes
  results/latency.csv   rows with input = "text" for these two models (rows of 12_ and 13_ are kept), one per model: n, text length, mean / median / p95 / max ms,
                        per-stage means, model load time, and the machine it ran on

Run from the scripts/ folder:
  python 11_latency.py
Takes under a minute. Times depend on the computer: report the machine with the numbers.
"""

import os
import re
import sys
import time
import pickle
import platform
import importlib.util

import numpy as np
import pandas as pd
import sklearn

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

RANDOM_STATE = 42
N_TEXTS = 1000
N_WARMUP = 50

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
WHYFAKE_DIR = os.path.join(BASE_DIR, "whyfake_app")   # the WhyFake app folder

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


# Same v2 rule as 6_full_evaluation.py. A pasted text has no separate title,
# so the dateline rule is applied to the start of the whole text.
DATELINE_RE = re.compile(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", re.IGNORECASE)
REUTERS_RE = re.compile(r"reuters", re.IGNORECASE)


def v2_prep(text):
    return preprocess_text(REUTERS_RE.sub(" ", DATELINE_RE.sub("", str(text), count=1)))


# ----------------------------------------------------------------------------
def load_texts():
    df = pd.read_csv(os.path.join(DATA_DIR, "fake_or_real_news.csv"))
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip() != ""]
    df["raw"] = df["title"] + " " + df["text"]
    df = df.drop_duplicates(subset="raw")
    sample = df["raw"].sample(n=N_TEXTS, random_state=RANDOM_STATE)
    warmup = df["raw"].drop(sample.index).head(N_WARMUP)   # different articles, not timed
    return sample.tolist(), warmup.tolist()


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_models():
    """Returns {name: (prep_function, vectorizer, model, load_seconds)}."""
    out = {}
    t0 = time.perf_counter()
    vec = load_pickle(os.path.join(MODELS_DIR, "v2", "vectorizer.pkl"))
    model = load_pickle(os.path.join(MODELS_DIR, "v2", "logistic_regression.pkl"))
    out["v2 Logistic Regression"] = (v2_prep, vec, model, time.perf_counter() - t0)

    if not os.path.isdir(WHYFAKE_DIR):
        sys.exit(f"WhyFake folder not found: {WHYFAKE_DIR}")
    t0 = time.perf_counter()
    spec = importlib.util.spec_from_file_location("whyfake_textprep",
                                                  os.path.join(WHYFAKE_DIR, "textprep.py"))
    textprep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(textprep)
    vec = load_pickle(os.path.join(WHYFAKE_DIR, "models", "app_vectorizer.pkl"))
    model = load_pickle(os.path.join(WHYFAKE_DIR, "models", "app_model.pkl"))
    out["short-view model"] = (textprep.preprocess, vec, model, time.perf_counter() - t0)
    return out


def time_model(prep, vec, model, texts, warmup):
    for t in warmup:                       # not counted
        model.predict_proba(vec.transform([prep(t)]))
    total, stage_prep, stage_model = [], [], []
    for t in texts:
        t0 = time.perf_counter()
        cleaned = prep(t)
        t1 = time.perf_counter()
        model.predict_proba(vec.transform([cleaned]))
        t2 = time.perf_counter()
        total.append((t2 - t0) * 1000)
        stage_prep.append((t1 - t0) * 1000)
        stage_model.append((t2 - t1) * 1000)
    return np.array(total), np.array(stage_prep), np.array(stage_model)


def main():
    print("=" * 70)
    print("M5 - PREDICTION LATENCY (one text at a time)")
    print("=" * 70)
    texts, warmup = load_texts()
    words = np.array([len(t.split()) for t in texts])
    print(f"{len(texts):,} McIntire articles: mean {words.mean():.0f} words, "
          f"95th percentile {np.percentile(words, 95):.0f}, max {words.max():,}")

    machine = {"python": platform.python_version(), "sklearn": sklearn.__version__,
               "os": platform.platform(), "processor": platform.processor(),
               "cpu_count": os.cpu_count()}
    rows = []
    for name, (prep, vec, model, load_s) in load_models().items():
        total, s_prep, s_model = time_model(prep, vec, model, texts, warmup)
        row = {"model": name, "input": "text", "n_texts": len(texts), "text_source": "McIntire (full articles)",
               "mean_words": round(words.mean(), 1),
               "mean_ms": total.mean(), "median_ms": np.median(total),
               "p95_ms": np.percentile(total, 95), "max_ms": total.max(),
               "mean_preprocess_ms": s_prep.mean(), "mean_vectorize_predict_ms": s_model.mean(),
               "model_load_seconds": load_s, **machine}
        rows.append(row)
        print(f"  {name:<24} mean {row['mean_ms']:6.2f} ms   median {row['median_ms']:6.2f}   "
              f"p95 {row['p95_ms']:6.2f}   max {row['max_ms']:7.2f}   "
              f"(preprocess {row['mean_preprocess_ms']:.2f} + model {row['mean_vectorize_predict_ms']:.2f})")

    table = pd.DataFrame(rows)
    ms = ["mean_ms", "median_ms", "p95_ms", "max_ms", "mean_preprocess_ms", "mean_vectorize_predict_ms"]
    table[ms] = table[ms].round(2)
    table["model_load_seconds"] = table["model_load_seconds"].round(3)
    # Keep the rows written by other scripts (URL row of 12_url_latency.py,
    # Bangla row of 13_bangla.py); replace only the rows this script makes.
    path = os.path.join(RESULTS_DIR, "latency.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        if "input" in old.columns:
            mine = old["model"].isin(table["model"]) & (old["input"] == "text")
            table = pd.concat([table, old[~mine]], ignore_index=True)
            if "n_failed" in table.columns:
                table["n_failed"] = table["n_failed"].astype("Int64")
    table.to_csv(path, index=False)
    print(f"\nMachine: {machine['processor']} ({machine['cpu_count']} logical CPUs), {machine['os']}")
    print("DONE. File written: results/latency.csv")


if __name__ == "__main__":
    main()
