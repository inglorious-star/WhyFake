"""
13_bangla.py  --  FYDP Phase-II, experiment M6 (Bangla fake news)
=================================================================
Question this answers
  Does the same classical pipeline (TF-IDF + four classifiers) work for Bangla
  news, and -- as with "Reuters" in ISOT -- does it rely on source names or
  boilerplate instead of content?

Data
  data/banfakenews2/All60Kdataset.csv  (BanFakeNews-2.0; label 1 = authentic/real,
  0 = fake). Columns: Headline, Content, Label. There is NO source, website,
  category or date column, so an unseen-category test is not possible; the
  shortcut audit (part 4) is done on the words instead.
  Citation: H. Majumdar Shibu, "BanFakeNews-2.0," Mendeley Data, V1, 2024,
  doi: 10.17632/kjh887ct4j.1.

What it does
  1. Preprocessing (preprocess_bangla, also copied byte-for-byte into
     whyfake_app/bangla_prep.py): text = Headline + " " + Content ->
     Unicode NFC -> lowercase (affects English words only) -> remove URLs ->
     keep only letters (Bangla block without the digits ০-৯ and symbols, a-z)
     and spaces, so punctuation, English digits and Bangla digits go ->
     collapse spaces -> split on whitespace -> drop the NLTK Bengali stop
     words (398, NFC-normalised) and 1-character tokens.
     The file is read in chunks (little RAM) and the result cached in
     data/clean_bangla.csv. Then: empty texts dropped; texts that occur with
     BOTH labels dropped completely (we cannot know which label is right);
     remaining exact duplicates dropped (first kept). All counts are saved.
  2. Features: TF-IDF, word 1-2 grams, max_features=5000, min_df=5,
     max_df=0.8 (same as English), fitted on training data only. One difference:
     tokens are split on whitespace (token_pattern \S+), because sklearn's default
     pattern breaks Bangla words apart at every vowel sign.
     Models: LogisticRegression(max_iter=1000, class_weight="balanced"),
     MultinomialNB() (has no class_weight), LinearSVC(class_weight="balanced"),
     RandomForestClassifier(n_estimators=100, class_weight="balanced").
     random_state=42 everywhere.
  3. Evaluation: (a) stratified 80/20 split -> results + confusion matrix;
     (b) 5-fold stratified CV (shuffle, seed 42) -> mean and SD. Inside each
     fold the vectorizer is fitted on that fold's training part only and shared
     by the four models (identical to a Pipeline per model, just faster).
     Metrics: accuracy, macro-F1, F1 of the fake class, F1 of the real class,
     plus precision/recall per class. Never accuracy alone: the data is ~4:1 real.
  4. Shortcut audit: the 30 words that push the LR model most toward fake and
     toward real (largest negative / positive coefficients, 80/20 model). For
     each, the % of fake and real training articles that contain it. Words that
     name a news outlet or agency, a byline/sign-off formula, web boilerplate,
     the class itself, or only the collection period (dates, COVID) are flagged
     (lists SOURCE_CUES ... PERIOD_CUES below, with a reason each; judge them
     yourself in the viva). Then the cue words are deleted from the texts and
     the four models are retrained on the same split, twice: (a) source,
     boilerplate and label cues removed; (b) also the period cues removed.
     The drop shows how much the models leaned on them (like v2 removing "Reuters").
  5. Latency: the LR model on 1,000 raw articles (every 53rd row of the file),
     one at a time, preprocessing included (as M5, 11_latency.py).

Reads
  data/banfakenews2/All60Kdataset.csv (or the cache data/clean_bangla.csv)
Writes
  data/clean_bangla.csv            cached preprocessed text (cleaned_text, label), all rows
  results/bangla_dataset_summary.csv   row counts at each cleaning step, per class
  results/bangla_results.csv       one row per (evaluation, variant, model): metrics in %,
                                   SD for CV, confusion counts for the 80/20 split
  results/bangla_top_features.csv  top 30 words toward fake and toward real (LR), with
                                   coefficient, % of fake / real articles containing it, flag
  results/latency.csv              adds/replaces the "Bangla Logistic Regression" row
  results/figures/bangla_cm_logistic_regression.png
  results/figures/bangla_f1_comparison.png
  models/bangla/  vectorizer.pkl + logistic_regression.pkl, naive_bayes.pkl,
                  linear_svm.pkl, random_forest.pkl (80/20 training part)

Run from the scripts/ folder:
  python 13_bangla.py              everything (about 15-25 minutes; RF and CV are the slow parts)
  python 13_bangla.py --holdout    only parts 1, 2, 3a, 4 (quick look, no CV, no cue retraining)
"""

import os
import re
import sys
import time
import pickle
import platform
import unicodedata

import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix)

sys.stdout.reconfigure(encoding="utf-8")

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_CSV = os.path.join(DATA_DIR, "banfakenews2", "All60Kdataset.csv")
CACHE_CSV = os.path.join(DATA_DIR, "clean_bangla.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MODEL_DIR = os.path.join(BASE_DIR, "models", "bangla")
for d in (RESULTS_DIR, FIG_DIR, MODEL_DIR):
    os.makedirs(d, exist_ok=True)

MODEL_ORDER = ["Logistic Regression", "Naive Bayes", "Random Forest", "Linear SVM"]
MODEL_COLORS = {"Logistic Regression": "#2a78d6", "Naive Bayes": "#eb6834",
                "Random Forest": "#1baf7a", "Linear SVM": "#eda100"}
FILE_NAMES = {"Logistic Regression": "logistic_regression", "Naive Bayes": "naive_bayes",
              "Random Forest": "random_forest", "Linear SVM": "linear_svm"}


# ----------------------------------------------------------------------------
# 1. Preprocessing -- copied byte-for-byte into whyfake_app/bangla_prep.py
# ----------------------------------------------------------------------------
BN_STOP_WORDS = {unicodedata.normalize("NFC", w) for w in stopwords.words("bengali")}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Keep: Bangla block up to U+09E5 (letters, vowel signs, hasanta, nukta), U+09F0-09F1
# (letters ra/wa with lower stroke), U+09FC (vedic anusvara), a-z, whitespace.
# Removed: Bangla digits U+09E6-09EF, Bangla symbols (taka sign, fractions...),
# punctuation (incl. danda U+0964), English digits, zero-width joiners.
NON_LETTER_RE = re.compile(r"[^a-z\u0980-\u09E5\u09F0\u09F1\u09FC\s]")
SPACE_RE = re.compile(r"\s+")


def preprocess_bangla(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = URL_RE.sub(" ", text)
    text = NON_LETTER_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return " ".join(w for w in text.split(" ") if w and w not in BN_STOP_WORDS and len(w) > 1)


def load_or_preprocess():
    """All rows, preprocessed, in file order. Read in chunks; cached as data/clean_bangla.csv."""
    if os.path.exists(CACHE_CSV):
        print(f"  using cached {os.path.relpath(CACHE_CSV, BASE_DIR)}")
        return pd.read_csv(CACHE_CSV, dtype={"cleaned_text": "string", "label": "int8"},
                           keep_default_na=False)
    print("  preprocessing BanFakeNews-2.0 in chunks of 4,000 rows (one-time, a few minutes)...")
    t0, parts = time.time(), []
    for chunk in pd.read_csv(RAW_CSV, usecols=["Headline", "Content", "Label"], chunksize=4000,
                             dtype={"Headline": "string", "Content": "string", "Label": "int8"}):
        raw = chunk["Headline"].fillna("") + " " + chunk["Content"].fillna("")
        parts.append(pd.DataFrame({"cleaned_text": raw.map(preprocess_bangla).astype("string"),
                                   "label": chunk["Label"].values}))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(CACHE_CSV, index=False)
    print(f"  done in {time.time() - t0:.0f}s -> {os.path.relpath(CACHE_CSV, BASE_DIR)}")
    return df


def clean_and_dedupe(df):
    """Drop empty texts, texts with conflicting labels (all copies), then exact duplicates."""
    counts = [("raw rows", df)]
    df = df[df["cleaned_text"].str.len() > 0]
    counts.append(("after dropping empty texts", df))
    n_labels = df.groupby("cleaned_text")["label"].transform("nunique")
    conflict = df[n_labels > 1]
    df = df[n_labels == 1]
    counts.append(("after dropping texts that carry both labels", df))
    df = df.drop_duplicates(subset="cleaned_text", keep="first")
    counts.append(("after dropping exact duplicates (final)", df))
    summary = pd.DataFrame([{"step": s, "n": len(d), "n_real": int((d["label"] == 1).sum()),
                             "n_fake": int((d["label"] == 0).sum())} for s, d in counts])
    summary["distinct_texts_with_both_labels"] = conflict["cleaned_text"].nunique()
    return df.reset_index(drop=True), summary


# ----------------------------------------------------------------------------
# 2. Models and metrics
# ----------------------------------------------------------------------------
# Tokens = the whitespace-separated words made by preprocess_bangla(). The sklearn default
# token_pattern (\w\w+) does NOT treat Bangla vowel signs and hasanta as word characters and
# would cut "মতিবেদক" into "মত" + "দক", so it must be replaced for Bangla.
TOKEN_PATTERN = r"(?u)\S+"


def make_vectorizer():
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8,
                           token_pattern=TOKEN_PATTERN)


def get_models():
    return {"Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced",
                                                      random_state=RANDOM_STATE),
            "Naive Bayes": MultinomialNB(),
            "Random Forest": RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                    random_state=RANDOM_STATE, n_jobs=-1),
            "Linear SVM": LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)}


def metrics(y, p):
    """All in %. Fake = class 0, real = class 1."""
    return {"accuracy": accuracy_score(y, p) * 100,
            "macro_f1": f1_score(y, p, average="macro") * 100,
            "f1_fake": f1_score(y, p, pos_label=0) * 100,
            "f1_real": f1_score(y, p, pos_label=1) * 100,
            "precision_fake": precision_score(y, p, pos_label=0, zero_division=0) * 100,
            "recall_fake": recall_score(y, p, pos_label=0) * 100,
            "precision_real": precision_score(y, p, pos_label=1, zero_division=0) * 100,
            "recall_real": recall_score(y, p, pos_label=1) * 100}


METRIC_KEYS = list(metrics(np.array([0, 1]), np.array([0, 1])).keys())


def fit_and_score(X_tr, y_tr, X_te, y_te, label, keep=None):
    """Fit the vectorizer on the training texts, then the four models. Returns rows (+ fitted objects)."""
    vec = make_vectorizer()
    A = vec.fit_transform(X_tr)
    B = vec.transform(X_te)
    rows, fitted = [], {}
    for name, model in get_models().items():
        t0 = time.time()
        model.fit(A, y_tr)
        pred = model.predict(B)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        rows.append({**label, "model": name, **metrics(y_te, pred),
                     "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n_test": len(y_te)})
        fitted[name] = model
        print(f"    {name:<20} macro-F1 {rows[-1]['macro_f1']:6.2f}  F1 fake {rows[-1]['f1_fake']:6.2f}  "
              f"F1 real {rows[-1]['f1_real']:6.2f}  acc {rows[-1]['accuracy']:6.2f}  ({time.time() - t0:.0f}s)")
    return rows, (vec, fitted) if keep else None


# ----------------------------------------------------------------------------
# 4. Shortcut audit
# ----------------------------------------------------------------------------
# Cue words, decided by reading the top-30 lists (python 13_bangla.py --holdout) and the
# articles they come from. Each entry: word (or two-word phrase) -> "type: reason".
#   source      name of a news outlet / agency / website, or its byline formula
#   boilerplate text that is part of the page or sign-off, not of the news
#   label word  a word that names the class itself
#   period      dates and topics that only tell WHEN the article was collected
#               (real articles are mostly from Sept-Oct 2018; many fake items are from
#               2020 or later, e.g. COVID-19). Months and weekdays are listed in full,
#               not only those that reached the top 30.
# Words NOT flagged although class-specific (judged to be content or writing style):
#   satire-site vocabulary and dialect spellings (পুটু, খানকির, কুন), non-standard spellings
#   (সাথে, সংগে, কারন, সাথ), people and topics (ওবামা, হিলারি, ক্লিনটন, কোটা, এশিয়া, তনুশ্রী).
SOURCE_CUES = {
    "মতিবেদক": "source: byline of the satire site Motikontho (parody of 'প্রতিবেদক', reporter)",
    "মতিকণ্ঠ": "source: satire site Motikontho",
    "news": "source: English 'news' in site names and image file names of fact-check pages",
    "নিউজ": "source: 'news' as part of outlet names (... নিউজ)",
    "বাংলানিউজকে": "source: 'told Banglanews' (outlet Banglanews24)",
    "ইত্তেফাক": "source: newspaper Ittefaq",
    "বিডি": "source: 'bd' in outlet names (বিডি প্রতিদিন, বিডি লাইভ)",
    "বিডি প্রতিদিন": "source: outlet Bangladesh Pratidin sign-off",
    "বিডি লাইভ": "source: outlet BD Live",
    "ঢাকাটাইমস": "source: outlet Dhaka Times sign-off",
    "আরটিএনএন": "source: news agency RTNN byline",
    "রাইজিংবিডি": "source: outlet Risingbd",
    "দ্য রিপোর্ট": "source: outlet The Report (thereport24)",
    "ডটকম": "source: '.com' in website names",
}
BOILERPLATE_CUES = {
    "পড়ুন": "boilerplate: 'আরও পড়ুন' (read more) link text",
    "card": "boilerplate: HTML class name ('attachment-card-style') left in fact-check pages",
    "advertisement": "boilerplate: advertisement placeholder",
    "এমএস": "boilerplate: editor initials in the sign-off (e.g. 'টিটিএন/এমএস')",
    "পিআর": "boilerplate: editor initials in the sign-off",
    "জেআইএম": "boilerplate: editor initials in the sign-off",
    "আরআইপি": "boilerplate: editor initials in the sign-off",
    "সময় ঘণ্টা": "boilerplate: Banglanews24 sign-off 'বাংলাদেশ সময়: ১৪৩০ ঘণ্টা'",
    "বাংলাদেশ সময়": "boilerplate: Banglanews24 sign-off 'বাংলাদেশ সময়: ... ঘণ্টা'",
    "আবেগঘন": "boilerplate: Motikontho satire formula 'আবেগঘন কণ্ঠে বলেন'",
}
LABEL_CUES = {
    "ভুয়ো": "label word: 'fake' (West Bengal spelling); headlines ABOUT fake news ('ভুয়ো খবর') labelled fake",
}
PERIOD_CUES = {w: "period: month name" for w in
               ["জানুয়ারি", "জানুয়ারী", "ফেব্রুয়ারি", "ফেব্রুয়ারী", "মার্চ", "এপ্রিল", "জুন", "জুলাই",
                "আগস্ট", "সেপ্টেম্বর", "অক্টোবর", "নভেম্বর", "ডিসেম্বর"]}
PERIOD_CUES.update({w: "period: weekday" for w in
                    ["রবিবার", "রোববার", "সোমবার", "মঙ্গলবার", "বুধবার", "বৃহস্পতিবার", "শুক্রবার", "শনিবার"]})
PERIOD_CUES.update({w: "period: COVID-19 (fake items collected after 2019, real ones in 2018)" for w in
                    ["করোনা", "করোনাভাইরাস", "কোভিড"]})
_n = lambda d: {unicodedata.normalize("NFC", k): v for k, v in d.items()}
SOURCE_CUES, BOILERPLATE_CUES, LABEL_CUES, PERIOD_CUES = map(_n, (SOURCE_CUES, BOILERPLATE_CUES,
                                                                   LABEL_CUES, PERIOD_CUES))
CUES = {**SOURCE_CUES, **BOILERPLATE_CUES, **LABEL_CUES, **PERIOD_CUES}
NON_PERIOD_CUES = {**SOURCE_CUES, **BOILERPLATE_CUES, **LABEL_CUES}


def flag_for(feature):
    # A 1-2 gram feature is flagged if it is a cue phrase or contains a cue word.
    if feature in CUES:
        return CUES[feature]
    for w in feature.split(" "):
        if w in CUES:
            return CUES[w]
    return ""


def top_features(vec, lr, X_tr, y_tr, k=30):
    names = vec.get_feature_names_out()
    coef = lr.coef_[0]                             # > 0 pushes toward real (class 1)
    from sklearn.feature_extraction.text import CountVectorizer
    rows = []
    for direction, idx in (("fake", np.argsort(coef)[:k]), ("real", np.argsort(-coef)[:k])):
        feats = [names[i] for i in idx]
        # % of fake / real training articles that contain the feature (as a 1-2 gram)
        cv = CountVectorizer(vocabulary=feats, ngram_range=(1, 2), binary=True, token_pattern=TOKEN_PATTERN)
        P = cv.transform(X_tr)
        y = np.asarray(y_tr)
        pct_fake = np.asarray(P[y == 0].mean(axis=0)).ravel() * 100
        pct_real = np.asarray(P[y == 1].mean(axis=0)).ravel() * 100
        for r, (f, i) in enumerate(zip(feats, idx), 1):
            rows.append({"direction": direction, "rank": r, "feature": f,
                         "coefficient": round(float(coef[i]), 4),
                         "pct_fake_articles": round(float(pct_fake[r - 1]), 2),
                         "pct_real_articles": round(float(pct_real[r - 1]), 2),
                         "flag": flag_for(f)})
    return pd.DataFrame(rows)


def remove_cues(texts, cues):
    """Delete cue words and two-word cue phrases from preprocessed texts."""
    single = {c for c in cues if " " not in c}
    double = {c for c in cues if " " in c}

    def one(t):
        w, out, i = t.split(" "), [], 0
        while i < len(w):
            if i + 1 < len(w) and f"{w[i]} {w[i + 1]}" in double:
                i += 2
            elif w[i] in single:
                i += 1
            else:
                out.append(w[i])
                i += 1
        return " ".join(out)
    return texts.map(one)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_cm(row, path):
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm[i].sum() * 100:.1f}%)", ha="center",
                    va="center", fontsize=10, color="white" if cm[i, j] > cm.max() / 2 else "#222222")
    ax.set_xticks([0, 1], labels=["Fake", "Real"])
    ax.set_yticks([0, 1], labels=["Fake", "Real"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Bangla Logistic Regression, 80/20 test split\n(row % = share of the actual class)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_comparison(res, path):
    """Per model: macro-F1, F1 fake, F1 real (5-fold CV mean +- SD) and macro-F1 after cue removal."""
    cv = res[(res.evaluation == "cv5") & (res.variant == "all words")].set_index("model")
    cue1 = res[(res.evaluation == "holdout") &
               (res.variant == "source/boilerplate/label cues removed")].set_index("model")
    cue2 = res[(res.evaluation == "holdout") &
               (res.variant == "all cues removed (incl. dates, COVID)")].set_index("model")
    series = [("macro_f1", "Macro-F1 (5-fold CV)", 1.0, None, cv),
              ("f1_fake", "F1 fake class (5-fold CV)", 0.7, "//", cv),
              ("f1_real", "F1 real class (5-fold CV)", 0.45, "..", cv),
              ("macro_f1", "Macro-F1, source/boilerplate cues removed (80/20)", 0.25, "xx", cue1),
              ("macro_f1", "Macro-F1, also dates/COVID removed (80/20)", 0.12, "--", cue2)]
    series = [s for s in series if len(s[4])]
    fig, ax = plt.subplots(figsize=(9, 5.0))
    x = np.arange(len(MODEL_ORDER))
    w = 0.8 / len(series)
    for i, (key, label, alpha, hatch, tab) in enumerate(series):
        vals = tab.loc[MODEL_ORDER, key].values
        err = tab.loc[MODEL_ORDER, key + "_sd"].values if key + "_sd" in tab.columns and tab is cv else None
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, vals, w * 0.92,
                      color=[MODEL_COLORS[m] for m in MODEL_ORDER], alpha=alpha, hatch=hatch,
                      edgecolor="white", linewidth=0.8, yerr=err, ecolor="#555555", capsize=2)
        ax.bar_label(bars, fmt="%.1f", fontsize=6.5, padding=2, color="#333333")
    ax.set_xticks(x, labels=MODEL_ORDER)
    ax.set_ylabel("Score (%)")
    lo = min(res[["macro_f1", "f1_fake"]].min()) - 5
    ax.set_ylim(max(0, lo // 5 * 5), 101)
    ax.set_title("BanFakeNews-2.0: Bangla fake news detection (fake = minority class)", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#888888", alpha=a, hatch=h, edgecolor="white")
               for _, _, a, h, _ in series]
    ax.legend(handles, [s[1] for s in series], frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.09))
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 5. Latency (same method as 11_latency.py)
# ----------------------------------------------------------------------------
def measure_latency(vec, lr, raw_texts):
    for t in raw_texts[:50]:                       # warm-up, not counted
        lr.predict_proba(vec.transform([preprocess_bangla(t)]))
    total, s_prep, s_model = [], [], []
    for t in raw_texts[50:1050]:
        t0 = time.perf_counter()
        c = preprocess_bangla(t)
        t1 = time.perf_counter()
        lr.predict_proba(vec.transform([c]))
        t2 = time.perf_counter()
        total.append((t2 - t0) * 1000); s_prep.append((t1 - t0) * 1000); s_model.append((t2 - t1) * 1000)
    total = np.array(total)
    words = np.array([len(t.split()) for t in raw_texts[50:1050]])
    row = {"model": "Bangla Logistic Regression", "input": "text", "n_texts": len(total),
           "text_source": "BanFakeNews-2.0 raw articles (headline + content), every 53rd row",
           "mean_words": round(words.mean(), 1), "mean_ms": round(total.mean(), 2),
           "median_ms": round(float(np.median(total)), 2), "p95_ms": round(float(np.percentile(total, 95)), 2),
           "max_ms": round(total.max(), 2), "mean_preprocess_ms": round(np.mean(s_prep), 2),
           "mean_vectorize_predict_ms": round(np.mean(s_model), 2), "model_load_seconds": np.nan,
           "python": platform.python_version(), "sklearn": sklearn.__version__, "os": platform.platform(),
           "processor": platform.processor(), "cpu_count": os.cpu_count()}
    path = os.path.join(RESULTS_DIR, "latency.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    if len(old):
        old = old[old["model"] != row["model"]]
    table = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    if "n_failed" in table.columns:
        table["n_failed"] = table["n_failed"].astype("Int64")
    table.to_csv(path, index=False)
    print(f"  Bangla LR: mean {row['mean_ms']} ms, median {row['median_ms']}, p95 {row['p95_ms']} "
          f"(preprocess {row['mean_preprocess_ms']} + model {row['mean_vectorize_predict_ms']}), "
          f"{row['mean_words']} words on average")


# ----------------------------------------------------------------------------
def main():
    holdout_only = "--holdout" in sys.argv
    t_start = time.time()
    print("=" * 70)
    print("M6 - BANGLA FAKE NEWS (BanFakeNews-2.0)")
    print("=" * 70)

    print("\n[1] Preprocessing and cleaning")
    df, summary = clean_and_dedupe(load_or_preprocess())
    summary.to_csv(os.path.join(RESULTS_DIR, "bangla_dataset_summary.csv"), index=False)
    print(summary.to_string(index=False))

    X, y = df["cleaned_text"], df["label"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=RANDOM_STATE)
    print(f"  80/20 split: {len(X_tr):,} train / {len(X_te):,} test")

    print("\n[3a] 80/20 split, all words")
    rows, (vec, fitted) = fit_and_score(X_tr, y_tr, X_te, y_te,
                                        {"evaluation": "holdout", "variant": "all words"}, keep=True)
    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vec, f)
    for name, m in fitted.items():
        with open(os.path.join(MODEL_DIR, FILE_NAMES[name] + ".pkl"), "wb") as f:
            pickle.dump(m, f)
    lr = fitted["Logistic Regression"]
    del fitted
    plot_cm(next(r for r in rows if r["model"] == "Logistic Regression"),
            os.path.join(FIG_DIR, "bangla_cm_logistic_regression.png"))

    print("\n[4] Shortcut audit: top 30 LR features toward fake and toward real")
    top = top_features(vec, lr, X_tr, y_tr)
    top.to_csv(os.path.join(RESULTS_DIR, "bangla_top_features.csv"), index=False)
    pd.set_option("display.width", 200)
    print(top.to_string(index=False))

    if not holdout_only:
        for variant, cues in (("source/boilerplate/label cues removed", NON_PERIOD_CUES),
                              ("all cues removed (incl. dates, COVID)", CUES)):
            print(f"\n[4b] 80/20 split again, {variant} ({len(cues)} words/phrases)")
            cue_rows, _ = fit_and_score(remove_cues(X_tr, cues), y_tr, remove_cues(X_te, cues), y_te,
                                        {"evaluation": "holdout", "variant": variant})
            rows += cue_rows

        print(f"\n[3b] {N_FOLDS}-fold stratified cross-validation")
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        fold_rows = []
        for k, (a, b) in enumerate(skf.split(X, y), 1):
            print(f"  fold {k}")
            fr, _ = fit_and_score(X.iloc[a], y[a], X.iloc[b], y[b], {"fold": k})
            fold_rows += fr
        folds = pd.DataFrame(fold_rows)
        for name in MODEL_ORDER:
            f = folds[folds.model == name]
            row = {"evaluation": "cv5", "variant": "all words", "model": name, "n_test": int(f.n_test.sum())}
            for key in METRIC_KEYS:
                row[key], row[key + "_sd"] = f[key].mean(), f[key].std(ddof=1)
            rows.append(row)

        print("\n[5] Latency of the Bangla LR model")
        # every 53rd raw article (1,161 rows): 50 for warm-up + 1,000 timed
        raw = pd.read_csv(RAW_CSV, usecols=["Headline", "Content"], dtype="string",
                          skiprows=lambda i: i > 0 and i % 53 != 0, nrows=1050)
        raw_texts = (raw["Headline"].fillna("") + " " + raw["Content"].fillna("")).tolist()
        measure_latency(vec, lr, raw_texts)

    res = pd.DataFrame(rows)
    num = [c for c in res.columns if c not in ("evaluation", "variant", "model", "fold")]
    res[num] = res[num].astype(float).round(2)
    first = ["evaluation", "variant", "model"]
    res = res[first + [c for c in res.columns if c not in first]]
    res.to_csv(os.path.join(RESULTS_DIR, "bangla_results.csv"), index=False)
    if not holdout_only:
        plot_comparison(res, os.path.join(FIG_DIR, "bangla_f1_comparison.png"))

    print("\nResults (%):")
    show = ["evaluation", "variant", "model", "accuracy", "macro_f1", "f1_fake", "f1_real"]
    show += [c for c in ("macro_f1_sd", "f1_fake_sd") if c in res.columns]
    print(res[show].to_string(index=False))
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
