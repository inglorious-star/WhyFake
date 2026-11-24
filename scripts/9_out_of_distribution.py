"""
9_out_of_distribution.py  --  FYDP Phase-II, experiment M4
===========================================================
Question this answers
  Inside ISOT the models score 94-99.7% F1, even after every "Reuters" cue is
  removed (v2). M3 showed that ISOT's two classes differ strongly in writing
  STYLE. So: do the models still work on news they have never seen, written by
  other outlets, at another time? If they learned "what fake news says", they
  should transfer. If they mostly learned "what Reuters / ISOT's fake sites
  look like", performance should collapse.

  We take the 8 models already trained in M1 (4 on original, 4 on v2; nothing
  is retrained) and test them on:

  (a) McIntire "Fake or Real News" (data/fake_or_real_news.csv, 2015-2016 US
      politics). title + " " + text, REAL -> 1, FAKE -> 0. Rows with an empty
      body text are dropped (they would be headline-only items, unlike the
      training data), then exact duplicates of the preprocessed text.
      We also count how many of these articles appear word-for-word in ISOT
      (overlap would inflate the scores).

  (b) Our hand-collected 2025-26 set (data/ood_handcollected.csv: 50 real
      articles from Al Jazeera / The Daily Star, 50 fake items, mostly short
      social-media posts quoted by fact-checkers). The `notes` column lives in
      data/ood_links.csv and is joined on `url`. Three versions:
        b1 as collected
        b2 length-matched: the real articles are cut to headline + first
           sentence (the fake posts are already that short; real articles
           average ~450 words against ~17 for fake). Without this, "long text"
           alone could decide the label. The title-only models of M3
           (8_style_markers.py) are also tested on b2, since b2 is close to
           headline length.
        b3 fake rows restricted to notes starting with "verbatim" (the post's
           exact wording, or the fact-checker's English translation of it), so
           that we do not test on a fact-checker's paraphrase. All 50 real
           rows are kept. "partly verbatim" rows are NOT included.

  Preprocessing is the exact training preprocess_text(). For v2 models (and the
  title-only models, which were trained on v2 titles) the text is first passed
  through the same Reuters stripping as v2 in 6_full_evaluation.py.

  The title-only models were not saved by 8_style_markers.py, so this script
  retrains them exactly as there (v2 headlines, M1 split, random_state=42) and
  checks that they reproduce results/title_only.csv before using them.

  Small test sets give noisy numbers, so every F1 also gets a 95% bootstrap
  confidence interval (2,000 resamples of the test rows, seed 42).

  The short-view model (model_family "short_view_model"; formerly called the
  "WhyFake model", trained in the WhyFake app folder) is tested on the same
  four sets for comparison with v2 Logistic Regression. It is also TF-IDF + Logistic Regression on ISOT, but trained on full articles
  PLUS titles and first 2 / 4 sentences, with its OWN preprocessing
  (textprep.preprocess: v2 Reuters removal + source boilerplate removal such
  as "image via", "Getty Images", tweet links; no NLTK tokenizer). Input is
  title + " . " + text, exactly as in its training script. Before testing,
  the script re-scores it on its own ISOT test split and checks that this
  reproduces results/app_model_metrics.csv; that F1 (full articles) is its
  in-dataset F1 for the drop. It never saw McIntire or the hand-collected data.

Reads
  whyfake_app/  textprep.py, models/app_model.pkl,
       models/app_vectorizer.pkl, results/app_model_metrics.csv (short-view model)
  models/original/*.pkl, models/v2/*.pkl     (M1 models and vectorizers)
  results/results.csv, results/title_only.csv (in-dataset scores for the F1 drop)
  data/fake_or_real_news.csv, data/ood_handcollected.csv, data/ood_links.csv
  data/clean_original.csv, data/clean_v2.csv, data/True.csv, data/Fake.csv
       (ISOT overlap check and title-only retraining)
Writes
  results/ood_results.csv    one row per (test set, model family, model): sizes,
                             accuracy, precision, recall, F1 (%), F1 95% CI,
                             confusion counts, % predicted real, in-dataset F1, F1 drop
  results/ood_datasets.csv   one row per test set: sizes, rows dropped, mean
                             word counts, overlap with ISOT, style-marker rates
  results/figures/ood_f1.png
  results/figures/ood_shortview_vs_v2lr.png

Run from the scripts/ folder:
  python 9_out_of_distribution.py
Takes about 2-3 minutes (preprocessing McIntire, retraining title-only models).
"""

import os
import re
import time
import pickle
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix)

# ----------------------------------------------------------------------------
# Settings -- identical to M1 / M3
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8)
N_BOOT = 2000
MODEL_ORDER = ["Logistic Regression", "Naive Bayes", "Random Forest", "Linear SVM"]
MODEL_COLORS = {"Logistic Regression": "#2a78d6", "Naive Bayes": "#eb6834",
                "Random Forest": "#1baf7a", "Linear SVM": "#eda100"}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(FIG_DIR, exist_ok=True)

# The short-view model lives in the WhyFake app folder next to this one
WHYFAKE_DIR = os.path.join(BASE_DIR, "whyfake_app")   # the WhyFake app folder
SHORTVIEW_NAME = "short-view model"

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


# Same ablation rules as 6_full_evaluation.py
DATELINE_RE = re.compile(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", re.IGNORECASE)
REUTERS_RE = re.compile(r"reuters", re.IGNORECASE)


def strip_dateline(text):
    return DATELINE_RE.sub("", str(text), count=1)


def strip_all_reuters(text):
    return REUTERS_RE.sub(" ", str(text))


def raw_original(title, body):
    return f"{title} {body}"


def raw_v2(title, body):
    """v2 rule: dateline removed from the body, then every 'reuters' removed."""
    return strip_all_reuters(f"{title} {strip_dateline(body)}")


# Style markers from M3 (same rules as part (c) of 8_style_markers.py)
def marker_rates(title, body, label):
    title, body, label = pd.Series(title), pd.Series(body), np.asarray(label)
    hits = {
        "said": body.str.contains(r"\bsaid\b", case=False, regex=True),
        "featured_image": body.str.contains("featured image", case=False, regex=False),
        "image_via": body.str.contains("image via", case=False, regex=False),
        "video_watch_title": title.str.contains(r"\b(?:VIDEO|WATCH)\b", case=True, regex=True),
    }
    out = {}
    for name, h in hits.items():
        h = h.values
        out[f"{name}_real_pct"] = round(h[label == 1].mean() * 100, 1)
        out[f"{name}_fake_pct"] = round(h[label == 0].mean() * 100, 1)
    return out


# ----------------------------------------------------------------------------
# Test sets. Each is a dict: name, title, body, label (+ info for ood_datasets.csv)
# ----------------------------------------------------------------------------
def load_mcintire(isot_texts):
    path = os.path.join(DATA_DIR, "fake_or_real_news.csv")
    df = pd.read_csv(path)
    print(f"\n[a] McIntire Fake or Real News: {path}")
    print(f"    columns: {list(df.columns)}")
    print(f"    rows: {len(df):,}")
    print(f"    label values: {df['label'].value_counts(dropna=False).to_dict()}")

    n_start = len(df)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["label"].isin(["REAL", "FAKE"])]
    n_bad_label = n_start - len(df)
    df["y"] = (df["label"] == "REAL").astype(int)    # REAL -> 1, FAKE -> 0

    empty_body = df["text"].str.strip() == ""
    n_empty_body = int(empty_body.sum())
    df = df[~empty_body]
    df["clean_original"] = [preprocess_text(raw_original(t, b)) for t, b in zip(df.title, df.text)]
    empty_clean = df["clean_original"].str.strip() == ""
    n_empty_clean = int(empty_clean.sum())
    df = df[~empty_clean]
    before = len(df)
    df = df.drop_duplicates(subset="clean_original", keep="first").reset_index(drop=True)
    n_dup = before - len(df)
    in_isot = df["clean_original"].isin(isot_texts)
    print(f"    dropped: {n_bad_label} unknown label, {n_empty_body} empty body text, "
          f"{n_empty_clean} empty after preprocessing, {n_dup} exact duplicates "
          f"-> {len(df):,} articles ({df.y.sum():,} real / {(df.y == 0).sum():,} fake)")
    print(f"    articles also present word-for-word in ISOT: {int(in_isot.sum())}")
    info = {"rows_in_file": n_start, "dropped_unknown_label": n_bad_label,
            "dropped_empty_body": n_empty_body, "dropped_empty_after_preprocessing": n_empty_clean,
            "dropped_duplicates": n_dup, "identical_to_an_isot_article": int(in_isot.sum())}
    return dict(name="McIntire", title=df.title.values, body=df.text.values,
                label=df.y.values, info=info)


def load_handcollected():
    hand = pd.read_csv(os.path.join(DATA_DIR, "ood_handcollected.csv"))
    links = pd.read_csv(os.path.join(DATA_DIR, "ood_links.csv"))[["url", "notes"]]
    df = hand.merge(links, on="url", how="left", validate="one_to_one")
    assert len(df) == len(hand) and df["notes"].notna().sum() > 0, "url join failed"
    print(f"\n[b] Hand-collected set: {len(df)} rows "
          f"({(df.label == 1).sum()} real / {(df.label == 0).sum()} fake); notes joined on url")

    # Real articles were saved as "headline\nbody"; split at the first line break
    parts = df["text"].astype(str).str.strip().str.split("\n", n=1, expand=True)
    df["head"] = parts[0].str.strip()
    df["rest"] = parts[1].fillna("").str.strip()

    sets = []
    sets.append(dict(name="Hand: as collected", title=df["head"].values, body=df["rest"].values,
                     label=df.label.values, info={"rows_in_file": len(df)}))

    # b2: real -> headline + first sentence of the body; fake rows unchanged
    first_sentence = df["rest"].apply(lambda s: sent_tokenize(s)[0] if s else "")
    is_real = df.label == 1
    body_b2 = np.where(is_real, first_sentence, df["rest"])
    sets.append(dict(name="Hand: length-matched", title=df["head"].values, body=body_b2,
                     label=df.label.values, info={"rows_in_file": len(df)}))

    # b3: fake rows only if notes start with "verbatim"; all real rows
    verbatim = df["notes"].fillna("").str.strip().str.lower().str.startswith("verbatim")
    keep = (is_real | verbatim).values
    sets.append(dict(name="Hand: verbatim fakes", title=df["head"].values[keep],
                     body=df["rest"].values[keep], label=df.label.values[keep],
                     info={"rows_in_file": len(df), "fake_rows_dropped_not_verbatim": int((~keep).sum())}))
    print(f"    b3 keeps {int((verbatim & ~is_real).sum())} fake rows whose notes start with 'verbatim'")
    return sets


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def slug(name):
    return name.lower().replace(" ", "_")


def load_m1_models(version):
    ver_dir = os.path.join(MODELS_DIR, version)
    with open(os.path.join(ver_dir, "vectorizer.pkl"), "rb") as f:
        vec = pickle.load(f)
    models = {}
    for name in MODEL_ORDER:
        with open(os.path.join(ver_dir, f"{slug(name)}.pkl"), "rb") as f:
            models[name] = pickle.load(f)
    return vec, models


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }


def retrain_title_only():
    """Rebuild the M3 title-only models exactly as in 8_style_markers.py (part b)."""
    print("\nRetraining the M3 title-only models (v2 headlines, M1 split)...")
    df = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"))
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]
    df = df.drop_duplicates(subset="cleaned_text", keep="first")
    df = df.reset_index(names="orig_row")
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE,
                                         stratify=df["label"], random_state=RANDOM_STATE)
    true_df = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    fake_df = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    raw = pd.concat([true_df, fake_df], ignore_index=True)
    titles = raw["title"].fillna("").apply(strip_all_reuters).apply(preprocess_text).values

    def take(split_df):
        t = titles[split_df["orig_row"].values]
        y = split_df["label"].values
        keep = np.array([s.strip() != "" for s in t])
        return t[keep], y[keep]

    t_tr, y_tr = take(train_df)
    t_te, y_te = take(test_df)
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_tr = vec.fit_transform(t_tr)
    X_te = vec.transform(t_te)

    ref = pd.read_csv(os.path.join(RESULTS_DIR, "title_only.csv")).set_index("model")["f1"]
    models = {}
    for name, model in get_models().items():
        model.fit(X_tr, y_tr)
        got = f1_score(y_te, model.predict(X_te), pos_label=1) * 100
        status = "OK" if abs(got - ref[name]) < 0.01 else "MISMATCH - investigate"
        print(f"    {name:<20} F1 {got:.2f} vs title_only.csv {ref[name]:.2f}  {status}")
        models[name] = model
    return vec, models


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0) * 100,
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0) * 100,
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0) * 100,
    }


def bootstrap_f1_ci(y_true, y_pred, rng):
    """95% percentile interval of F1 over N_BOOT resamples of the test rows."""
    n = len(y_true)
    scores = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        scores[i] = f1_score(y_true[idx], y_pred[idx], pos_label=1, zero_division=0) * 100
    return np.percentile(scores, 2.5), np.percentile(scores, 97.5)


def evaluate(test_set, family, vec, models, prep, in_dataset_f1, clean=preprocess_text):
    """prep(title, body) -> raw string; clean(raw) -> preprocessed text for the vectorizer.
    clean is the thesis preprocess_text() except for the short-view model (its own textprep)."""
    texts = [clean(prep(t, b)) for t, b in zip(test_set["title"], test_set["body"])]
    X = vec.transform(texts)
    y = np.asarray(test_set["label"]).astype(int)
    empty_vec = int((X.getnnz(axis=1) == 0).sum())   # rows with no known vocabulary word
    rows = []
    for name in models:
        pred = models[name].predict(X)
        m = metrics(y, pred)
        lo, hi = bootstrap_f1_ci(y, pred, np.random.default_rng(RANDOM_STATE))
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        ref = in_dataset_f1[name]
        rows.append({"test_set": test_set["name"], "model_family": family, "model": name,
                     "n": len(y), "n_real": int(y.sum()), "n_fake": int((y == 0).sum()),
                     "rows_with_no_vocabulary_word": empty_vec,
                     **m, "f1_ci_low": lo, "f1_ci_high": hi,
                     "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                     "pct_predicted_real": pred.mean() * 100,
                     "in_dataset_f1": ref, "f1_drop": ref - m["f1"]})
    return rows


# ----------------------------------------------------------------------------
# The short-view model (trained in the WhyFake app folder, whyfake_app)
# ----------------------------------------------------------------------------
def load_short_view():
    """Load the short-view model, its vectorizer and its own textprep.py.
    Returns (vec, {"short-view model": model}, textprep module), or None if the folder is missing."""
    if not os.path.isdir(WHYFAKE_DIR):
        print(f"\n!!! WhyFake folder not found: {WHYFAKE_DIR}\n!!! short_view_model rows will be MISSING")
        return None
    spec = importlib.util.spec_from_file_location("whyfake_textprep",
                                                  os.path.join(WHYFAKE_DIR, "textprep.py"))
    textprep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(textprep)
    with open(os.path.join(WHYFAKE_DIR, "models", "app_vectorizer.pkl"), "rb") as f:
        vec = pickle.load(f)
    with open(os.path.join(WHYFAKE_DIR, "models", "app_model.pkl"), "rb") as f:
        model = pickle.load(f)
    return vec, {SHORTVIEW_NAME: model}, textprep


def check_short_view(vec, model, textprep):
    """Re-score the model on its own ISOT test split (same steps as
    training/train_app_model.py, 'full' view). If this reproduces the F1 in
    results/app_model_metrics.csv, the textprep.py we use is the one it was trained with.
    Returns that reference F1 (used as the in-dataset F1 for the drop)."""
    t = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    f = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    t["label"], f["label"] = 1, 0
    df = pd.concat([t, f], ignore_index=True).fillna("")
    df["clean"] = (df["title"] + " . " + df["text"]).map(textprep.preprocess)
    df = df[df["clean"].str.len() > 0].drop_duplicates("clean").reset_index(drop=True)
    _, test = train_test_split(df, test_size=TEST_SIZE, stratify=df["label"], random_state=RANDOM_STATE)
    got = f1_score(test["label"], model.predict(vec.transform(test["clean"])), pos_label=1) * 100
    ref_tab = pd.read_csv(os.path.join(WHYFAKE_DIR, "results", "app_model_metrics.csv"))
    ref = ref_tab[(ref_tab.model == "app_v3_augmented") & (ref_tab.view == "full")]["f1"].iloc[0]
    status = "OK" if abs(got - ref) < 0.01 else "MISMATCH - textprep.py may have changed since training"
    print(f"    short-view model on its own ISOT test split ({len(test):,} articles): "
          f"F1 {got:.2f} vs app_model_metrics.csv {ref:.2f}  {status}")
    return ref


def short_view_raw(title, body):
    """Same join as training/train_app_model.py: title + ' . ' + text."""
    return f"{title} . {body}"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_short_view_vs_v2lr(res, path):
    """Short-view model vs v2 Logistic Regression on each OOD test set, with 95% CIs."""
    panels = ["McIntire", "Hand: as collected", "Hand: length-matched", "Hand: verbatim fakes"]
    series = [("v2", "Logistic Regression", "v2 Logistic Regression (thesis)",
               dict(color=MODEL_COLORS["Logistic Regression"], alpha=0.5, hatch="//")),
              ("short_view_model", SHORTVIEW_NAME, "short-view model (titles + opening sentences)",
               dict(color=MODEL_COLORS["Logistic Regression"], alpha=1.0, hatch=None))]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(panels))
    w = 0.36
    for i, (fam, model, label, style) in enumerate(series):
        sub = res[(res.model_family == fam) & (res.model == model)].set_index("test_set").loc[panels]
        f1 = sub["f1"].values
        err = np.vstack([f1 - sub["f1_ci_low"].values, sub["f1_ci_high"].values - f1])
        bars = ax.bar(x + (i - 0.5) * w, f1, w * 0.92, label=label, edgecolor="white",
                      linewidth=0.8, yerr=err, ecolor="#555555", capsize=3,
                      error_kw=dict(linewidth=0.9), **style)
        ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=10, color="#333333")
    ax.set_xticks(x, labels=[p.replace("Hand: ", "Hand-collected:\n") for p in panels], fontsize=8.5)
    ax.set_ylabel("F1 (%), real = positive class (bars: 95% bootstrap CI)")
    ax.set_ylim(0, 110)
    ax.set_title("Short-view model vs thesis v2 Logistic Regression, out of distribution", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)



def plot_ood(res, path):
    panels = ["McIntire", "Hand: as collected", "Hand: length-matched", "Hand: verbatim fakes"]
    families = [("original", "Original models", dict(alpha=1.0, hatch=None)),
                ("v2", "v2 models (Reuters removed)", dict(alpha=0.5, hatch="//")),
                ("title-only v2", "Title-only models (M3)", dict(alpha=0.2, hatch="..")) ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.4), sharey=True)
    w = 0.27
    for ax, panel in zip(axes, panels):
        sub = res[res.test_set == panel]
        fams = [f for f in families if (sub.model_family == f[0]).any()]
        x = np.arange(len(MODEL_ORDER))
        offsets = (np.arange(len(fams)) - (len(fams) - 1) / 2) * w
        for (fam, _, style), off in zip(fams, offsets):
            vals = sub[sub.model_family == fam].set_index("model").loc[MODEL_ORDER, "f1"].values
            bars = ax.bar(x + off, vals, w * 0.92, color=[MODEL_COLORS[m] for m in MODEL_ORDER],
                          alpha=style["alpha"], hatch=style["hatch"], edgecolor="white", linewidth=0.8)
            ax.bar_label(bars, fmt="%.0f", fontsize=6.5, padding=1.5, color="#333333")
        n = int(sub["n"].iloc[0])
        ax.set_title(f"{panel}\n(n = {n:,})", fontsize=9.5)
        ax.set_xticks(x, labels=["LR", "NB", "RF", "SVM"], fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("F1 (%), real = positive class")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="#888888", alpha=s["alpha"], hatch=s["hatch"],
                             edgecolor="white") for _, _, s in families]
    fig.legend(handles, [lab for _, lab, _ in families], loc="lower center", ncol=3,
               frameon=False, fontsize=8.5)
    fig.suptitle("Out-of-distribution F1 of the ISOT-trained models (in-dataset F1: 94-99.7%)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("M4 - OUT-OF-DISTRIBUTION EVALUATION (original + v2 models)")
    print("=" * 70)
    t_start = time.time()

    isot_texts = set(pd.read_csv(os.path.join(DATA_DIR, "clean_original.csv"))["cleaned_text"].dropna())
    test_sets = [load_mcintire(isot_texts)] + load_handcollected()

    m1 = pd.read_csv(os.path.join(RESULTS_DIR, "results.csv"))
    ref = {v: m1[m1.version == v].set_index("model")["f1"].to_dict() for v in ("original", "v2")}
    ref_title = pd.read_csv(os.path.join(RESULTS_DIR, "title_only.csv")).set_index("model")["f1"].to_dict()

    vec_o, models_o = load_m1_models("original")
    vec_2, models_2 = load_m1_models("v2")
    vec_t, models_t = retrain_title_only()
    short_view = load_short_view()
    if short_view is not None:
        vec_w, models_w, textprep = short_view
        print("\nChecking the short-view model against its own training results...")
        ref_w = {SHORTVIEW_NAME: check_short_view(vec_w, models_w[SHORTVIEW_NAME], textprep)}

    rows, ds_rows = [], []
    for ts in test_sets:
        rows += evaluate(ts, "original", vec_o, models_o, raw_original, ref["original"])
        rows += evaluate(ts, "v2", vec_2, models_2, raw_v2, ref["v2"])
        if ts["name"] == "Hand: length-matched":
            rows += evaluate(ts, "title-only v2", vec_t, models_t, raw_v2, ref_title)
        if short_view is not None:
            rows += evaluate(ts, "short_view_model", vec_w, models_w, short_view_raw, ref_w,
                             clean=textprep.preprocess)
        words = np.array([len(f"{t} {b}".split()) for t, b in zip(ts["title"], ts["body"])])
        y = np.asarray(ts["label"])
        ds_rows.append({"test_set": ts["name"], "n": len(y), "n_real": int(y.sum()),
                        "n_fake": int((y == 0).sum()),
                        "mean_words_real": round(words[y == 1].mean(), 1),
                        "mean_words_fake": round(words[y == 0].mean(), 1),
                        **ts["info"], **marker_rates(ts["title"], ts["body"], y)})

    res = pd.DataFrame(rows)
    pct = ["accuracy", "precision", "recall", "f1", "f1_ci_low", "f1_ci_high",
           "pct_predicted_real", "in_dataset_f1", "f1_drop"]
    res[pct] = res[pct].astype(float).round(2)
    res.to_csv(os.path.join(RESULTS_DIR, "ood_results.csv"), index=False)
    ds = pd.DataFrame(ds_rows)
    ds.to_csv(os.path.join(RESULTS_DIR, "ood_datasets.csv"), index=False)
    plot_ood(res, os.path.join(FIG_DIR, "ood_f1.png"))
    if short_view is not None:
        plot_short_view_vs_v2lr(res, os.path.join(FIG_DIR, "ood_shortview_vs_v2lr.png"))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nTest sets:")
    print(ds.to_string(index=False))
    print("\nResults (%):")
    print(res[["test_set", "model_family", "model", "n", "accuracy", "precision", "recall", "f1",
               "f1_ci_low", "f1_ci_high", "pct_predicted_real", "in_dataset_f1", "f1_drop"]]
          .to_string(index=False))
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min. Files written:")
    print("  results/ood_results.csv, results/ood_datasets.csv,")
    print("  results/figures/ood_f1.png, results/figures/ood_shortview_vs_v2lr.png")


if __name__ == "__main__":
    main()
