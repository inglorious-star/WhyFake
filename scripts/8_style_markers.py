"""
8_style_markers.py  --  FYDP Phase-II, experiment M3
=====================================================
Question this answers
  M1 showed that removing every "Reuters" cue (dataset v2) costs only ~0.5-1.6 F1
  points. Does that mean the models now detect fake news from CONTENT? Or have
  they just switched to the NEXT stylistic marker (Reuters house style such as
  "said", weekday names or agency phrases; tabloid words such as "video",
  "watch" or "featured image" in the fake articles)?
  Two tests:

  (a) Feature-removal curve (on v2)
      1. Same 39,069 articles and the same 80/20 split (random_state=42) as M1.
      2. Fit TF-IDF on the training split and train Random Forest. Rank the
         5,000 features by RF importance (computed on TRAINING data only).
      3. For k = 0, 10, 25, 50, 100, 250, 500: delete the top-k features from
         the vocabulary, re-fit TF-IDF with the remaining vocabulary (so IDF
         weights and the L2 length normalisation are recomputed without the
         removed words), retrain Logistic Regression and Random Forest, and
         score them on the test split.
      Interpretation: if F1 drops steeply once a few dozen words are removed,
      the models rely on a small set of markers. If the curve stays flat, the
      signal is spread over many words, which is more consistent with content.
      The ranking is fixed from the k=0 model (it is not recomputed after each
      removal). Removing a unigram such as "said" does NOT remove bigrams that
      contain it (e.g. "said statement"). Those are separate features and are
      removed only if they are themselves in the top k.
      k=0 uses exactly the M1 v2 vocabulary and split, so its LR and RF scores
      must equal the v2 rows of results/results.csv (the script prints this check).

  (b) Title-only models (v2 titles)
      Train all 4 models on the headline only (with "reuters" removed, as in v2).
      Headlines contain no dateline and no body text. If they still separate
      real from fake well, the headline style alone (wording, topic choice) is
      a strong cue.
      The same articles and the same train/test split as M1 are used. Articles
      whose headline is empty after preprocessing are dropped from that split.
      Many ISOT headlines are repeated, so the script also reports how many
      test headlines also appear in the training set, and gives F1 on the
      test headlines that do NOT appear there (f1_unseen_titles).

  (c) Style-marker counts (no model involved)
      Share of real and fake articles that contain four markers found in (a):
        "featured image" in the text, "image via" in the text (case ignored),
        VIDEO or WATCH as a whole capitalised word in the title (case-sensitive,
        so "Watchdog" or "video" in normal prose do not count), and the word
        "said" in the text (whole word, case ignored).
      Counted twice: on the raw files (44,898 articles, what we first checked by
      hand) and on the 39,069 deduplicated articles that every experiment uses.
      Run only this part with:  python 8_style_markers.py --markers-only

Reads
  data/clean_v2.csv           (preprocessed v2 title+text, written by 6_full_evaluation.py)
  data/True.csv, data/Fake.csv (raw headlines for part b)
  results/results.csv          (only to check that k=0 reproduces M1)
Writes
  results/style_removal_curve.csv     one row per (k, model): accuracy, precision, recall, F1 (%)
  results/style_removed_features.csv  top 500 features by RF importance (rank, feature, importance)
  results/title_only.csv              one row per model: sizes, duplicate-title counts, metrics (%)
  results/style_marker_counts.csv     one row per (marker, scope): article counts and % in real / fake
  results/figures/style_removal_curve.png
  results/figures/title_only_f1.png

Run from the scripts/ folder:
  python 8_style_markers.py
Takes roughly 10-15 minutes (7 TF-IDF fits, 14 model fits for part a, about 1 min for part b).
"""

import os
import re
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ----------------------------------------------------------------------------
# Settings -- identical to M1 (6_full_evaluation.py)
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8)
K_VALUES = [0, 10, 25, 50, 100, 250, 500]
MODEL_ORDER = ["Logistic Regression", "Naive Bayes", "Random Forest", "Linear SVM"]
MODEL_COLORS = {"Logistic Regression": "#2a78d6", "Naive Bayes": "#eb6834",
                "Random Forest": "#1baf7a", "Linear SVM": "#eda100"}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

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


# Same v2 rule as 6_full_evaluation.py (the dateline rule only affects the body text)
REUTERS_RE = re.compile(r"reuters", re.IGNORECASE)


def strip_all_reuters(text):
    return REUTERS_RE.sub(" ", str(text))


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }


def metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred) * 100,
        "precision": precision_score(y_true, y_pred, pos_label=1) * 100,
        "recall": recall_score(y_true, y_pred, pos_label=1) * 100,
        "f1": f1_score(y_true, y_pred, pos_label=1) * 100,
    }


def load_v2_with_split():
    """Load clean_v2.csv, clean it exactly like M1's clean_and_dedupe(), and
    reproduce M1's train/test split. Keeps 'orig_row' = row number in
    True+Fake (needed to fetch the matching headline in part b)."""
    df = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"))
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]
    df = df.drop_duplicates(subset="cleaned_text", keep="first")
    df = df.reset_index(names="orig_row")
    # Same call as M1 on the same rows and labels -> the same split positions
    train_df, test_df = train_test_split(df, test_size=TEST_SIZE,
                                         stratify=df["label"], random_state=RANDOM_STATE)
    return df, train_df, test_df


# ----------------------------------------------------------------------------
# Part (a): feature-removal curve
# ----------------------------------------------------------------------------
def removal_curve(train_df, test_df):
    print("\n[a] Feature-removal curve on v2")
    y_tr, y_te = train_df["label"].values, test_df["label"].values

    # Step 1: the M1 v2 vectorizer and an RF to rank features (training data only)
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_tr = vec.fit_transform(train_df["cleaned_text"])
    features = vec.get_feature_names_out()
    rf = get_models()["Random Forest"].fit(X_tr, y_tr)
    order = np.argsort(rf.feature_importances_)[::-1]
    ranked = pd.DataFrame({"rank": np.arange(1, len(order) + 1),
                           "feature": features[order],
                           "rf_importance": rf.feature_importances_[order].round(5)})
    ranked.head(max(K_VALUES)).to_csv(
        os.path.join(RESULTS_DIR, "style_removed_features.csv"), index=False)
    print("    top 15 features: " + ", ".join(ranked["feature"].head(15)))
    del X_tr, rf

    # Step 2: remove the top k, refit TF-IDF on the remaining vocabulary, retrain
    rows = []
    for k in K_VALUES:
        t0 = time.time()
        removed = set(ranked["feature"].head(k))
        kept = [f for f in features if f not in removed]  # keeps alphabetical order
        # With a fixed vocabulary, min_df/max_df/max_features are not needed:
        # the vocabulary already passed those filters in step 1.
        vec_k = TfidfVectorizer(vocabulary=kept, ngram_range=TFIDF_PARAMS["ngram_range"])
        X_tr = vec_k.fit_transform(train_df["cleaned_text"])
        X_te = vec_k.transform(test_df["cleaned_text"])
        line = []
        for name in ["Logistic Regression", "Random Forest"]:
            model = get_models()[name].fit(X_tr, y_tr)
            m = metrics(y_te, model.predict(X_te))
            rows.append({"k_removed": k, "features_kept": len(kept), "model": name, **m})
            line.append(f"{name.split()[0][:4]} F1 {m['f1']:.2f}")
        print(f"    k={k:>3}: " + " | ".join(line) + f"   ({time.time() - t0:.0f}s)")

    curve = pd.DataFrame(rows)
    curve[["accuracy", "precision", "recall", "f1"]] = \
        curve[["accuracy", "precision", "recall", "f1"]].round(2)
    curve.to_csv(os.path.join(RESULTS_DIR, "style_removal_curve.csv"), index=False)
    return curve, ranked


def check_against_m1(curve):
    """k=0 must reproduce the v2 rows of results/results.csv (M1)."""
    path = os.path.join(RESULTS_DIR, "results.csv")
    if not os.path.exists(path):
        print("    (results/results.csv not found, skipping the M1 check)")
        return
    m1 = pd.read_csv(path)
    for name in ["Logistic Regression", "Random Forest"]:
        ref = m1[(m1.version == "v2") & (m1.model == name)]["f1"].iloc[0]
        got = curve[(curve.k_removed == 0) & (curve.model == name)]["f1"].iloc[0]
        status = "OK" if abs(ref - got) < 0.01 else "MISMATCH - investigate"
        print(f"    check k=0 vs M1 v2, {name}: {got:.2f} vs {ref:.2f}  {status}")


def plot_curve(curve, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(K_VALUES))  # evenly spaced; k values are not to scale
    for name in ["Logistic Regression", "Random Forest"]:
        y = curve[curve.model == name].sort_values("k_removed")["f1"].values
        ax.plot(x, y, color=MODEL_COLORS[name], linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, label=name)
        for xi, yi in zip(x, y):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7, color=MODEL_COLORS[name])
    ax.set_xticks(x, labels=[str(k) for k in K_VALUES])
    ax.set_xlabel("Top-k Random Forest features removed from the vocabulary (k, not to scale)")
    ax.set_ylabel("F1 (%) on the v2 test split")
    ax.set_title("Feature-removal curve (v2): how fast does F1 fall?", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Part (b): title-only models
# ----------------------------------------------------------------------------
def title_only(train_df, test_df):
    print("\n[b] Title-only models (v2 headlines)")
    true_df = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    fake_df = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    raw = pd.concat([true_df, fake_df], ignore_index=True)  # same row order as M1
    labels_raw = np.r_[np.ones(len(true_df), int), np.zeros(len(fake_df), int)]
    titles = raw["title"].fillna("").apply(strip_all_reuters).apply(preprocess_text).values

    def take(split_df):
        t = titles[split_df["orig_row"].values]
        y = split_df["label"].values
        assert (labels_raw[split_df["orig_row"].values] == y).all(), "row alignment broken"
        keep = np.array([s.strip() != "" for s in t])
        return t[keep], y[keep], int((~keep).sum())

    t_tr, y_tr, empty_tr = take(train_df)
    t_te, y_te, empty_te = take(test_df)
    seen = np.isin(t_te, np.unique(t_tr))  # test headline also present in training
    print(f"    train {len(t_tr):,} / test {len(t_te):,} headlines "
          f"(dropped {empty_tr} + {empty_te} empty); "
          f"{seen.sum():,} test headlines also appear in training")

    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_tr = vec.fit_transform(t_tr)
    X_te = vec.transform(t_te)

    rows = []
    for name, model in get_models().items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        m = metrics(y_te, pred)
        f1_unseen = f1_score(y_te[~seen], pred[~seen], pos_label=1) * 100
        rows.append({"model": name, "train_titles": len(t_tr), "test_titles": len(t_te),
                     "empty_titles_dropped": empty_tr + empty_te,
                     "vocabulary_size": len(vec.vocabulary_),
                     "test_titles_seen_in_train": int(seen.sum()),
                     **m, "f1_unseen_titles": f1_unseen})
        print(f"    {name:<20} F1 {m['f1']:6.2f}%   F1 on unseen headlines {f1_unseen:6.2f}%")

    table = pd.DataFrame(rows)
    pct = ["accuracy", "precision", "recall", "f1", "f1_unseen_titles"]
    table[pct] = table[pct].round(2)
    table.to_csv(os.path.join(RESULTS_DIR, "title_only.csv"), index=False)
    return table


def plot_title_only(table, path):
    """Title-only F1 next to full-text v2 F1 (from results/results.csv, M1)."""
    m1_path = os.path.join(RESULTS_DIR, "results.csv")
    full = None
    if os.path.exists(m1_path):
        m1 = pd.read_csv(m1_path)
        full = m1[m1.version == "v2"].set_index("model")["f1"]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(MODEL_ORDER))
    w = 0.38
    t = table.set_index("model").loc[MODEL_ORDER, "f1"].values
    colors = [MODEL_COLORS[m] for m in MODEL_ORDER]
    if full is not None:
        f = full.loc[MODEL_ORDER].values
        b1 = ax.bar(x - w / 2, f, w, color=colors, label="Title + text (v2, M1)")
        b2 = ax.bar(x + w / 2, t, w, color=colors, alpha=0.45, hatch="//",
                    edgecolor="white", label="Title only (v2)")
        ax.bar_label(b1, fmt="%.2f", fontsize=7, padding=2)
        ax.bar_label(b2, fmt="%.2f", fontsize=7, padding=2)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    else:
        b2 = ax.bar(x, t, 0.6, color=colors)
        ax.bar_label(b2, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, labels=MODEL_ORDER, fontsize=8)
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(50, 100)  # F1 of a random guess is roughly 50%; the axis starts there
    ax.set_title("Headline only vs full article (v2)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Part (c): style-marker counts
# ----------------------------------------------------------------------------
# (marker name, column searched, regex, case-sensitive?)
MARKERS = [
    ("featured image", "text", r"featured image", False),
    ("image via", "text", r"image via", False),
    ("VIDEO or WATCH", "title", r"\b(?:VIDEO|WATCH)\b", True),
    ("said", "text", r"\bsaid\b", False),
]


def marker_counts(dedup_rows):
    """dedup_rows: positions in True+Fake of the 39,069 deduplicated articles."""
    print("\n[c] Style-marker counts")
    true_df = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
    fake_df = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))
    raw = pd.concat([true_df, fake_df], ignore_index=True)  # same row order as M1
    raw["label"] = np.r_[np.ones(len(true_df), int), np.zeros(len(fake_df), int)]
    scopes = {"raw (44,898)": raw, "deduplicated (39,069)": raw.iloc[dedup_rows]}

    rows = []
    for scope, d in scopes.items():
        for name, col, pattern, case in MARKERS:
            hit = d[col].fillna("").str.contains(pattern, case=case, regex=True)
            real, fake = d["label"] == 1, d["label"] == 0
            row = {"marker": name, "searched_in": col, "regex": pattern, "case_sensitive": case,
                   "scope": scope, "real_articles": int(real.sum()), "fake_articles": int(fake.sum()),
                   "real_with_marker": int(hit[real].sum()), "fake_with_marker": int(hit[fake].sum()),
                   "real_pct": round(hit[real].mean() * 100, 1),
                   "fake_pct": round(hit[fake].mean() * 100, 1)}
            rows.append(row)
            print(f"    {scope:<22} {name:<15} real {row['real_pct']:5.1f}%   fake {row['fake_pct']:5.1f}%")
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "style_marker_counts.csv"), index=False)
    return table


# ----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("M3 - STYLE MARKERS: feature-removal curve + title-only models (v2)")
    print("=" * 70)
    t_start = time.time()

    df, train_df, test_df = load_v2_with_split()
    print(f"\n{len(df):,} articles; train {len(train_df):,} / test {len(test_df):,} (same split as M1)")

    marker_counts(df["orig_row"].values)
    if "--markers-only" in sys.argv:
        print("\nDONE (--markers-only). File written: results/style_marker_counts.csv")
        return

    curve, ranked = removal_curve(train_df, test_df)
    check_against_m1(curve)
    plot_curve(curve, os.path.join(FIG_DIR, "style_removal_curve.png"))

    table = title_only(train_df, test_df)
    plot_title_only(table, os.path.join(FIG_DIR, "title_only_f1.png"))

    pd.set_option("display.width", 200)
    print("\nFeature-removal curve (F1 %):")
    print(curve.pivot(index="k_removed", columns="model", values="f1").to_string())
    print("\nTitle-only models:")
    print(table[["model", "accuracy", "precision", "recall", "f1", "f1_unseen_titles"]].to_string(index=False))
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min. Files written:")
    print("  results/style_removal_curve.csv, style_removed_features.csv, title_only.csv,")
    print("  results/style_marker_counts.csv")
    print("  results/figures/style_removal_curve.png, title_only_f1.png")


if __name__ == "__main__":
    main()
