"""
7_cross_validation.py  --  FYDP Phase-II, experiment M2
========================================================
Question this answers
  M1 (6_full_evaluation.py) used ONE 80/20 split. A single split cannot tell us
  whether a difference such as "Random Forest drops 1.58 F1 points when Reuters is
  removed" is real or just luck of that split. M2 repeats the evaluation with
  10-fold stratified cross-validation and tests the differences statistically.

What it does
  1. Reads the cached, preprocessed versions data/clean_original.csv, clean_v1.csv,
     clean_v2.csv (written by 6_full_evaluation.py) and drops empty texts and exact
     duplicates exactly as M1 does -> 39,069 articles. These are the SAME rows in
     all three versions (checked at run time), so...
  2. ...one set of 10 stratified folds (random_state=42) is used for every version
     and every model. Every comparison is therefore PAIRED: fold 3 of "RF on
     original" is tested on exactly the same articles as fold 3 of "RF on v2".
  3. In each fold: TF-IDF is fitted on the 9 training folds only, then the 4 models
     are trained and scored on the held-out fold (F1 with pos_label=1 = real).
     Note: the TF-IDF fit is shared by the 4 models of a fold instead of being
     repeated inside 4 separate Pipelines. TF-IDF is deterministic, so this gives
     identical numbers to a Pipeline, with 4x fewer fits (each fit ~1 min, and the
     machine has too little RAM to run them in parallel). No test-fold text ever
     reaches the vectorizer.
  4. Significance tests on the 10 paired per-fold F1 differences:
       - paired t-test (scipy.stats.ttest_rel), the standard textbook test;
       - Nadeau & Bengio (2003) corrected resampled t-test. The 10 training sets
         overlap by ~89%, so fold scores are not independent and the plain t-test
         overstates significance. The correction inflates the variance by
         (1/k + n_test/n_train). This is the test we treat as PRIMARY;
       - Holm-Bonferroni adjustment of the corrected p-values, separately within
         each family of comparisons (we run many tests, so some would be
         "significant" by chance otherwise).
     Families:
       A. versions  - same model, different dataset version (the research question):
                      4 models x 3 pairs (original-v1, original-v2, v1-v2) = 12 tests
       B. models    - same version, different models: 3 versions x 6 pairs = 18 tests

Reads
  data/clean_original.csv, data/clean_v1.csv, data/clean_v2.csv
Writes
  results/cv_fold_scores.csv           one row per (version, model, fold)
  results/cv_summary.csv               mean and SD of each metric over the 10 folds (%)
  results/cv_significance_versions.csv family A (thesis table for the research question)
  results/cv_significance_models.csv   family B
  results/figures/cv_f1_by_version.png per-fold F1, one panel per model, folds joined

Run from the scripts/ folder:
  python 7_cross_validation.py
Takes roughly 30-45 minutes (30 TF-IDF fits + 120 model fits).
"""

import os
import time
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.model_selection import StratifiedKFold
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
N_FOLDS = 10
ALPHA = 0.05
TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8)
VERSIONS = ["original", "v1", "v2"]
MODEL_ORDER = ["Logistic Regression", "Naive Bayes", "Random Forest", "Linear SVM"]
MODEL_COLORS = {"Logistic Regression": "#2a78d6", "Naive Bayes": "#eb6834",
                "Random Forest": "#1baf7a", "Linear SVM": "#eda100"}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=RANDOM_STATE),
    }


def load_version(version):
    """Same cleaning as clean_and_dedupe() in 6_full_evaluation.py, but keeps the
    original row index so we can check all versions contain the same articles."""
    df = pd.read_csv(os.path.join(DATA_DIR, f"clean_{version}.csv"))
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]
    df = df.drop_duplicates(subset="cleaned_text", keep="first")
    return df


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def paired_tests(a, b, n_train, n_test):
    """a, b: per-fold scores of the two systems on the same folds.
    Returns mean difference (a - b), SD of differences, plain and corrected t/p."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    mean_d, sd_d = d.mean(), d.std(ddof=1)
    if sd_d == 0:  # identical on every fold: no evidence of a difference
        return mean_d, sd_d, np.nan, 1.0, np.nan, 1.0
    t_plain, p_plain = stats.ttest_rel(a, b)
    # Nadeau & Bengio (2003): replace 1/k with (1/k + n_test/n_train)
    t_corr = mean_d / np.sqrt((1.0 / k + n_test / n_train) * sd_d ** 2)
    p_corr = 2 * stats.t.sf(abs(t_corr), df=k - 1)
    return mean_d, sd_d, t_plain, p_plain, t_corr, p_corr


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def build_table(rows):
    t = pd.DataFrame(rows)
    t["p_corrected_holm"] = holm(t["p_corrected"])
    t["significant"] = t["p_corrected_holm"] < ALPHA
    for c in ["mean_diff_f1_pts", "sd_diff_f1_pts"]:
        t[c] = t[c].round(3)
    for c in ["t_paired", "t_corrected"]:
        t[c] = t[c].round(2)
    for c in ["p_paired", "p_corrected", "p_corrected_holm"]:
        t[c] = t[c].apply(lambda x: float(f"{x:.2e}"))
    return t


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def plot_folds(folds, path):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    x = np.arange(len(VERSIONS))
    for ax, model in zip(axes, MODEL_ORDER):
        color = MODEL_COLORS[model]
        sub = folds[folds["model"] == model]
        wide = sub.pivot(index="fold", columns="version", values="f1")[VERSIONS]
        for _, row in wide.iterrows():  # one thin line per fold = the pairing
            ax.plot(x, row.values, color=color, alpha=0.30, linewidth=1)
        ax.scatter(np.repeat(x, len(wide)), wide.T.values.ravel(), s=12, color=color,
                   alpha=0.6, zorder=3, linewidths=0)
        means = wide.mean().values
        ax.plot(x, means, color=color, linewidth=2.2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        for xi, m in zip(x, means):
            ax.annotate(f"{m:.2f}", (xi, m), textcoords="offset points", xytext=(9, -3),
                        fontsize=8, color="#333333")
        ax.set_title(model, fontsize=10)
        ax.set_xticks(x, labels=VERSIONS)
        ax.set_xlim(-0.4, len(VERSIONS) - 0.4)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("F1 (%) per fold")
    fig.suptitle(f"{N_FOLDS}-fold cross-validation: F1 per fold (thin lines) and mean (thick)",
                 fontsize=11)
    fig.supxlabel("Dataset version (y-axes differ per model)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    print("=" * 70)
    print(f"M2 - {N_FOLDS}-FOLD CROSS-VALIDATION + SIGNIFICANCE TESTS")
    print("=" * 70)

    data = {v: load_version(v) for v in VERSIONS}
    idx = data["original"].index
    for v in VERSIONS[1:]:
        if not data[v].index.equals(idx):
            raise SystemExit(f"Versions keep different articles ({v} vs original): "
                             "folds would not be paired. Stop and investigate.")
    labels = data["original"]["label"].values
    for v in VERSIONS[1:]:
        assert (data[v]["label"].values == labels).all()
    print(f"\n{len(idx):,} articles, identical rows and labels in all 3 versions.")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(np.zeros(len(labels)), labels))  # same folds for everything
    n_test = int(np.mean([len(te) for _, te in splits]))
    n_train = len(labels) - n_test

    rows = []
    t_start = time.time()
    for version in VERSIONS:
        texts = data[version]["cleaned_text"].values
        print(f"\n[{version}]")
        for fold, (tr, te) in enumerate(splits, start=1):
            t0 = time.time()
            vec = TfidfVectorizer(**TFIDF_PARAMS)
            X_tr = vec.fit_transform(texts[tr])   # training folds only
            X_te = vec.transform(texts[te])
            del vec
            y_tr, y_te = labels[tr], labels[te]
            line = []
            for name, model in get_models().items():
                tm = time.time()
                model.fit(X_tr, y_tr)
                fit_s = time.time() - tm
                y_pred = model.predict(X_te)
                rows.append({
                    "version": version, "model": name, "fold": fold,
                    "accuracy": accuracy_score(y_te, y_pred) * 100,
                    "precision": precision_score(y_te, y_pred, pos_label=1) * 100,
                    "recall": recall_score(y_te, y_pred, pos_label=1) * 100,
                    "f1": f1_score(y_te, y_pred, pos_label=1) * 100,
                    "fit_seconds": round(fit_s, 2),
                })
                line.append(f"{name.split()[0][:4]} {rows[-1]['f1']:.2f}")
            print(f"  fold {fold:>2}: " + " | ".join(line) +
                  f"   ({time.time() - t0:.0f}s, total {(time.time() - t_start) / 60:.1f} min)")

    folds = pd.DataFrame(rows)
    folds.round(4).to_csv(os.path.join(RESULTS_DIR, "cv_fold_scores.csv"), index=False)

    # Mean +/- SD over folds
    metrics = ["accuracy", "precision", "recall", "f1"]
    summ = folds.groupby(["version", "model"])[metrics].agg(["mean", "std"])
    summ.columns = [f"{m}_{s}" for m, s in summ.columns]
    summ = summ.round(2).reset_index()
    summ["version"] = pd.Categorical(summ["version"], VERSIONS, ordered=True)
    summ["model"] = pd.Categorical(summ["model"], MODEL_ORDER, ordered=True)
    summ = summ.sort_values(["version", "model"])
    summ.to_csv(os.path.join(RESULTS_DIR, "cv_summary.csv"), index=False)

    def f1_of(version, model):
        return folds[(folds.version == version) & (folds.model == model)] \
            .sort_values("fold")["f1"].values

    # Family A: effect of removing Reuters cues, per model
    fam_a = []
    for model in MODEL_ORDER:
        for va, vb in [("original", "v1"), ("original", "v2"), ("v1", "v2")]:
            md, sd, tp, pp, tc, pc = paired_tests(f1_of(vb, model), f1_of(va, model), n_train, n_test)
            fam_a.append({"model": model, "comparison": f"{vb} - {va}",
                          "mean_diff_f1_pts": md, "sd_diff_f1_pts": sd,
                          "t_paired": tp, "p_paired": pp, "t_corrected": tc, "p_corrected": pc})
    fam_a = build_table(fam_a)
    fam_a.to_csv(os.path.join(RESULTS_DIR, "cv_significance_versions.csv"), index=False)

    # Family B: model vs model, within each version
    fam_b = []
    for version in VERSIONS:
        for ma, mb in combinations(MODEL_ORDER, 2):
            md, sd, tp, pp, tc, pc = paired_tests(f1_of(version, ma), f1_of(version, mb), n_train, n_test)
            fam_b.append({"version": version, "comparison": f"{ma} - {mb}",
                          "mean_diff_f1_pts": md, "sd_diff_f1_pts": sd,
                          "t_paired": tp, "p_paired": pp, "t_corrected": tc, "p_corrected": pc})
    fam_b = build_table(fam_b)
    fam_b.to_csv(os.path.join(RESULTS_DIR, "cv_significance_models.csv"), index=False)

    plot_folds(folds, os.path.join(FIG_DIR, "cv_f1_by_version.png"))

    pd.set_option("display.width", 200)
    print("\nF1 mean +/- SD over folds (%):")
    print(summ[["version", "model", "f1_mean", "f1_std"]].to_string(index=False))
    print("\nFamily A - dataset version effect (primary test: corrected + Holm):")
    print(fam_a.to_string(index=False))
    print("\nFamily B - model comparisons:")
    print(fam_b.to_string(index=False))
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min. Files written:")
    print("  results/cv_fold_scores.csv, cv_summary.csv,")
    print("  results/cv_significance_versions.csv, cv_significance_models.csv")
    print("  results/figures/cv_f1_by_version.png")


if __name__ == "__main__":
    main()
