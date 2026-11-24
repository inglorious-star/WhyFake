"""
16_calibration.py  --  FYDP Phase-II, experiment M8 (calibration and the Uncertain band)
========================================================================================
Question this answers
  WhyFake shows the model's P(real) and turns it into a verdict:
  P <= 0.40 Likely fake, P >= 0.60 Likely real, in between Uncertain. That only
  makes sense if the probabilities mean what they say ("70% real" should be right
  about 70% of the time). Are they? Does calibrating the model help, especially
  on news from other sources? And is 0.40-0.60 a good Uncertain band?

Models (nothing in models/v2 or models/bangla is changed)
  English: v2 Logistic Regression (models/v2/, from 6_full_evaluation.py)
  Bangla:  Bangla Logistic Regression (models/bangla/, from 13_bangla.py)
  Calibrated version of each: CalibratedClassifierCV(same LR settings,
  method="sigmoid", cv=5, ensemble=False), fitted on the TRAINING split only
  (the same 80/20 split and the same fitted vectorizer as the saved model).
    What it does: 5-fold CV inside the training data gives each training article a
    score from an LR that did not see it; a sigmoid (Platt scaling, 2 numbers A, B)
    is fitted to map those scores to probabilities; then the LR is refitted on all
    training data. With ensemble=False that refitted LR is IDENTICAL to the saved
    model (the script checks the coefficients), so the calibrated model is
    "same model, corrected probability scale": the word explanation and the ranking
    of texts do not change; only P(real), and with it the 0.5 / band decisions, move.

Test sets
  English (v2 preprocessing: raw_v2 + preprocess_text, as in 9_out_of_distribution.py)
    ISOT test         M1 v2 test split (7,814)
    McIntire          6,267 articles (loader of 9_out_of_distribution.py)
    Hand: as collected / length-matched / verbatim fakes   (same loader, n = 100/100/69)
  Bangla (preprocess_bangla of 13_bangla.py)
    Bangla holdout    13_bangla.py 80/20 test split (11,210)
    Bangla recent     the 20 items of 14_bangla_recent_check.py (cached text) -- n = 20,
                      indicative only

Measures (P = predicted probability of REAL, y = 1 real / 0 fake)
  Brier score = mean (P - y)^2  (0 = perfect; always saying 0.5 gives 0.25)
  ECE (expected calibration error), 10 equal-width bins of P:
      sum over bins (n_bin / n) * |share of real articles in bin - mean P in bin|
  Both with a 95% bootstrap CI (2,000 resamples, seed 42). Also accuracy,
  macro-F1, F1 fake and F1 real at the 0.5 threshold.
  Reliability diagram: share of real articles against mean P per bin.

Selective prediction (the Uncertain band)
  For bands 0.40-0.60 (current app), 0.35-0.65, 0.30-0.70 (and "none" = 0.5 cut):
  P <= low -> Fake verdict, P >= high -> Real verdict, else Uncertain (not answered).
  coverage = % of items that get a Real/Fake verdict; accuracy on answered items;
  precision of the Fake verdict (of the items called fake, % really fake).

Decision rules (written before running; results in results/calibration_decision.csv)
  1. English: use the calibrated v2 LR in the app only if its ECE is lower than the
     uncalibrated model's on McIntire AND on each of the three hand-collected sets, and
     its macro-F1 is at most 1 point lower on each of those four sets and on ISOT test.
     Bangla (same rule, adapted, because the task's rule names only English sets):
     ECE lower on Bangla holdout AND Bangla recent, macro-F1 at most 1 point lower on both.
  2. Band: keep 0.40-0.60 unless another band raises the Fake-verdict precision on
     McIntire by at least 5 points while keeping coverage on McIntire >= 60%. Judged
     with the English model the app will use after rule 1. One band for all languages
     (as now), so the band is decided on English McIntire only, as the rule says.

Reads
  data/clean_v2.csv, data/clean_original.csv, data/fake_or_real_news.csv,
  data/ood_handcollected.csv, data/ood_links.csv, data/clean_bangla.csv,
  data/bangla_recent_items.csv, data/bangla_recent_fetched.csv
  models/v2/{logistic_regression,vectorizer}.pkl, models/bangla/{logistic_regression,vectorizer}.pkl
  scripts/9_out_of_distribution.py, scripts/13_bangla.py (loaders and preprocessing, imported)
Writes
  results/calibration_results.csv      per (language, test set, model): Brier, ECE (+CI), accuracy, F1s
  results/calibration_bins.csv         reliability-diagram data: per bin count, mean P, share real
  results/calibration_selective.csv    per (test set, model, band): coverage, accuracy, Fake precision
  results/calibration_decision.csv     each condition of the two rules and the final decision
  results/figures/calibration_reliability.png
  models/calibrated/v2_lr_sigmoid.pkl, models/calibrated/bangla_lr_sigmoid.pkl

Run from the scripts/ folder:   python 16_calibration.py   (about 5-8 minutes)
"""

import os
import sys
import time
import pickle
import importlib.util

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(BASE_DIR, "scripts")
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
CAL_DIR = os.path.join(MODELS_DIR, "calibrated")
os.makedirs(CAL_DIR, exist_ok=True)

RANDOM_STATE = 42
N_BOOT = 2000
N_BINS = 10
BANDS = [("none (0.50 cut)", 0.5, 0.5), ("0.40-0.60", 0.40, 0.60), ("0.35-0.65", 0.35, 0.65),
         ("0.30-0.70", 0.30, 0.70)]
CURRENT_BAND = "0.40-0.60"
LR_COLOR = "#2a78d6"


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m4 = load_script("m4", "9_out_of_distribution.py")   # English loaders + preprocess_text + raw_v2
m6 = load_script("m6", "13_bangla.py")               # Bangla preprocessing + cleaning


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def isot_v2_split():
    """The M1 v2 split, exactly as in 6_full_evaluation.py (dedupe, 80/20 stratified, seed 42)."""
    df = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"))
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]
    df = df.drop_duplicates(subset="cleaned_text", keep="first").reset_index(drop=True)
    return train_test_split(df["cleaned_text"], df["label"], test_size=0.20,
                            stratify=df["label"], random_state=RANDOM_STATE)


def english_ood_sets():
    """McIntire + 3 hand-collected versions, v2 preprocessing. Returns [(name, texts, y)]."""
    isot_texts = set(pd.read_csv(os.path.join(DATA_DIR, "clean_original.csv"))["cleaned_text"].dropna())
    out = []
    for ts in [m4.load_mcintire(isot_texts)] + m4.load_handcollected():
        texts = [m4.preprocess_text(m4.raw_v2(t, b)) for t, b in zip(ts["title"], ts["body"])]
        out.append((ts["name"], texts, np.asarray(ts["label"]).astype(int)))
    return out


def bangla_split():
    df, _ = m6.clean_and_dedupe(m6.load_or_preprocess())
    X, y = df["cleaned_text"], df["label"].values
    return train_test_split(X, y, test_size=m6.TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def bangla_recent():
    """Same texts as 14_bangla_recent_check.py: real = cached headline + body, fake = claim only."""
    items = pd.read_csv(os.path.join(DATA_DIR, "bangla_recent_items.csv"), keep_default_na=False)
    fetched = pd.read_csv(os.path.join(DATA_DIR, "bangla_recent_fetched.csv"), dtype=str,
                          keep_default_na=False).set_index("url")
    raw = [f"{fetched.at[u, 'title']} {fetched.at[u, 'text']}" if lab == 1 else c
           for u, lab, c in zip(items["url"], items["label"], items["claim_text"])]
    return [m6.preprocess_bangla(r) for r in raw], items["label"].values.astype(int)


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def calibrate(base, X_tr, y_tr, saved, name):
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=5, ensemble=False)
    t0 = time.time()
    cal.fit(X_tr, y_tr)
    refit = cal.calibrated_classifiers_[0].estimator
    same = np.allclose(refit.coef_, saved.coef_, atol=1e-8) and np.allclose(refit.intercept_, saved.intercept_)
    sig = cal.calibrated_classifiers_[0].calibrators[0]
    print(f"  {name}: fitted in {time.time() - t0:.0f}s; sigmoid A = {sig.a_:.4f}, B = {sig.b_:.4f}; "
          f"refitted LR identical to the saved model: {same}")
    assert same, "refitted LR differs from the saved model - the training data or settings are not the same"
    return cal, float(sig.a_), float(sig.b_)


# ----------------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------------
def bin_index(p):
    return np.minimum((p * N_BINS).astype(int), N_BINS - 1)


def ece(p, y):
    b = bin_index(p)
    n = np.bincount(b, minlength=N_BINS)
    sp = np.bincount(b, weights=p, minlength=N_BINS)
    sy = np.bincount(b, weights=y, minlength=N_BINS)
    return float(np.abs(sy - sp).sum() / len(p))      # = sum n_b/n * |mean y_b - mean p_b|


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def boot_ci(fn, p, y):
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(p)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        vals[i] = fn(p[idx], y[idx])
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def scores(p, y):
    pred = (p >= 0.5).astype(int)
    lo_b, hi_b = boot_ci(brier, p, y)
    lo_e, hi_e = boot_ci(ece, p, y)
    return {"n": len(y), "n_real": int(y.sum()), "n_fake": int((y == 0).sum()),
            "brier": brier(p, y), "brier_ci_low": lo_b, "brier_ci_high": hi_b,
            "ece": ece(p, y), "ece_ci_low": lo_e, "ece_ci_high": hi_e,
            "accuracy": (pred == y).mean() * 100,
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0) * 100,
            "f1_fake": f1_score(y, pred, pos_label=0, zero_division=0) * 100,
            "f1_real": f1_score(y, pred, pos_label=1, zero_division=0) * 100,
            "mean_p_real": p.mean(), "pct_predicted_real": pred.mean() * 100}


def bins(p, y):
    b = bin_index(p)
    rows = []
    for k in range(N_BINS):
        m = b == k
        rows.append({"bin": k + 1, "bin_low": k / N_BINS, "bin_high": (k + 1) / N_BINS, "count": int(m.sum()),
                     "mean_p_real": float(p[m].mean()) if m.any() else np.nan,
                     "share_real": float(y[m].mean()) if m.any() else np.nan})
    return rows


def selective(p, y):
    rows = []
    for band, lo, hi in BANDS:
        fake_v, real_v = p <= lo, p >= hi
        if band.startswith("none"):
            fake_v, real_v = p < 0.5, p >= 0.5
        ans = fake_v | real_v
        pred = real_v.astype(int)
        rows.append({"band": band, "low": lo, "high": hi, "n": len(y), "n_answered": int(ans.sum()),
                     "n_uncertain": int((~ans).sum()), "coverage_pct": ans.mean() * 100,
                     "accuracy_answered_pct": (pred[ans] == y[ans]).mean() * 100 if ans.any() else np.nan,
                     "n_fake_verdicts": int(fake_v.sum()),
                     "precision_fake_pct": (y[fake_v] == 0).mean() * 100 if fake_v.any() else np.nan,
                     "n_real_verdicts": int(real_v.sum()),
                     "precision_real_pct": (y[real_v] == 1).mean() * 100 if real_v.any() else np.nan,
                     "pct_of_fake_items_called_fake": fake_v[y == 0].mean() * 100 if (y == 0).any() else np.nan,
                     "pct_of_real_items_called_real": real_v[y == 1].mean() * 100 if (y == 1).any() else np.nan})
    return rows


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def plot_reliability(bins_df, res, path):
    panels = list(dict.fromkeys(zip(bins_df["language"], bins_df["test_set"])))
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    axes = axes.ravel()
    for ax, (lang, ts) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1, label="perfect calibration")
        for model, style in (("uncalibrated", dict(linestyle=":", marker="o", alpha=0.55)),
                             ("calibrated (sigmoid)", dict(linestyle="-", marker="s", alpha=1.0))):
            b = bins_df[(bins_df.language == lang) & (bins_df.test_set == ts) & (bins_df.model == model)]
            b = b[b["count"] > 0]
            r = res[(res.language == lang) & (res.test_set == ts) & (res.model == model)].iloc[0]
            ax.plot(b["mean_p_real"], b["share_real"], color=LR_COLOR, linewidth=1.6, markersize=4,
                    label=f"{model}: ECE {r['ece']:.3f}", **style)
        n = int(res[(res.language == lang) & (res.test_set == ts)]["n"].iloc[0])
        ax.set_title(f"{'English v2 LR' if lang == 'en' else 'Bangla LR'}: {ts}\n(n = {n:,})", fontsize=9.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("mean predicted P(real) in bin", fontsize=8.5)
        ax.set_ylabel("share of articles that are real", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle("Reliability diagrams (10 bins of P(real)): before and after sigmoid calibration", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    t_start = time.time()
    print("=" * 70)
    print("M8 - CALIBRATION AND THE UNCERTAIN BAND")
    print("=" * 70)

    print("\n[1] English v2 LR")
    vec_en = load_pickle(os.path.join(MODELS_DIR, "v2", "vectorizer.pkl"))
    lr_en = load_pickle(os.path.join(MODELS_DIR, "v2", "logistic_regression.pkl"))
    Xtr_txt, Xte_txt, ytr, yte = isot_v2_split()
    Xtr, Xte = vec_en.transform(Xtr_txt), vec_en.transform(Xte_txt)
    f1_check = f1_score(yte, lr_en.predict(Xte), pos_label=1) * 100
    ref = pd.read_csv(os.path.join(RESULTS_DIR, "results.csv"))
    ref = ref[(ref.version == "v2") & (ref.model == "Logistic Regression")]["f1"].iloc[0]
    print(f"  saved v2 LR on the M1 test split: F1 {f1_check:.2f} vs results.csv {ref:.2f} "
          f"{'OK' if abs(f1_check - ref) < 0.01 else 'MISMATCH'}")
    cal_en, a_en, b_en = calibrate(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                                   Xtr, ytr.values, lr_en, "English v2 LR")
    with open(os.path.join(CAL_DIR, "v2_lr_sigmoid.pkl"), "wb") as f:
        pickle.dump(cal_en, f)
    en_sets = [("ISOT test", Xte, yte.values.astype(int))]
    print("  preprocessing McIntire and the hand-collected set (1-2 minutes)...")
    en_sets += [(name, vec_en.transform(t), y) for name, t, y in english_ood_sets()]

    print("\n[2] Bangla LR")
    vec_bn = load_pickle(os.path.join(MODELS_DIR, "bangla", "vectorizer.pkl"))
    lr_bn = load_pickle(os.path.join(MODELS_DIR, "bangla", "logistic_regression.pkl"))
    btr_txt, bte_txt, bytr, byte = bangla_split()
    Btr, Bte = vec_bn.transform(btr_txt), vec_bn.transform(bte_txt)
    cal_bn, a_bn, b_bn = calibrate(LogisticRegression(max_iter=1000, class_weight="balanced",
                                                      random_state=RANDOM_STATE),
                                   Btr, bytr, lr_bn, "Bangla LR")
    with open(os.path.join(CAL_DIR, "bangla_lr_sigmoid.pkl"), "wb") as f:
        pickle.dump(cal_bn, f)
    rec_txt, rec_y = bangla_recent()
    bn_sets = [("Bangla holdout", Bte, byte.astype(int)), ("Bangla recent (n=20)", vec_bn.transform(rec_txt), rec_y)]

    print("\n[3] Scoring")
    res, bin_rows, sel_rows = [], [], []
    for lang, sets, lr, cal, (a, b) in (("en", en_sets, lr_en, cal_en, (a_en, b_en)),
                                        ("bn", bn_sets, lr_bn, cal_bn, (a_bn, b_bn))):
        for name, X, y in sets:
            for model, p in (("uncalibrated", lr.predict_proba(X)[:, 1]),
                             ("calibrated (sigmoid)", cal.predict_proba(X)[:, 1])):
                key = {"language": lang, "test_set": name, "model": model}
                res.append({**key, **scores(p, y), "sigmoid_a": a if model != "uncalibrated" else np.nan,
                            "sigmoid_b": b if model != "uncalibrated" else np.nan})
                bin_rows += [{**key, **r} for r in bins(p, y)]
                sel_rows += [{**key, **r} for r in selective(p, y)]
            print(f"  {lang} {name}: done")
    res = pd.DataFrame(res)
    sel = pd.DataFrame(sel_rows)
    bins_df = pd.DataFrame(bin_rows)

    print("\n[4] Decision rules")
    dec = []
    U, C = "uncalibrated", "calibrated (sigmoid)"

    def get(lang, ts, model, col, tab=res):
        return float(tab[(tab.language == lang) & (tab.test_set == ts) & (tab.model == model)][col].iloc[0])

    adopt = {}
    for lang, ece_sets, f1_sets in (
            ("en", ["McIntire", "Hand: as collected", "Hand: length-matched", "Hand: verbatim fakes"],
             ["ISOT test", "McIntire", "Hand: as collected", "Hand: length-matched", "Hand: verbatim fakes"]),
            ("bn", ["Bangla holdout", "Bangla recent (n=20)"], ["Bangla holdout", "Bangla recent (n=20)"])):
        ok_all = True
        for ts in ece_sets:
            before, after = get(lang, ts, U, "ece"), get(lang, ts, C, "ece")
            ok = after < before
            ok_all &= ok
            dec.append({"rule": "1 calibration", "language": lang, "test_set": ts, "condition": "ECE lower after calibration",
                        "before": before, "after": after, "change": after - before, "condition_met": ok})
        for ts in f1_sets:
            before, after = get(lang, ts, U, "macro_f1"), get(lang, ts, C, "macro_f1")
            ok = after >= before - 1.0
            ok_all &= ok
            dec.append({"rule": "1 calibration", "language": lang, "test_set": ts,
                        "condition": "macro-F1 at most 1 point lower", "before": before, "after": after,
                        "change": after - before, "condition_met": ok})
        adopt[lang] = ok_all
        dec.append({"rule": "1 calibration", "language": lang, "test_set": "ALL", "condition": "DECISION",
                    "condition_met": ok_all,
                    "decision": "use the calibrated model in the app" if ok_all else "keep the uncalibrated model"})

    app_model = C if adopt["en"] else U
    cur = sel[(sel.language == "en") & (sel.test_set == "McIntire") & (sel.model == app_model)].set_index("band")
    base_prec = cur.at[CURRENT_BAND, "precision_fake_pct"]
    best_band = CURRENT_BAND
    for band, _, _ in BANDS[2:]:
        gain = cur.at[band, "precision_fake_pct"] - base_prec
        cov = cur.at[band, "coverage_pct"]
        ok = gain >= 5.0 and cov >= 60.0
        dec.append({"rule": "2 band", "language": "en", "test_set": "McIntire",
                    "condition": f"{band}: Fake precision +5 points vs {CURRENT_BAND} and coverage >= 60%",
                    "model": app_model, "before": base_prec, "after": cur.at[band, "precision_fake_pct"],
                    "change": gain, "coverage_pct": cov, "condition_met": ok})
        if ok and best_band == CURRENT_BAND:
            best_band = band      # the first (narrowest) band that meets the rule
    dec.append({"rule": "2 band", "language": "en", "test_set": "McIntire", "condition": "DECISION",
                "model": app_model, "condition_met": best_band != CURRENT_BAND,
                "decision": f"use band {best_band}" if best_band != CURRENT_BAND else f"keep {CURRENT_BAND}"})
    dec = pd.DataFrame(dec)

    num = res.select_dtypes("number").columns.difference(["n", "n_real", "n_fake"])
    res[num] = res[num].round(4)
    for c in ("accuracy", "macro_f1", "f1_fake", "f1_real", "pct_predicted_real"):
        res[c] = res[c].round(2)
    res.to_csv(os.path.join(RESULTS_DIR, "calibration_results.csv"), index=False)
    bins_df.round(4).to_csv(os.path.join(RESULTS_DIR, "calibration_bins.csv"), index=False)
    sel.round(2).to_csv(os.path.join(RESULTS_DIR, "calibration_selective.csv"), index=False)
    dec.round(4).to_csv(os.path.join(RESULTS_DIR, "calibration_decision.csv"), index=False)
    plot_reliability(bins_df, res, os.path.join(FIG_DIR, "calibration_reliability.png"))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nCalibration:")
    print(res[["language", "test_set", "model", "n", "brier", "ece", "ece_ci_low", "ece_ci_high", "accuracy",
               "macro_f1", "f1_fake", "f1_real", "mean_p_real"]].to_string(index=False))
    print("\nSelective prediction:")
    print(sel[["language", "test_set", "model", "band", "coverage_pct", "accuracy_answered_pct",
               "n_fake_verdicts", "precision_fake_pct", "precision_real_pct"]].round(2).to_string(index=False))
    print("\nDecisions:")
    print(dec.round(3).to_string(index=False))
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min. Files written: results/calibration_*.csv, "
          "results/figures/calibration_reliability.png, models/calibrated/*.pkl")


if __name__ == "__main__":
    main()
