"""
17_multisource.py  --  FYDP Phase-II, experiment M9 (multi-source training, "v3")
=================================================================================
Question this answers
  M4 showed that the v2 model, trained on ISOT only, drops to ~54% F1 on McIntire:
  it learned ISOT's source style. Does training on TWO sources help? We train
  "v3" on ISOT-v2 training data + 80% of McIntire, and test it on data it has not
  seen: the ISOT test split, the other 20% of McIntire, and our hand-collected
  2025-26 set (a third, fully unseen source).

  Note: McIntire-test is NOT out of distribution for v3 any more (same collection
  as part of its training data), so a gain there is expected. The hand-collected
  set is the fair test of "does it generalise better?".

v3 = exactly the v2 recipe, only more training data
  Text:      raw_v2(title, body) -> preprocess_text()  (imported from
             9_out_of_distribution.py: same Reuters stripping + same preprocessing)
  ISOT part: the M1 v2 training split (31,255 articles; the test split stays unseen)
  McIntire:  loader of 9_out_of_distribution.py (6,267 articles, 0 identical to ISOT),
             stratified 80/20 split, random_state=42
  TF-IDF:    max_features=5000, ngram_range=(1,2), min_df=5, max_df=0.8, fitted on
             the combined training data only
  Model:     LogisticRegression(max_iter=1000, random_state=42)
  v2 is the saved models/v2 model (not retrained).

Evaluation (v2 and v3 on each set)
  ISOT test (7,814), McIntire test (20%, 1,254), Hand: as collected (100),
  Hand: length-matched (100), Hand: verbatim fakes (69).
  Accuracy, macro-F1, F1 and precision of each class (real = 1, fake = 0), each
  with a 95% bootstrap CI (2,000 resamples of the test rows, seed 42).

Shortcut audit (as M3)
  Top 30 v3 features toward real and toward fake (LR coefficients). For each, the %
  of training articles containing it in ISOT-real, ISOT-fake, McIntire-real,
  McIntire-fake. A word that is common in one class of ONE source only is a
  source-style cue rather than content. Words are flagged with the cue list below
  (type: reason), first written from the M3 findings, then completed after reading
  the printed top-30 lists (marked "added after reading the list").

Decision rule (written before running)
  Switch the app to v3 only if v3's macro-F1 is higher than v2's on BOTH
  McIntire-test and Hand: length-matched, AND v3 loses at most 2 points of
  macro-F1 on ISOT test. Otherwise keep v2.

Reads
  data/clean_v2.csv, data/clean_original.csv, data/fake_or_real_news.csv,
  data/ood_handcollected.csv, data/ood_links.csv, models/v2/*.pkl,
  scripts/9_out_of_distribution.py (imported)
Writes
  results/multisource_results.csv       per (test set, model): metrics + 95% CIs
  results/multisource_top_features.csv  v3 top 30 each way, % per source/class, flag
  results/multisource_decision.csv      the conditions of the rule and the decision
  results/figures/multisource_macro_f1.png
  models/v3/logistic_regression.pkl, models/v3/vectorizer.pkl

Run from the scripts/ folder:   python 17_multisource.py   (about 3-5 minutes)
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
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression

sys.stdout.reconfigure(encoding="utf-8")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
V3_DIR = os.path.join(MODELS_DIR, "v3")
os.makedirs(V3_DIR, exist_ok=True)

RANDOM_STATE = 42
N_BOOT = 2000
TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.8)
LR_COLOR = "#2a78d6"

_spec = importlib.util.spec_from_file_location("m4", os.path.join(BASE_DIR, "scripts", "9_out_of_distribution.py"))
m4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m4)

# Cue words (type: reason). M3 found these source-style markers on ISOT v2.
CUES = {
    "said": "style: wire-service attribution verb (93.7% of ISOT real vs 54.4% fake, M3)",
    "via": "boilerplate: 'image via' / 'featured image via' credit line of ISOT fake sites",
    "image": "boilerplate: image credit line of ISOT fake sites",
    "images": "boilerplate: 'Getty Images' credit line",
    "featured": "boilerplate: 'Featured image via' (34.8% of ISOT fake, 0% real, M3)",
    "getty": "boilerplate: photo agency credit",
    "video": "style: 'VIDEO' tag in fake headlines",
    "watch": "style: 'WATCH' tag in fake headlines",
    "pic": "boilerplate: embedded tweet links (pic.twitter.com)",
    "twitter": "boilerplate: embedded tweets",
    "com": "boilerplate: web address remains",
    "president donald": "style: Reuters naming convention 'President Donald Trump'",
    "monday": "style: wire-service weekday dating", "tuesday": "style: wire-service weekday dating",
    "wednesday": "style: wire-service weekday dating", "thursday": "style: wire-service weekday dating",
    "friday": "style: wire-service weekday dating", "saturday": "style: wire-service weekday dating",
    "sunday": "style: wire-service weekday dating",
    "cnn": "source: outlet name", "fox": "source: outlet name", "breitbart": "source: outlet name",
    "nytimes": "source: outlet name", "msnbc": "source: outlet name", "npr": "source: outlet name",
    "politico": "source: outlet name",
}
# Added after reading the printed top-30 lists (checked against the raw articles first):
_A = " (added after reading the list)"
CUES.update({w: "style: contraction, apostrophe removed by preprocessing; much more common in McIntire "
                "real articles than in ISOT, a writing habit of the sources" + _A
             for w in ["thats", "dont", "hes", "theres", "didnt", "doesnt", "isnt", "ive"]})
CUES.update({w: "style: possessive with apostrophe removed ('Trump's'); punctuation habit, not content" + _A
             for w in ["trumps", "clintons", "partys"]})
CUES.update({
    "october": "period: McIntire fake items cluster around the Oct-Nov 2016 election" + _A,
    "november": "period: McIntire fake items cluster around the Oct-Nov 2016 election" + _A,
    "wire": "source: part of '21st Century Wire', an ISOT fake site name" + _A,
    "century wire": "source: '21st Century Wire', an ISOT fake site name" + _A,
    "edt": "boilerplate: time-zone stamp" + _A,
    "read": "boilerplate (partly): 'READ MORE' link text of fake sites" + _A,
    "daily": "source (partly): outlet names 'Daily Caller', 'Daily Mail' cited by fake sites" + _A,
    "photo": "boilerplate: photo credit" + _A,
    "breaking": "style: 'BREAKING' clickbait tag" + _A,
})


def flag_for(feature):
    if feature in CUES:
        return CUES[feature]
    for w in feature.split(" "):
        if w in CUES:
            return CUES[w]
    return ""


def isot_v2_split():
    """The M1 v2 split, exactly as in 6_full_evaluation.py."""
    df = pd.read_csv(os.path.join(DATA_DIR, "clean_v2.csv"))
    df = df.dropna(subset=["cleaned_text"])
    df = df[df["cleaned_text"].str.strip() != ""]
    df = df.drop_duplicates(subset="cleaned_text", keep="first").reset_index(drop=True)
    return train_test_split(df["cleaned_text"], df["label"], test_size=0.20,
                            stratify=df["label"], random_state=RANDOM_STATE)


def v2_texts(ts):
    return [m4.preprocess_text(m4.raw_v2(t, b)) for t, b in zip(ts["title"], ts["body"])]


# ----------------------------------------------------------------------------
# Metrics from confusion counts (fast enough for 2,000 bootstrap resamples)
# ----------------------------------------------------------------------------
METRICS = ["accuracy", "macro_f1", "f1_real", "f1_fake", "precision_real", "precision_fake"]


def metric_values(y, p):
    tp = np.sum((y == 1) & (p == 1)); tn = np.sum((y == 0) & (p == 0))
    fp = np.sum((y == 0) & (p == 1)); fn = np.sum((y == 1) & (p == 0))
    div = lambda a, b: a / b if b else 0.0
    f1_real = div(2 * tp, 2 * tp + fp + fn)
    f1_fake = div(2 * tn, 2 * tn + fn + fp)
    return {"accuracy": (tp + tn) / len(y) * 100, "macro_f1": (f1_real + f1_fake) / 2 * 100,
            "f1_real": f1_real * 100, "f1_fake": f1_fake * 100,
            "precision_real": div(tp, tp + fp) * 100, "precision_fake": div(tn, tn + fn) * 100}


def evaluate(name, model_name, y, p):
    rng = np.random.default_rng(RANDOM_STATE)
    boot = {m: np.empty(N_BOOT) for m in METRICS}
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        for k, v in metric_values(y[idx], p[idx]).items():
            boot[k][i] = v
    row = {"test_set": name, "model": model_name, "n": len(y), "n_real": int(y.sum()), "n_fake": int((y == 0).sum())}
    for k, v in metric_values(y, p).items():
        row[k] = v
        row[k + "_ci_low"] = np.percentile(boot[k], 2.5)
        row[k + "_ci_high"] = np.percentile(boot[k], 97.5)
    row["pct_predicted_real"] = p.mean() * 100
    return row


def top_features(vec, lr, groups, k=30):
    names = vec.get_feature_names_out()
    coef = lr.coef_[0]                          # > 0 pushes toward real
    rows = []
    for direction, idx in (("real", np.argsort(-coef)[:k]), ("fake", np.argsort(coef)[:k])):
        feats = [names[i] for i in idx]
        cv = CountVectorizer(vocabulary=feats, ngram_range=(1, 2), binary=True)
        pct = {g: np.asarray(cv.transform(t).mean(axis=0)).ravel() * 100 for g, t in groups.items()}
        for r, (f, i) in enumerate(zip(feats, idx), 1):
            rows.append({"direction": direction, "rank": r, "feature": f, "coefficient": round(float(coef[i]), 4),
                         **{f"pct_{g}": round(float(pct[g][r - 1]), 1) for g in groups},
                         "flag": flag_for(f)})
    return pd.DataFrame(rows)


def plot(res, path):
    sets = list(dict.fromkeys(res["test_set"]))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(sets))
    w = 0.36
    for i, (model, style) in enumerate((("v2 LR (ISOT only)", dict(alpha=0.5, hatch="//")),
                                        ("v3 LR (ISOT + McIntire)", dict(alpha=1.0, hatch=None)))):
        sub = res[res.model == model].set_index("test_set").loc[sets]
        v = sub["macro_f1"].values
        err = np.vstack([v - sub["macro_f1_ci_low"].values, sub["macro_f1_ci_high"].values - v])
        bars = ax.bar(x + (i - 0.5) * w, v, w * 0.92, color=LR_COLOR, edgecolor="white", label=model,
                      yerr=err, ecolor="#555555", capsize=3, error_kw=dict(linewidth=0.9), **style)
        ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=10, color="#333333")
    ax.set_xticks(x, labels=[s.replace("Hand: ", "Hand-collected:\n") for s in sets], fontsize=8.5)
    ax.set_ylabel("Macro-F1 (%) (bars: 95% bootstrap CI)")
    ax.set_ylim(0, 112)
    ax.set_title("Multi-source training: v2 (ISOT) vs v3 (ISOT + 80% McIntire)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    t_start = time.time()
    print("=" * 70)
    print("M9 - MULTI-SOURCE TRAINING (v3 = ISOT-v2 + 80% McIntire)")
    print("=" * 70)

    isot_tr, isot_te, isot_ytr, isot_yte = isot_v2_split()
    isot_texts = set(pd.read_csv(os.path.join(DATA_DIR, "clean_original.csv"))["cleaned_text"].dropna())
    mc = m4.load_mcintire(isot_texts)
    hand = m4.load_handcollected()
    print("\nPreprocessing McIntire (v2 rule) ...")
    mc_txt = np.array(v2_texts(mc), dtype=object)
    mc_y = np.asarray(mc["label"]).astype(int)
    mtr_txt, mte_txt, mtr_y, mte_y = train_test_split(mc_txt, mc_y, test_size=0.20, stratify=mc_y,
                                                      random_state=RANDOM_STATE)
    print(f"  McIntire: {len(mtr_txt):,} train / {len(mte_txt):,} test")

    train_txt = list(isot_tr) + list(mtr_txt)
    train_y = np.concatenate([isot_ytr.values, mtr_y]).astype(int)
    print(f"\nTraining v3 on {len(train_txt):,} articles ({len(isot_tr):,} ISOT + {len(mtr_txt):,} McIntire)...")
    vec3 = TfidfVectorizer(**TFIDF_PARAMS)
    X3 = vec3.fit_transform(train_txt)
    lr3 = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(X3, train_y)
    with open(os.path.join(V3_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vec3, f)
    with open(os.path.join(V3_DIR, "logistic_regression.pkl"), "wb") as f:
        pickle.dump(lr3, f)

    with open(os.path.join(MODELS_DIR, "v2", "vectorizer.pkl"), "rb") as f:
        vec2 = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "v2", "logistic_regression.pkl"), "rb") as f:
        lr2 = pickle.load(f)

    sets = [("ISOT test", list(isot_te), isot_yte.values.astype(int)),
            ("McIntire test (20%)", list(mte_txt), mte_y)]
    sets += [(ts["name"], v2_texts(ts), np.asarray(ts["label"]).astype(int)) for ts in hand]
    rows = []
    for name, txt, y in sets:
        for model_name, vec, lr in (("v2 LR (ISOT only)", vec2, lr2), ("v3 LR (ISOT + McIntire)", vec3, lr3)):
            rows.append(evaluate(name, model_name, y, lr.predict(vec.transform(txt))))
    res = pd.DataFrame(rows)
    num = res.columns.difference(["test_set", "model", "n", "n_real", "n_fake"])
    res[num] = res[num].astype(float).round(2)
    res.to_csv(os.path.join(RESULTS_DIR, "multisource_results.csv"), index=False)

    print("\nShortcut audit (v3 top 30 each way)...")
    isot_tr_y = isot_ytr.values
    groups = {"isot_real": [t for t, y in zip(isot_tr, isot_tr_y) if y == 1],
              "isot_fake": [t for t, y in zip(isot_tr, isot_tr_y) if y == 0],
              "mcintire_real": [t for t, y in zip(mtr_txt, mtr_y) if y == 1],
              "mcintire_fake": [t for t, y in zip(mtr_txt, mtr_y) if y == 0]}
    top = top_features(vec3, lr3, groups)
    top.to_csv(os.path.join(RESULTS_DIR, "multisource_top_features.csv"), index=False)

    g = lambda ts, m: float(res[(res.test_set == ts) & (res.model == m)]["macro_f1"].iloc[0])
    V2, V3 = "v2 LR (ISOT only)", "v3 LR (ISOT + McIntire)"
    conds = [("McIntire test (20%)", "v3 macro-F1 higher than v2", lambda a, b: b > a),
             ("Hand: length-matched", "v3 macro-F1 higher than v2", lambda a, b: b > a),
             ("ISOT test", "v3 macro-F1 at most 2 points lower than v2", lambda a, b: b >= a - 2.0)]
    dec = []
    for ts, cond, fn in conds:
        a, b = g(ts, V2), g(ts, V3)
        dec.append({"test_set": ts, "condition": cond, "v2_macro_f1": a, "v3_macro_f1": b,
                    "change": round(b - a, 2), "condition_met": fn(a, b)})
    switch = all(d["condition_met"] for d in dec)
    dec.append({"test_set": "ALL", "condition": "DECISION", "condition_met": switch,
                "decision": "switch the app to v3" if switch else "keep v2 in the app"})
    dec = pd.DataFrame(dec)
    dec.to_csv(os.path.join(RESULTS_DIR, "multisource_decision.csv"), index=False)
    plot(res, os.path.join(FIG_DIR, "multisource_macro_f1.png"))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\nResults (%):")
    print(res[["test_set", "model", "n", "accuracy", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high",
               "f1_real", "f1_fake", "precision_real", "precision_fake", "pct_predicted_real"]].to_string(index=False))
    print("\nTop features:")
    print(top.to_string(index=False))
    print("\nDecision:")
    print(dec.to_string(index=False))
    print(f"\nDONE in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
