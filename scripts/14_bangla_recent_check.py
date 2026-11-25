"""
14_bangla_recent_check.py  --  FYDP Phase-II, experiment M6 (final part: real-world check)
=========================================================================================
Question this answers
  The Bangla model of 13_bangla.py was trained on BanFakeNews-2.0, whose real
  articles are mostly from 2018 and whose fake items are often from 2020 or later
  (COVID). Does it still work on RECENT (2025-26) Bangla news, and does that time
  shortcut push recent real news toward "fake"?

Test items (data/bangla_recent_items.csv, 20 rows, collected 2026-11-20)
  10 REAL: recent articles from Prothom Alo (4), BBC Bangla (3) and The Daily
     Star Bangla (3); politics, economy, health, and recent dated events.
     Headline + body are downloaded with the WhyFake app's own code
     (whyfake_app/url_fetch.py: trafilatura) and cached in
     data/bangla_recent_fetched.csv, so re-runs use the same text.
  10 FAKE: claims rated "False" by Rumor Scanner (rumorscanner.com), 2025-26,
     ten different topics. Only the false claim's OWN wording is used (the
     viral caption, photocard text or post headline, as quoted in the
     fact-check). Never the fact-checker's explanation; the script checks that
     no verdict word (ভুয়া, মিথ্যা, ফ্যাক্টচেক, গুজব) is in a claim.

What it does
  1. Builds each text like the training data: headline + " " + body for real
     articles (as Headline + " " + Content in 13_bangla.py); the claim alone for
     fake items (they have no separate headline).
  2. Cleans it with preprocess_bangla() imported directly from 13_bangla.py
     (the exact training preprocessing), and predicts with
     models/bangla/logistic_regression.pkl + vectorizer.pkl.
  3. For each item: P(real), prediction (real if P(real) >= 0.5), and the 3
     words that pushed hardest toward the prediction (TF-IDF value x LR
     coefficient, as in the app). Each top word is checked against the cue
     lists of 13_bangla.py (period: months, weekdays, COVID; source: outlet
     names) and the outlet names of the test sources.
  4. Sensitivity check (extra column): P(real) again after deleting the outlet
     names that the pages themselves add (e.g. " - BBC News বাংলা" at the end of
     every BBC headline), because "news" is a strong FAKE word in this model.
  5. Summary: % real predicted real, % fake predicted fake, accuracy, macro-F1,
     mean word counts. n = 20: an indicative check only, not a benchmark.
  6. The app's verdict and confidence for each item, with the same rule as
     verdict_from() / confidence_from() in whyfake_app/app.py (since 2026-11-25):
     verdict = real if P(real) >= 0.50, else fake (so app_verdict now always
     equals the prediction column); confidence (column app_confidence) = high if
     P(real) >= 0.80 or <= 0.20, medium if 0.65-0.80 or 0.20-0.35, low if
     0.35-0.65. The summary counts how many items of each class get each
     confidence level, and how many of those are correct. (Before 2026-11-25 the
     app had a third verdict, "uncertain", for 0.40 < P(real) < 0.60.)

Reads
  data/bangla_recent_items.csv, data/bangla_recent_fetched.csv (cache; created if missing)
  models/bangla/logistic_regression.pkl, models/bangla/vectorizer.pkl
  scripts/13_bangla.py (preprocess_bangla and cue lists), whyfake_app/url_fetch.py
Writes
  results/bangla_recent_check.csv     one row per item
  results/bangla_recent_summary.csv   recall per class, accuracy, macro-F1, word counts

Run from the scripts/ folder:  python 14_bangla_recent_check.py   (needs internet the first time)
"""

import os
import re
import sys
import pickle
import importlib.util

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.stdout.reconfigure(encoding="utf-8")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ITEMS_CSV = os.path.join(DATA_DIR, "bangla_recent_items.csv")
FETCHED_CSV = os.path.join(DATA_DIR, "bangla_recent_fetched.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models", "bangla")

# The exact training preprocessing and cue lists: imported from 13_bangla.py itself.
_spec = importlib.util.spec_from_file_location("m6", os.path.join(BASE_DIR, "scripts", "13_bangla.py"))
m6 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m6)
preprocess_bangla = m6.preprocess_bangla

sys.path.insert(0, os.path.join(BASE_DIR, "whyfake_app"))
import url_fetch  # noqa: E402  (the app's downloader + trafilatura extraction)

VERDICT_WORDS = ["ভুয়া", "মিথ্যা", "ফ্যাক্টচেক", "গুজব"]
# The app's verdict and confidence (same rule as verdict_from() / confidence_from() in
# whyfake_app/app.py, copied here so this script does not need Flask or the app's models).
def app_verdict(p_real):
    return "real" if p_real >= 0.50 else "fake"


def app_confidence(p_real):
    if p_real >= 0.80 or p_real <= 0.20:
        return "high"
    if p_real >= 0.65 or p_real <= 0.35:
        return "medium"
    return "low"

# Outlet names the test pages add to their own text (for the sensitivity column only).
OUTLET_STRINGS = [r"\s*[-–|]\s*BBC News বাংলা\s*$", r"BBC News বাংলা", r"বিবিসি বাংলা", r"বিবিসি",
                  r"প্রথম আলো", r"দ্য ডেইলি স্টার", r"ডেইলি স্টার"]
OUTLET_TOKENS = {"bbc", "news", "বিবিসি", "প্রথম", "আলো", "ডেইলি", "স্টার"}


def fetch_real_articles(items):
    """Headline + body of the real articles; cached so that re-runs see the same text."""
    cache = pd.read_csv(FETCHED_CSV, dtype=str, keep_default_na=False) if os.path.exists(FETCHED_CSV) \
        else pd.DataFrame(columns=["url", "title", "text", "page_date", "fetched_on"])
    rows = cache.to_dict("records")
    have = set(cache["url"])
    for u in items.loc[(items["label"] == 1) & ~items["url"].isin(have), "url"]:
        a = url_fetch.fetch_article(u)
        rows.append({"url": u, "title": a["title"], "text": a["text"], "page_date": a["date"],
                     "fetched_on": pd.Timestamp.now().strftime("%Y-%m-%d")})
        print(f"  fetched {u} ({a['words']} words)")
    out = pd.DataFrame(rows)
    out.to_csv(FETCHED_CSV, index=False)
    return out.set_index("url")


def cue_type(word):
    for w in [word] + word.split(" "):
        if w in m6.PERIOD_CUES:
            return "time"
        if w in m6.SOURCE_CUES or w in OUTLET_TOKENS:
            return "outlet"
    return ""


def main():
    print("=" * 70)
    print("M6 (final) - BANGLA MODEL ON RECENT 2025-26 NEWS")
    print("=" * 70)
    items = pd.read_csv(ITEMS_CSV, dtype={"claim_text": str}, keep_default_na=False)
    assert len(items) == 20 and (items["label"] == 1).sum() == 10, "expected 10 real + 10 fake rows"
    for t in items.loc[items["label"] == 0, "claim_text"]:
        bad = [w for w in VERDICT_WORDS if w in t]
        assert t.strip() and not bad, f"claim text empty or contains verdict words {bad}: {t[:60]}"

    fetched = fetch_real_articles(items)
    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb") as f:
        vec = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "logistic_regression.pkl"), "rb") as f:
        lr = pickle.load(f)
    names, coef = vec.get_feature_names_out(), lr.coef_[0]      # coef > 0 -> real (class 1)

    rows = []
    for _, it in items.iterrows():
        if it["label"] == 1:
            raw = f"{fetched.at[it['url'], 'title']} {fetched.at[it['url'], 'text']}"
        else:
            raw = it["claim_text"]
        X = vec.transform([preprocess_bangla(raw)])
        p_real = float(lr.predict_proba(X)[0][1])
        pred = int(p_real >= 0.5)
        row = X[0].tocoo()
        contrib = [(names[j], v * coef[j]) for j, v in zip(row.col, row.data)]
        toward = sorted([c for c in contrib if (c[1] > 0) == bool(pred)], key=lambda c: -abs(c[1]))[:3]
        # sensitivity: outlet names the page adds itself removed
        raw_no_outlet = raw
        for pat in OUTLET_STRINGS:
            raw_no_outlet = re.sub(pat, " ", raw_no_outlet, flags=re.MULTILINE)
        p_real_no_outlet = float(lr.predict_proba(vec.transform([preprocess_bangla(raw_no_outlet)]))[0][1])
        rows.append({
            "url": it["url"], "source": it["source"], "publish_date": it["publish_date"],
            "topic": it["topic"], "label": int(it["label"]),
            "text_word_count": len(raw.split()), "known_vocabulary_words": int(X.nnz),
            "prediction": pred, "correct": int(pred == it["label"]),
            "probability_real": round(p_real, 4), "app_verdict": app_verdict(p_real),
            "app_confidence": app_confidence(p_real),
            "top_words_toward_prediction": "; ".join(w for w, _ in toward),
            "top_word_contributions": "; ".join(f"{c:.3f}" for _, c in toward),
            "top_word_cue_types": "; ".join(cue_type(w) or "-" for w, _ in toward),
            "probability_real_outlet_names_removed": round(p_real_no_outlet, 4),
        })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RESULTS_DIR, "bangla_recent_check.csv"), index=False)

    y, p = res["label"].values, res["prediction"].values
    row = {
        "n_items": len(res), "n_real": int((y == 1).sum()), "n_fake": int((y == 0).sum()),
        "pct_real_predicted_real": round((p[y == 1] == 1).mean() * 100, 1),
        "pct_fake_predicted_fake": round((p[y == 0] == 0).mean() * 100, 1),
        "accuracy": round(accuracy_score(y, p) * 100, 1),
        "macro_f1": round(f1_score(y, p, average="macro") * 100, 1),
        "n_real_predicted_fake": int(((y == 1) & (p == 0)).sum()),
        "n_fake_predicted_real": int(((y == 0) & (p == 1)).sum()),
        "mean_words_real": round(res.loc[y == 1, "text_word_count"].mean(), 1),
        "mean_words_fake": round(res.loc[y == 0, "text_word_count"].mean(), 1),
        "pct_real_predicted_real_outlet_names_removed":
            round((res.loc[y == 1, "probability_real_outlet_names_removed"] >= 0.5).mean() * 100, 1),
        "app_verdict_equals_prediction": bool((res["app_verdict"].map({"real": 1, "fake": 0})
                                               == res["prediction"]).all()),
    }
    for c in ("high", "medium", "low"):
        for lab, name in ((1, "real"), (0, "fake")):
            g = res[(res["label"] == lab) & (res["app_confidence"] == c)]
            row[f"{name}_items_{c}_confidence"] = len(g)
            row[f"{name}_items_{c}_confidence_correct"] = int(g["correct"].sum())
    row["note"] = ("n = 20: indicative only; app_verdict = real if P(real) >= 0.50 (as prediction); "
                   "app_confidence high >= 0.80 or <= 0.20, medium 0.65-0.80 or 0.20-0.35, low 0.35-0.65")
    summ = pd.DataFrame([row])
    summ.to_csv(os.path.join(RESULTS_DIR, "bangla_recent_summary.csv"), index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(res[["source", "topic", "label", "text_word_count", "prediction", "probability_real", "app_verdict",
               "app_confidence", "top_words_toward_prediction", "top_word_cue_types",
               "probability_real_outlet_names_removed"]].to_string(index=False))
    print("\nSummary (n = 20, indicative only):")
    print(summ.T.to_string(header=False))
    print("\nFiles written: results/bangla_recent_check.csv, results/bangla_recent_summary.csv")


if __name__ == "__main__":
    main()
