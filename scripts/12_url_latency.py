"""
12_url_latency.py  --  FYDP Phase-II, experiment M5 (latency, URL input)
=======================================================================
Question this answers
  11_latency.py timed one prediction from pasted text. With URL input the app
  must first download the page and extract the article. How long does a check
  by link take from the moment the user presses "Check" to the verdict?

How
  1. Take the 50 real news article links of our hand-collected set
     (data/ood_links.csv, label 1, format "article": Al Jazeera and The Daily Star).
     Real article pages are what users would link to; the fake rows are mostly
     social-media posts and fact-check pages, so they are not used here.
  2. For each link, ONE AT A TIME and with exactly the app's code
     (whyfake_app/url_fetch.py and whyfake_app/thesis_prep.py), time four stages:
       fetch       download the page (10 s limit, as in the app)
       extract     trafilatura pulls the headline and article text out of the HTML
       preprocess  v2 Reuters stripping + preprocess_text()
       predict     TF-IDF transform + v2 Logistic Regression predict_proba
     The model is loaded once and warmed up first (not timed), as in 11_latency.py.
  3. Pause 1 second between links (not timed) so we do not hammer the sites.
  4. Report mean, median, 95th percentile and maximum of the total time for
     the links that worked, the mean of each stage, and how many links failed
     (with the reason, in the details file).
  Only the pipeline is timed: no Flask/HTTP overhead between browser and app.
  Network times depend on the internet connection and the websites at that
  moment, so the run date and the machine are saved with the numbers. Expect
  re-runs to differ more than for text input.

Reads
  data/ood_links.csv
  models/v2/vectorizer.pkl, models/v2/logistic_regression.pkl
  whyfake_app/url_fetch.py, whyfake_app/thesis_prep.py   (the app's own code)
Writes
  results/latency.csv          adds/replaces the row with input = "url"; the text
                               rows written by 11_latency.py are kept
  results/url_latency_details.csv   one row per link: ok / error message, words,
                               time of every stage, predicted P(real)

Run from the scripts/ folder (needs internet):
  python 12_url_latency.py
Takes about 2 minutes.
"""

import os
import sys
import time
import pickle
import platform
from datetime import datetime

import numpy as np
import pandas as pd
import sklearn

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
APP_DIR = os.path.join(BASE_DIR, "whyfake_app")
sys.path.insert(0, APP_DIR)

import url_fetch     # noqa: E402  (the app's downloader + trafilatura extraction)
import thesis_prep   # noqa: E402  (the app's copy of preprocess_text and the v2 rule)

PAUSE_S = 1.0
LATENCY_CSV = os.path.join(RESULTS_DIR, "latency.csv")


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    print("=" * 70)
    print("M5 - LATENCY OF A CHECK BY LINK (download + extract + v2 LR)")
    print("=" * 70)
    links = pd.read_csv(os.path.join(DATA_DIR, "ood_links.csv"))
    links = links[(links["label"] == 1) & (links["format"] == "article")].reset_index(drop=True)
    print(f"{len(links)} real article links: " +
          ", ".join(f"{s} {n}" for s, n in links["source"].value_counts().items()))

    t0 = time.perf_counter()
    vec = load_pickle(os.path.join(MODELS_DIR, "v2", "vectorizer.pkl"))
    model = load_pickle(os.path.join(MODELS_DIR, "v2", "logistic_regression.pkl"))
    load_s = time.perf_counter() - t0
    for _ in range(20):    # warm-up: NLTK and sklearn caches (not timed)
        model.predict_proba(vec.transform([thesis_prep.preprocess_text(
            thesis_prep.raw_v2("Warm-up headline", "Officials said on Monday the plan was approved."))]))

    rows = []
    for i, r in links.iterrows():
        rec = {"url": r["url"], "source": r["source"], "ok": False, "error": ""}
        t_start = time.perf_counter()
        try:
            art = url_fetch.fetch_article(r["url"])
        except url_fetch.FetchError as e:
            rec.update(error=str(e), total_ms=(time.perf_counter() - t_start) * 1000)
            rows.append(rec)
            print(f"  [{i + 1:2d}] FAILED  {rec['total_ms']:7.0f} ms  {e}")
            time.sleep(PAUSE_S)
            continue
        t1 = time.perf_counter()
        cleaned = thesis_prep.preprocess_text(thesis_prep.raw_v2(art["title"], art["text"]))
        t2 = time.perf_counter()
        p_real = model.predict_proba(vec.transform([cleaned]))[0][1]
        t3 = time.perf_counter()
        rec.update(ok=True, words=art["words"], fetch_ms=art["fetch_ms"], extract_ms=art["extract_ms"],
                   preprocess_ms=(t2 - t1) * 1000, predict_ms=(t3 - t2) * 1000,
                   total_ms=(t3 - t_start) * 1000, p_real=p_real)
        rows.append(rec)
        print(f"  [{i + 1:2d}] {rec['total_ms']:7.0f} ms  (fetch {rec['fetch_ms']:6.0f}, extract "
              f"{rec['extract_ms']:5.0f}, prep {rec['preprocess_ms']:5.1f}, model {rec['predict_ms']:4.1f})"
              f"  {art['words']:5d} words  P(real) {p_real:.2f}")
        time.sleep(PAUSE_S)

    det = pd.DataFrame(rows)
    num = ["fetch_ms", "extract_ms", "preprocess_ms", "predict_ms", "total_ms"]
    det[num] = det[num].astype(float).round(2)
    det["p_real"] = det["p_real"].astype(float).round(4)
    det.to_csv(os.path.join(RESULTS_DIR, "url_latency_details.csv"), index=False)

    ok = det[det["ok"]]
    total = ok["total_ms"].values
    machine = {"python": platform.python_version(), "sklearn": sklearn.__version__,
               "os": platform.platform(), "processor": platform.processor(),
               "cpu_count": os.cpu_count()}
    row = {"model": "v2 Logistic Regression", "input": "url", "n_texts": len(ok),
           "text_source": "URL: real article links in data/ood_links.csv (Al Jazeera, The Daily Star)",
           "mean_words": round(ok["words"].mean(), 1),
           "mean_ms": total.mean(), "median_ms": np.median(total),
           "p95_ms": np.percentile(total, 95), "max_ms": total.max(),
           "mean_preprocess_ms": ok["preprocess_ms"].mean(),
           "mean_vectorize_predict_ms": ok["predict_ms"].mean(),
           "model_load_seconds": round(load_s, 3),
           "mean_fetch_ms": ok["fetch_ms"].mean(), "median_fetch_ms": ok["fetch_ms"].median(),
           "mean_extract_ms": ok["extract_ms"].mean(),
           "n_failed": int((~det["ok"]).sum()),
           "measured_at": datetime.now().strftime("%Y-%m-%d %H:%M"), **machine}
    for k in ["mean_ms", "median_ms", "p95_ms", "max_ms", "mean_preprocess_ms",
              "mean_vectorize_predict_ms", "mean_fetch_ms", "median_fetch_ms", "mean_extract_ms"]:
        row[k] = round(float(row[k]), 2)

    # Keep the text rows of 11_latency.py, replace any earlier URL row.
    old = pd.read_csv(LATENCY_CSV) if os.path.exists(LATENCY_CSV) else pd.DataFrame()
    if len(old):
        if "input" not in old.columns:
            old.insert(1, "input", "text")
        old = old[old["input"] != "url"]
    table = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    front = ["model", "input"]
    table = table[front + [c for c in table.columns if c not in front]]
    table["n_failed"] = table["n_failed"].astype("Int64")      # 0, not 0.0 (blank on text rows)
    table.to_csv(LATENCY_CSV, index=False)

    print(f"\n{len(ok)} of {len(det)} links worked ({row['n_failed']} failed).")
    print(f"Total per check by link: mean {row['mean_ms']:.0f} ms, median {row['median_ms']:.0f}, "
          f"p95 {row['p95_ms']:.0f}, max {row['max_ms']:.0f}")
    print(f"  of which download {row['mean_fetch_ms']:.0f} ms, extraction {row['mean_extract_ms']:.0f} ms, "
          f"preprocessing {row['mean_preprocess_ms']:.1f} ms, model {row['mean_vectorize_predict_ms']:.1f} ms (means)")
    print("DONE. Files written: results/latency.csv, results/url_latency_details.csv")


if __name__ == "__main__":
    main()
