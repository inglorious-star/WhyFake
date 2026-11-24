"""
10_fetch_ood_articles.py  --  FYDP Phase-II, helper for experiment M4
======================================================================
Turns the link sheet you and Nakib fill in (data/ood_links.csv) into the
test file M4 needs (data/ood_handcollected.csv).

What it does
  1. For every row whose `text` cell is empty, downloads the page and extracts
     the headline + article body (trafilatura). Rows where you pasted the text
     yourself (social-media posts, dead links) are kept exactly as pasted.
  2. Fills in the publication date if you left it empty and the page has one.
  3. Checks the set and prints warnings: duplicate links, articles before 2025,
     too many Reuters articles, very short texts, and fake rows that look like
     a fact-checker's write-up instead of the false story itself.
  4. Writes data/ood_handcollected.csv and lists any links it could not fetch,
     so you can paste those texts by hand and run it again.

Input columns (data/ood_links.csv, exported from the Google Sheet as CSV):
  url, label, format, source, date, collected_by, text, notes
    label  : 1 = real, 0 = fake
    format : article or post
    text   : leave empty to auto-fetch; paste the text for posts / dead links

Setup once:   python -m pip install trafilatura
Run from scripts/:   python 10_fetch_ood_articles.py
Re-running is safe: texts already fetched are cached in data/ood_fetch_cache.csv.
"""

import os
import re
import time

import pandas as pd

try:
    import trafilatura
except ImportError:
    raise SystemExit("trafilatura is missing. Run:  python -m pip install trafilatura")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
LINKS_CSV = os.path.join(DATA_DIR, "ood_links.csv")
CACHE_CSV = os.path.join(DATA_DIR, "ood_fetch_cache.csv")
OUT_CSV = os.path.join(DATA_DIR, "ood_handcollected.csv")

MIN_WORDS_ARTICLE = 80          # shorter "articles" are probably a failed extraction
MAX_REUTERS_REAL = 10           # Reuters datelines would favour the original model
PAUSE_SECONDS = 1.0             # be polite to news sites
FACTCHECK_WORDS = re.compile(
    r"fact[- ]?check|we rate|we rated|our ruling|pants on fire|misleading claim|false claim|"
    r"politifact|snopes|rumor scanner|afp fact", re.IGNORECASE)


def fetch(url):
    """Return (title, text, date) for a URL, or (None, None, None) if it fails."""
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        return None, None, None
    doc = trafilatura.bare_extraction(downloaded, include_comments=False, include_tables=False)
    if doc is None:
        return None, None, None
    if not isinstance(doc, dict):          # trafilatura >= 2.0 returns a Document object
        doc = doc.as_dict()
    return doc.get("title"), doc.get("text"), doc.get("date")


def load_cache():
    if os.path.exists(CACHE_CSV):
        return pd.read_csv(CACHE_CSV, dtype=str).fillna("").set_index("url").to_dict("index")
    return {}


def save_cache(cache):
    rows = [{"url": u, **v} for u, v in cache.items()]
    pd.DataFrame(rows, columns=["url", "title", "text", "date"]).to_csv(CACHE_CSV, index=False)


def main():
    if not os.path.exists(LINKS_CSV):
        raise SystemExit(f"Not found: {LINKS_CSV}\nExport the Google Sheet as CSV and save it there.")

    df = pd.read_csv(LINKS_CSV, dtype=str).fillna("")
    df.columns = [c.strip().lower() for c in df.columns]
    needed = ["url", "label", "format", "source", "date", "collected_by", "text"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in ood_links.csv: {missing}")
    df = df[(df["url"].str.strip() != "") | (df["text"].str.strip() != "")].reset_index(drop=True)
    print(f"Rows in sheet: {len(df)}")

    # ---- 1. fetch missing texts --------------------------------------------
    cache = load_cache()
    failed = []
    to_fetch = df.index[df["text"].str.strip() == ""].tolist()
    print(f"Rows to fetch automatically: {len(to_fetch)}\n")
    for n, i in enumerate(to_fetch, 1):
        url = df.at[i, "url"].strip()
        if url in cache and cache[url]["text"]:
            title, text, date = cache[url]["title"], cache[url]["text"], cache[url]["date"]
            status = "cached"
        else:
            try:
                title, text, date = fetch(url)
            except Exception as e:  # network errors, odd pages
                title, text, date = None, None, None
                print(f"    error: {e}")
            time.sleep(PAUSE_SECONDS)
            status = "ok" if text else "FAILED"
            if text:
                cache[url] = {"title": title or "", "text": text, "date": date or ""}
                save_cache(cache)
        print(f"  [{n:>3}/{len(to_fetch)}] {status:<6} {url[:90]}")
        if text:
            full = f"{title}\n{text}" if title and not text.startswith(title) else text
            df.at[i, "text"] = full.strip()
            if not df.at[i, "date"].strip() and date:
                df.at[i, "date"] = date
        else:
            failed.append(url)

    # ---- 2. checks -----------------------------------------------------------
    df["word_count"] = df["text"].str.split().str.len().fillna(0).astype(int)
    warnings = []

    bad_label = df[~df["label"].str.strip().isin(["0", "1"])]
    for _, r in bad_label.iterrows():
        warnings.append(f"label must be 0 or 1: {r['url'] or r['text'][:60]}")

    dup_urls = df[df["url"].str.strip().ne("") & df.duplicated("url", keep=False)]
    for u in dup_urls["url"].unique():
        warnings.append(f"duplicate link: {u}")
    dup_text = df[df["text"].str.strip().ne("") & df.duplicated("text", keep=False)]
    if len(dup_text):
        warnings.append(f"{len(dup_text)} rows have identical text")

    years = pd.to_datetime(df["date"], errors="coerce").dt.year
    for _, r in df[years < 2025].iterrows():
        warnings.append(f"published before 2025 ({r['date']}): {r['url']}")
    no_date = (years.isna()).sum()
    if no_date:
        warnings.append(f"{no_date} rows have no readable date - fill the date column")

    real = df[df["label"].str.strip() == "1"]
    n_reuters = real["source"].str.contains("reuters", case=False).sum() + \
        real["url"].str.contains("reuters.com", case=False).sum()
    if n_reuters > MAX_REUTERS_REAL:
        warnings.append(f"{n_reuters} real rows are from Reuters (limit {MAX_REUTERS_REAL})")

    short = df[(df["format"].str.strip().str.lower() == "article") & (df["word_count"] < MIN_WORDS_ARTICLE)
               & (df["text"].str.strip() != "")]
    for _, r in short.iterrows():
        warnings.append(f"article has only {r['word_count']} words (extraction may have failed): {r['url']}")

    fake = df[df["label"].str.strip() == "0"]
    for _, r in fake[fake["text"].str.contains(FACTCHECK_WORDS)].iterrows():
        warnings.append(f"fake row looks like a fact-check write-up, paste the false story itself: "
                        f"{r['url'] or r['text'][:60]}")

    # ---- 3. save -------------------------------------------------------------
    ready = df[df["text"].str.strip() != ""].copy()
    ready["label"] = ready["label"].str.strip()
    ready["format"] = ready["format"].str.strip().str.lower()
    cols = ["text", "label", "format", "source", "url", "date", "collected_by", "word_count"]
    ready[cols].to_csv(OUT_CSV, index=False, encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"Saved {len(ready)} rows -> data/ood_handcollected.csv")
    view = ready.assign(cls=ready["label"].map({"1": "real", "0": "fake"}).fillna("?"))
    summary = view.groupby(["cls", "format"]).agg(rows=("text", "size"),
                                                  median_words=("word_count", "median"))
    print(summary.to_string())
    if failed:
        print(f"\nCould not fetch {len(failed)} link(s) - open each, paste the text into the sheet, re-run:")
        for u in failed:
            print(f"  {u}")
    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("\nNo warnings.")
    print("=" * 70)


if __name__ == "__main__":
    main()
