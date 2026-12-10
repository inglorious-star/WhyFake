"""
WhyFake  --  Flask web app of the thesis (FYDP Phase-II)
========================================================
The one web app kept for the thesis. A user pastes a news text or a link;
WhyFake says Likely real or Likely fake with a confidence level (High / Medium /
Low) and shows which words drove the decision.

Verdict (since 2026-11-25): real if the model's P(real) >= 0.50, else fake: the same
threshold as every metric in the thesis. Confidence: High if P >= 0.80 or <= 0.20,
Medium if 0.65-0.80 or 0.20-0.35, Low if 0.35-0.65. Short text (2026-11-27): if the
model knows only 2-3 words of the text it still gives a verdict, but always with Low
confidence and short_text = true. Only if it knows fewer than 2 words is the verdict
"not_enough_text" ("Not enough text to judge"). There is no "uncertain" verdict any more.

Pages and API
    /                    the single-page interface (templates/index.html)
    POST /api/predict    {"text": "..."} or {"url": "https://..."},
                         optional "model_version": "v2" (default) | "original" | "short_view",
                         optional "compare": true -> also returns original LR and v2 LR side by side,
                         optional "force": true -> analyse a link even though the source check
                         warned ("Analyze anyway")
    GET  /api/health     which models are loaded
    GET  /api/models     measured metrics, read from the project's results/ CSVs

Models (all TF-IDF + Logistic Regression trained on ISOT; label 1 = real, 0 = fake)
    v2          DEFAULT. ../models/v2/logistic_regression.pkl + vectorizer.pkl
                (scripts/6_full_evaluation.py, Reuters dateline and every "reuters"
                removed). Chosen because M4 (9_out_of_distribution.py) found it
                transfers best to other news sources.
    original    ../models/original/... trained on ISOT as downloaded. Kept only
                for compare mode, to show what the Reuters shortcut does.
    short_view  models/app_model.pkl + app_vectorizer.pkl in this folder, trained
                by training/train_app_model.py on articles + titles + opening
                sentences, with its own cleaning (textprep.py). Optional.
    bangla      ../models/bangla/logistic_regression.pkl + vectorizer.pkl
                (scripts/13_bangla.py, BanFakeNews-2.0, experiment M6). Chosen
                AUTOMATICALLY when more than 30% of the letters of the text are
                Bangla (Unicode U+0980-U+09FF); otherwise an English model is used.
                Cleaning: bangla_prep.py (exact copy of the training preprocessing).

Text cleaning for v2 and original is thesis_prep.py: exact copies of the
training preprocess_text() and the v2 Reuters stripping. Check it with
    python app.py --selftest

Word-level explanation: for every word of the text that the model knows,
contribution = (TF-IDF value of the word in this text) x (the model's coefficient
for that word). A positive coefficient pushes toward "real", a negative one
toward "fake". The app lists the words with the largest contributions toward
real and toward fake (same for English and Bangla).

Link gate (since 2026-11-25), in this order:
  1. url_fetch.validate_link(): http/https and a real-looking domain, else HTTP 422
     with stage "format".
  2. Source check (experiment M7, source_check.py + trusted_sources.json, link text only,
     BEFORE any download): Known outlet -> go on. Lookalike of X or Known satire/fake
     source -> stop with a red warning ("gate" level "danger"); Unknown source -> stop
     with an amber warning (level "warning"). Both answers are HTTP 200 with "gate" and
     no verdict; the page offers "Analyze anyway", which re-sends with "force": true.
     After a redirect to another site, that site is checked the same way.
  3. After the download, url_fetch.not_article_reason(): a headline and 120+ words of
     text (og:type / publication date used when the page has them), else HTTP 422 with
     stage "not_article".
The source check stops or allows the analysis; it never changes the model's verdict.
M8 (16_calibration.py) and M9 (17_multisource.py) tested a calibrated model and a
multi-source "v3" model; their decision rules kept the uncalibrated v2 LR, so the models
here are unchanged. (M8 also tested widths of the old Uncertain band, which no longer exists.)

Privacy: submitted text and links are processed in memory only. The server
writes nothing to disk and logs no text. History is kept in the user's browser.

Run (from the fake_news_detection folder):
    python whyfake_app/app.py         -> http://localhost:5000
"""
import os
import re
import sys
import time
import csv
import math

from flask import Flask, request, jsonify, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))          # .../fake_news_detection/whyfake_app
PROJECT_DIR = os.path.dirname(HERE)                         # .../fake_news_detection
THESIS_MODELS = os.path.join(PROJECT_DIR, "models")
THESIS_RESULTS = os.path.join(PROJECT_DIR, "results")
sys.path.insert(0, HERE)

import thesis_prep   # noqa: E402
import bangla_prep   # noqa: E402
import textprep      # noqa: E402
import url_fetch     # noqa: E402
import source_check  # noqa: E402
import lite_tfidf    # noqa: E402  (11 Dec 2026: old models without scikit-learn, saves ~110 MB)
try:                 # revision Dec 2026: XLM-R + evidence + learned fusion (see pipeline.py)
    import pipeline              # noqa: E402
    import domain_reputation     # noqa: E402
    PIPELINE_ERROR = ""
except Exception as _e:          # missing file / package -> the app still runs with the old model only
    pipeline, domain_reputation, PIPELINE_ERROR = None, None, f"{type(_e).__name__}: {_e}"

DEFAULT_MODEL = "v2"
MIN_KNOWN_TERMS = 2      # fewer known words than this -> "Not enough text to judge", no verdict
SHORT_TEXT_TERMS = 4     # 2-3 known words -> verdict, but Low confidence + short_text (2026-11-27;
                         # was "no verdict below 4" until then, which refused most short headlines)
MAX_CHARS = 100_000      # longer input is cut (a very long article is still ~15,000 words)
BANGLA_THRESHOLD = 0.30  # > 30% of the letters in U+0980-U+09FF -> Bangla model
# Verdict (2026-11-25, same for every model and language): the 0.50 threshold that every
# metric in the thesis uses.  p = the model's probability that the text is real.
#   p >= 0.50 -> "real" ("Likely real"),  p < 0.50 -> "fake" ("Likely fake")
# Confidence = how far p is from 0.50:
#   high    p >= 0.80 or p <= 0.20
#   medium  0.65 <= p < 0.80 or 0.20 < p <= 0.35
#   low     0.35 < p < 0.65
# Short text: MIN_KNOWN_TERMS <= known < SHORT_TEXT_TERMS -> verdict as usual, confidence forced to
# "low" and short_text = true. Exception: fewer than MIN_KNOWN_TERMS known words ->
# verdict "not_enough_text" and no confidence ("Not enough text to judge").
VERDICT_THRESHOLD = 0.50
BANGLA_NOTICE = ("Bangla model is trained on news from 2018-2020; "
                 "results on recent news may be less reliable.")


def verdict_from(p_real):
    return "real" if p_real >= VERDICT_THRESHOLD else "fake"


def confidence_from(p_real):
    if p_real >= 0.80 or p_real <= 0.20:
        return "high"
    if p_real >= 0.65 or p_real <= 0.35:
        return "medium"
    return "low"

app = Flask(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
LITE_DIR = os.path.join(HERE, "models", "lite")


def _lite(key):
    """(vectorizer, model) of an old TF-IDF + LR model, exported from the trained scikit-learn files by
    export_lite_models.py; gives identical probabilities without importing scikit-learn (memory)."""
    return lite_tfidf.load(os.path.join(LITE_DIR, f"{key}.npz"))


_V2, _ORIG, _SHORT, _BN = _lite("v2"), _lite("original"), _lite("short_view"), _lite("bangla")


def _short_view_raw(title, body):
    """Same join as training/train_app_model.py: title + ' . ' + text."""
    return f"{title} . {body}" if title else body


# raw(title, body) builds the text the model was trained on; clean() is its preprocessing.
MODELS = {
    "v2": {"label": "v2 Logistic Regression (Reuters cues removed)", "short": "v2 LR",
           "raw": thesis_prep.raw_v2, "clean": thesis_prep.preprocess_text,
           "model": _V2[1], "vec": _V2[0]},
    "original": {"label": "Original Logistic Regression (ISOT as downloaded)", "short": "Original LR",
                 "raw": thesis_prep.raw_original, "clean": thesis_prep.preprocess_text,
                 "model": _ORIG[1], "vec": _ORIG[0]},
    "short_view": {"label": "Short-view model (trained on headlines too)", "short": "Short-view",
                   "raw": _short_view_raw, "clean": textprep.preprocess,
                   "model": _SHORT[1], "vec": _SHORT[0]},
    # Bangla: chosen automatically for Bangla text (scripts/13_bangla.py, BanFakeNews-2.0).
    # Training text was Headline + " " + Content, the same join as raw_original().
    "bangla": {"label": "Bangla Logistic Regression (BanFakeNews-2.0)", "short": "Bangla LR",
               "raw": thesis_prep.raw_original, "clean": bangla_prep.preprocess_bangla,
               "model": _BN[1], "vec": _BN[0]},
}
ENGLISH_MODELS = ("v2", "original", "short_view")
for _key, _m in MODELS.items():
    # coef_[0] is the weight of class 1 only if the classes are ordered [0, 1]
    assert list(_m["model"].classes_) == [0, 1], f"{_key}: unexpected class order"
    _m["names"] = _m["vec"].get_feature_names_out()
    _m["weights"] = _m["model"].coef_[0]          # positive weight pushes toward "real"


def explain(m, row, toward_real, k=8):
    """Words in this text that pushed most toward the side the model chose.
    contribution = TF-IDF value of the word in this text x model coefficient."""
    row = row.tocoo()
    c = [(m["names"][j], float(v * m["weights"][j])) for j, v in zip(row.col, row.data)]
    c = [(w, x) for w, x in c if x != 0 and (x > 0) == toward_real]
    c.sort(key=lambda wx: abs(wx[1]), reverse=True)
    return [{"word": str(w), "contribution": round(x, 4)} for w, x in c[:k]]


def classify(key, title, body):
    """Run one model on (title, body). Returns a JSON-ready dict."""
    m = MODELS[key]
    t0 = time.perf_counter()
    cleaned = m["clean"](m["raw"](title, body))
    t1 = time.perf_counter()
    X = m["vec"].transform([cleaned])
    known = int(X.nnz)
    out = {"model": m["label"], "model_short": m["short"], "model_version": key, "known_terms": known}
    if known == 0:
        out.update(unsupported="vocabulary", verdict="not_enough_text", confidence=None, real_conf=None,
                   fake_conf=None, top_tokens=[], explanation=[], toward_real=[], toward_fake=[],
                   low_coverage=True, message="None of these words are in the model's vocabulary, "
                                               "so it cannot judge this text. Paste the full "
                                               "article or a longer paragraph.")
        return out
    p_fake, p_real = (float(p) for p in m["model"].predict_proba(X)[0])
    t2 = time.perf_counter()
    expl = explain(m, X[0], toward_real=p_real >= VERDICT_THRESHOLD)
    enough = known >= MIN_KNOWN_TERMS
    short = enough and known < SHORT_TEXT_TERMS
    out.update(verdict=verdict_from(p_real) if enough else "not_enough_text",
               confidence=("low" if short else confidence_from(p_real)) if enough else None,
               short_text=short,
               real_conf=round(p_real * 100, 1), fake_conf=round(p_fake * 100, 1),
               explanation=expl, top_tokens=[e["word"] for e in expl],
               toward_real=explain(m, X[0], True, k=10), toward_fake=explain(m, X[0], False, k=10),
               low_coverage=not enough,
               preprocess_ms=round((t1 - t0) * 1000, 2), predict_ms=round((t2 - t1) * 1000, 2))
    return out


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    # Served as a plain file, not through Jinja: the page's JavaScript uses "{{" and
    # "${{...}}", which Jinja would try (and fail) to parse as template code.
    # no-cache (2026-11-27): browsers must re-check the page on every visit, so after a redeploy
    # nobody keeps an old page that misreads the new server answers.
    resp = send_from_directory(os.path.join(HERE, "templates"), "index.html", max_age=0)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/manifest.webmanifest")
def manifest():
    # 8 Dec 2026: lets phones install WhyFake as an app; its share_target puts WhyFake in the Share menu, so a
    # shared article arrives with its headline (the page title) even when the site blocks our server.
    resp = send_from_directory(os.path.join(HERE, "static"), "manifest.webmanifest", mimetype="application/manifest+json", max_age=0)
    return resp


@app.route("/sw.js")
def service_worker():
    resp = send_from_directory(os.path.join(HERE, "static"), "sw.js", mimetype="application/javascript", max_age=0)
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "models": {k: v["label"] for k, v in MODELS.items()},
                    "default_model": DEFAULT_MODEL, "url_input": True, "source_check": len(source_check.TRUSTED),
                    "source_check_outlets": len({e["name"] for e in source_check.TRUSTED}),
                    "source_check_satire": len(source_check.SATIRE),
                    "languages": {"en": "v2 (default), original, short_view", "bn": "bangla (automatic)"},
                    "bangla_threshold": BANGLA_THRESHOLD,
                    "url_timeout_s": url_fetch.TIMEOUT_S, "stores_text": False,
                    "pipeline": pipeline.status() if pipeline else {"engine": "baseline_only", "error": PIPELINE_ERROR}})


def _num(v):
    """CSV cell -> int / float / None / str, like pandas did (NaN and empty -> None)."""
    if v is None or v == "" or v.lower() == "nan":
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except ValueError:
        return v


def _read_csv(path):
    """Rows of a small results CSV as dicts (no pandas: keeps the server's memory low)."""
    with open(path, encoding="utf-8", newline="") as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


@app.route("/api/models")
def models_info():
    """Numbers shown on the Models page, read from CSVs (never typed by hand)."""
    out = {"app": [], "thesis_cv": [], "ood": [], "bangla": [], "bangla_data": []}
    path = os.path.join(HERE, "results", "app_model_metrics.csv")
    if os.path.exists(path):
        out["app"] = _read_csv(path)
    path = os.path.join(THESIS_RESULTS, "cv_summary.csv")
    if os.path.exists(path):
        out["thesis_cv"] = [r for r in _read_csv(path) if r.get("model") == "Logistic Regression"]
    path = os.path.join(THESIS_RESULTS, "ood_results.csv")
    if os.path.exists(path):
        cols = ["test_set", "model_family", "n", "f1", "f1_ci_low", "f1_ci_high", "in_dataset_f1"]
        out["ood"] = [{c: r.get(c) for c in cols} for r in _read_csv(path)
                      if (r.get("model") == "Logistic Regression" and r.get("model_family") in ("original", "v2"))
                      or r.get("model_family") == "short_view_model"]
    path = os.path.join(THESIS_RESULTS, "bangla_results.csv")
    if os.path.exists(path):
        cols = ["evaluation", "variant", "model", "accuracy", "macro_f1", "f1_fake", "f1_real",
                "macro_f1_sd", "f1_fake_sd", "f1_real_sd"]
        out["bangla"] = [{c: r.get(c) for c in cols} for r in _read_csv(path)
                         if r.get("evaluation") == "cv5"
                         or (r.get("evaluation") == "holdout" and r.get("model") == "Logistic Regression")]
    path = os.path.join(THESIS_RESULTS, "bangla_dataset_summary.csv")
    if os.path.exists(path):
        out["bangla_data"] = _read_csv(path)
    return jsonify(out)


@app.errorhandler(Exception)
def handle_error(e):
    """Return errors as JSON for the API, so the page can show a clear message."""
    code = getattr(e, "code", 500)
    if code == 500:
        app.logger.exception("Request failed")
    if request.path.startswith("/api/"):
        return jsonify({"error": "Server error: " + type(e).__name__}), code
    return (f"<h1>Error {code}</h1><p>{type(e).__name__}. Check the terminal running app.py.</p>", code)


def gate_answer(src, checked=None):
    """Answer for a link that is not from a known outlet: no download (or, after a redirect to
    another site, no analysis), only a warning. The page offers "Analyze anyway" (force=true).
    level "danger" (red) for lookalikes and known satire/fake sites, "warning" (amber) for
    sites that are simply not on the list."""
    c = checked or src
    if c["status"] == "lookalike":
        level = "danger"
        msg = f"This link imitates {c['outlet']}. It is not {c['outlet']}'s official website."
    elif c["status"] == "satire":
        level = "danger"
        msg = f"This link is from {c['outlet']}, a known satire or fake-news site. It is not a news report."
    else:
        level = "warning"
        msg = "This site is not in our list of recognised news portals."
    return {"gate": {"level": level, "status": c["status"], "message": msg,
                     "after_redirect": checked is not None},
            "source_check": src}


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    key = data.get("model_version") or DEFAULT_MODEL
    if key not in MODELS:
        key = DEFAULT_MODEL
    url = (data.get("url") or "").strip()
    article = None

    t_start = time.perf_counter()
    src = None
    if url:
        # Link gate (2026-11-25). 1: is it a web address at all? 2: source check from the
        # link text, BEFORE anything is downloaded. 3 (after the download): is it a news article?
        force = bool(data.get("force"))   # the user pressed "Analyze anyway" on a gate warning
        try:
            url = url_fetch.validate_link(url)
        except url_fetch.FetchError as e:
            return jsonify({"error": str(e), "stage": "format",
                            "source_check": source_check.check_url(url)}), 422
        src = source_check.check_url(url)
        # Dec 2026 revision: only lookalikes and known satire/fake sites are stopped. Unknown sources
        # are now CHECKED (evidence + 11,520-domain reputation) instead of being turned away.
        if not force and src["status"] in ("lookalike", "satire"):
            return jsonify(gate_answer(src))
        pasted = (data.get("text") or "").strip()
        if pasted:
            # 8 Dec 2026: some outlets (e.g. behind Cloudflare bot protection) refuse every automated download.
            # WhyFake does not get around that; the user pastes the headline/first lines instead, and the link
            # is still used for the source check, the reputation and leaving the outlet's own site out of the
            # news-coverage count.
            if len(pasted) < 10:
                return jsonify({"error": "Please paste at least the headline of the article.", "stage": "paste",
                                "source_check": src}), 400
            article = {"url": url, "final_url": url, "title": "", "text": pasted[:MAX_CHARS], "date": "", "pagetype": "",
                       "words": len(pasted.split()), "pasted": True}
        else:
            try:
                article = url_fetch.fetch_article(url)
            except url_fetch.FetchError as e:
                return jsonify({"error": str(e), "stage": "fetch", "source_check": src, "can_paste": True,
                                "slug_headline": url_fetch.headline_from_link(url)}), 422
        final = source_check.check_url(article.get("final_url") or url)
        if final["host"] != src["host"]:
            src["redirected_to"] = final      # the page came from another site after redirects
            if not force and final["status"] in ("lookalike", "satire"):
                return jsonify(gate_answer(src, final))
        why = None if article.get("pasted") else url_fetch.not_article_reason(article)
        if why:
            return jsonify({"error": f"{url_fetch.NOT_ARTICLE}: {why}. Paste the article text instead.",
                            "stage": "not_article", "source_check": src, "can_paste": True}), 422
        title, body = article["title"], article["text"][:MAX_CHARS]
    else:
        title, body = "", (data.get("text") or "").strip()[:MAX_CHARS]
        if len(body) < 10:
            return jsonify({"error": "Please enter at least 10 characters, or paste a link."}), 400

    # Language: Bangla model if more than 30% of the letters are Bangla, else English.
    share = bangla_prep.bangla_share(f"{title} {body}")
    language = "bn" if share > BANGLA_THRESHOLD else "en"
    if language == "bn":
        key = "bangla"
    else:
        if key not in ENGLISH_MODELS:
            key = DEFAULT_MODEL
        if len(re.findall(r"[A-Za-z]{3,}", f"{title} {body}")) < 3:
            res = {"unsupported": "language", "model": MODELS[key]["label"], "language": "other",
                   "message": "WhyFake reads English and Bangla news. This text looks like "
                              "neither. / WhyFake ইংরেজি ও বাংলা খবর পড়তে পারে।"}
            if article:
                res["article"] = article
                res["source_check"] = src
            return jsonify(res)

    out = classify(key, title, body)
    out["language"] = language
    if language == "bn":
        out["notice"] = BANGLA_NOTICE
    out["bangla_share"] = round(share * 100, 1)
    if data.get("compare") and language == "bn":
        out["compare_note"] = ("Compare mode shows the two English models (original vs v2) and is not "
                               "available for Bangla text. The Bangla model was used.")
    elif data.get("compare"):
        out["compare"] = {k: (dict(out) if k == key else classify(k, title, body))
                          for k in ("original", "v2")}
        # Did the text contain the cue that v2 removes?
        out["compare"]["reuters_cue"] = bool(thesis_prep.REUTERS_RE.search(f"{title} {body}"))
    if article:
        out["article"] = article
        out["source_check"] = src          # separate panel; does not touch out["verdict"]
    if article and domain_reputation:
        out["reputation"] = domain_reputation.reputation_for_url(article.get("final_url") or url)
        out["reputation"].pop("source_check", None)
    # Dec 2026 revision: the verdict comes from the learned fusion (XLM-R + fact-checks + news coverage).
    # The TF-IDF + LR result above is kept as "baseline" (shown in the Evidence card), never mixed in by hand.
    if pipeline and not data.get("baseline_only"):
        try:
            dom = (out.get("reputation") or {}).get("domain") if article else None
            ev = pipeline.check(title, body, url_domain=dom)
            p = ev["p_real"]
            if p is None:        # evidence unreachable in light mode: keep the old model's verdict, say so
                out["evidence"] = ev
                out["evidence_error"] = "The news search could not be reached, so the verdict below is the old text model's."
                raise StopIteration
            out["baseline"] = {k: out.get(k) for k in ("model", "verdict", "confidence", "real_conf", "fake_conf",
                                                         "known_terms", "low_coverage", "short_text")}
            for k in ("unsupported", "message", "notice"):
                out.pop(k, None)     # the "Bangla model 2018-2020" notice is about the old model only
            out.update(verdict=verdict_from(p), confidence=confidence_from(p), real_conf=round(p * 100, 1),
                       fake_conf=round(100 - p * 100, 1), low_coverage=False, short_text=False, evidence=ev,
                       model_label={"full": "WhyFake fusion: XLM-RoBERTa + fact-checks + news coverage",
                                    "evidence_only": "WhyFake fusion (light mode): fact-checks + news coverage",
                                    "model_only": "XLM-RoBERTa only (news search unreachable)"}[ev["engine"]])
            out["model"] = out["model_label"]
            if ev.get("unverified"):   # no evidence either way -> shown as "Unverified", the lean kept for the record
                out.update(unverified=True, lean=verdict_from(p), confidence="low")
        except StopIteration:
            pass
        except Exception as e:
            app.logger.exception("pipeline failed")
            out["evidence_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    out["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
    return jsonify(out)


# ---------------------------------------------------------------------------
# Self-test: is thesis_prep.py really the training preprocessing?
# ---------------------------------------------------------------------------
def selftest(n=2000):
    """Rebuild n ISOT articles (spread over real and fake) with thesis_prep and compare
    with the cached training texts data/clean_original.csv and data/clean_v2.csv.
    Then the same for n BanFakeNews-2.0 articles with bangla_prep (data/clean_bangla.csv)."""
    import pandas as pd   # only for this local self-test
    data = os.path.join(PROJECT_DIR, "data")
    t = pd.read_csv(os.path.join(data, "True.csv"))
    f = pd.read_csv(os.path.join(data, "Fake.csv"))
    df = pd.concat([t, f], ignore_index=True)       # same order as 6_full_evaluation.py
    df["title"], df["text"] = df["title"].fillna(""), df["text"].fillna("")
    idx = df.sample(n=n, random_state=42).index
    ok = True
    for version, raw in (("original", thesis_prep.raw_original), ("v2", thesis_prep.raw_v2)):
        cached = pd.read_csv(os.path.join(data, f"clean_{version}.csv"))["cleaned_text"].fillna("")
        same = sum(thesis_prep.preprocess_text(raw(df.at[i, "title"], df.at[i, "text"])) == cached[i]
                   for i in idx)
        print(f"  {version:<9} {same:,} of {n:,} articles identical to data/clean_{version}.csv")
        ok &= same == n
    raw_bn = os.path.join(data, "banfakenews2", "All60Kdataset.csv")
    cache_bn = os.path.join(data, "clean_bangla.csv")
    if os.path.exists(raw_bn) and os.path.exists(cache_bn):
        cached = pd.read_csv(cache_bn, dtype={"cleaned_text": "string"}, keep_default_na=False)["cleaned_text"]
        idx = set(pd.Series(range(len(cached))).sample(n=n, random_state=42))
        same = checked = 0
        for chunk in pd.read_csv(raw_bn, usecols=["Headline", "Content"], chunksize=4000, dtype="string"):
            for i, h, c in zip(chunk.index, chunk["Headline"].fillna(""), chunk["Content"].fillna("")):
                if i in idx:
                    checked += 1
                    same += bangla_prep.preprocess_bangla(thesis_prep.raw_original(h, c)) == cached[i]
        print(f"  bangla    {same:,} of {checked:,} articles identical to data/clean_bangla.csv")
        ok &= same == checked == n
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if pipeline:   # load XLM-R in the background so the first check is fast
        import threading
        threading.Thread(target=pipeline.status, daemon=True).start()
    port = int(os.environ.get("PORT", 5000))
    print(f"WhyFake running -> http://localhost:{port}  (default model: {MODELS[DEFAULT_MODEL]['label']})")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False)
