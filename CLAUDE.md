Project/app name: WhyFake — use it in all code, UI text, README, figures and docs; ‘Veritas’/’SatyaScan’ are retired names.
The augmented app model (full articles + titles + opening sentences) is the “short-view model”
(formerly “WhyFake model”, before that “Veritas v3”/“Shottoddhar v3”). Never call a model “WhyFake”:
WhyFake is the app. The ONE thesis app is `whyfake_app/` (copied 2026-11-19 from
../aibc_fake_news_detection/satyascan, which is kept for now but no longer used by anything here).
It serves v2 Logistic Regression by default.

# Project: Real-Time Fake News Detection System Using NLP and Machine Learning

Final Year Design Project (FYDP Phase-II), Dept. of CSE, Daffodil International University.
Team: Fahim Montasir (research/experiments) and Md. Ahsanur Rahman Nakib (web app/system).
Hard deadline: thesis book submitted Sat 2026-11-28. Code freeze: Mon 2026-11-23 at noon.

## Research question
How effectively can classical ML models with TF-IDF features detect fake news, and to what
extent does their performance reflect genuine content-based discrimination versus
dataset-specific stylistic artifacts (e.g. the Reuters source attribution in ISOT)?

## Environment
- Windows, PowerShell, plain `python` (no virtual environment). Run scripts from `scripts/`.
- Libraries: numpy, pandas, scikit-learn, nltk, matplotlib, seaborn, flask, scipy, trafilatura (2.3.1).
- No GPU. Classical ML only (DistilBERT, if ever done, runs on Google Colab, not here).

## Folder layout
- `data/True.csv`, `data/Fake.csv` - ISOT dataset (21,417 real from Reuters, 23,481 fake).
- `data/clean_original.csv`, `clean_v1.csv`, `clean_v2.csv` - cached preprocessed versions
  (columns: cleaned_text, label; same 44,898 rows in the same order in all three).
- `data/preprocessed_data.csv` - Phase-I cache. Do not delete.
- `data/banfakenews2/All60Kdataset.csv` - BanFakeNews-2.0 (Bangla, ~290 MB; columns Headline, Content, Label;
  no source/category/date column). `data/clean_bangla.csv` - its preprocessed cache (all 61,581 rows, file order).
- `scripts/` - numbered pipeline scripts (1_... to 5c_... from Phase-I; 6_ to 17_ are Phase-II).
- `models/best_model.pkl`, `models/vectorizer.pkl` - Phase-I model (used by scripts 3_-5c_ and the archived
  Phase-I app). Do not overwrite.
- `models/original|v1|v2/` - Phase-II models per dataset version (4 models + vectorizer each).
- `models/bangla/` - M6 Bangla models (4 models + vectorizer, 80/20 training part).
- `models/calibrated/` - M8 sigmoid-calibrated v2 LR and Bangla LR (NOT used by the app).
- `models/v3/` - M9 LR trained on ISOT-v2 train + 80% McIntire (NOT used by the app).
- `results/` - Phase-II tables (CSV) and `results/figures/` (PNG, 200 dpi).
- `whyfake_app/` - THE web app (see "WhyFake app" below). Start: `python whyfake_app/app.py`.
- `_archive/` (git-ignored, see its README) - moved here 2026-11-24, nothing deleted: `phase1_app/` (Phase-I
  `app.py`, `app_ablated_v2.py`, `templates/`, `static/`) and `aibc_satyascan/` (was
  ../aibc_fake_news_detection/satyascan; its venv no longer works after the move). Nothing imports them.
  Phase-I models stay in `models/` (scripts 3_-5c_ use them).
- `tests/test_app.py` - end-to-end app tests (unittest, no pytest): starts app.py on a free port; API tests;
  headless-Edge click-through via a small same-origin proxy inside the test (verdict + confidence, not enough
  text, compare checkbox, Bangla notice, red/amber link gate + Analyze anyway, history + dashboard incl. old
  "unsure" migration, whole UI in Bangla on all 7 pages; at 375 px and 1280 px EVERY page and panel of the
  original interface is present and visible (PARTS list in the test) and there is no horizontal scroll; at
  375 px also buttons >= 44 px tall and cards in one column; Light/Dark toggle: follows the computer at first,
  click remembered after reload, old saved themes converted, Bangla label); ArticleCheckTests (offline); --selftest.
  `python tests/test_app.py` (~50-80 s). 28 tests, all passed 2026-11-25 (the real-link test skips itself
  if the site does not answer). WHYFAKE_TEST_DUMP=file saves
  what the page recorded.
- `tests/ui_screenshots.py` - headless Edge driven over DevTools (stdlib WebSocket client): screenshots of every
  page + red/amber link warnings in Light and Dark at 375/1280 px -> results/ui_screenshots/<theme>-<width>/*.png
  (git-ignored, ~15 MB); contrast of every visible text vs what is behind it (incl. the collage's darkest/lightest
  spot; WCAG 4.5:1, large text 3:1; chart/radar/warning borders 3:1) -> contrast_summary.csv,
  contrast_failures.csv; theme behaviour (emulated prefers-color-scheme) -> theme_behaviour.csv.
  2026-11-25: 2,180 texts in 36 page views, 0 failures (lowest: clock on the collage, Dark 4.67, Light 4.93).
- `requirements.txt` (exact versions, only packages imported), `run_whyfake.bat` (double-click: starts the app,
  opens http://localhost:5000 when /api/health answers), `results/SUMMARY.md` (M1-M9 + figure captions),
  README sections "How to run" and "Reproduce the results".
- Git: repo initialised 2026-11-24 (branch main). `.gitignore` excludes data/, _archive/, caches and every
  model except the ones app.py loads at start-up (models/v2, models/original, models/bangla LR + vectorizer,
  whyfake_app/models; ~1 MB). Not yet pushed to GitHub.
- `data/bangla_recent_items.csv` (20 recent Bangla test items, M6 final check) and
  `data/bangla_recent_fetched.csv` (cached headline + body of its 10 real articles, fetched 2026-11-20).

## Dataset versions
- original: title + " " + text, as downloaded.
- v1: opening "CITY (Reuters) -" dateline removed from text (regex in 6_full_evaluation.py).
- v2: v1 plus every remaining "reuters" (case-insensitive) removed from title and text.
- Labels: 1 = real, 0 = fake. Empty texts and exact duplicate cleaned texts are dropped
  (5,820 duplicates, 9 empty -> 39,069 articles).

## Non-negotiable conventions
- `random_state=42` everywhere. 80/20 stratified split for single runs.
- TF-IDF: max_features=5000, ngram_range=(1,2), min_df=5, max_df=0.8, fitted on training data only
  (inside a Pipeline for cross-validation).
- Models: LogisticRegression(max_iter=1000), MultinomialNB(), RandomForestClassifier(n_estimators=100),
  LinearSVC(). Precision/recall/F1 with pos_label=1 (real).
- `preprocess_text()` must stay byte-for-byte identical across training scripts and Flask apps:
  lowercase -> remove URLs -> keep only letters/spaces -> collapse spaces -> nltk word_tokenize
  -> drop English stopwords and tokens of length <= 2.
- Every number that goes into the thesis must come from a CSV in `results/`. Never hand-type results.
- Figures: matplotlib, consistent model colors: LR #2a78d6, NB #eb6834, RF #1baf7a, Linear SVM #eda100.
  No top/right spines, light grey y-grid, readable labels, saved at 200 dpi.
- New scripts get the next number (8_, 9_, ...) and a docstring saying which experiment they serve,
  what they read, and what they write.
- Explain every script you write in plain language: the students must defend it in a viva.

## Status (as of 2026-11-25: decisive verdict + confidence, link gate, ~100-outlet list; ORIGINAL interface kept)
Done in Phase-I: pipeline, 3 models, Flask app, RF feature importance ("reuters" = top feature,
importance 0.188), ablation v1/v2.

Phase-II M1 done (6_full_evaluation.py), F1 %:
| Model | original | v1 | v2 |
|---|---|---|---|
| Linear SVM | 99.56 | 98.98 | 98.93 |
| Logistic Regression | 99.01 | 98.64 | 98.63 |
| Naive Bayes | 95.16 | 94.55 | 94.43 |
| Random Forest | 99.72 | 98.29 | 98.14 |
21,157 of 21,417 real articles start with a Reuters dateline.

Phase-II M2 done (7_cross_validation.py, 10-fold stratified CV, same folds for all versions/models).
Primary test: Nadeau-Bengio corrected resampled t-test, Holm-adjusted per family (alpha 0.05).
Tables: results/cv_summary.csv, cv_significance_versions.csv, cv_significance_models.csv.
Mean F1 % over folds (SD 0.12-0.43):
| Model | original | v1 | v2 | v2 - original (pts) |
|---|---|---|---|---|
| Linear SVM | 99.50 | 98.97 | 98.95 | -0.553 |
| Logistic Regression | 99.02 | 98.55 | 98.49 | -0.525 |
| Naive Bayes | 95.20 | 94.74 | 94.62 | -0.577 |
| Random Forest | 99.71 | 98.30 | 98.13 | -1.576 |
- original -> v1 and original -> v2: significant for all 4 models (Holm p < 2e-5).
- v1 -> v2: not significant for LR, RF, SVM (Holm p 0.109, 0.109, 0.591); significant only for
  NB (-0.116 pts, p 0.0126). The shortcut is the dateline, not the other "reuters" mentions.
  (The uncorrected paired t-test wrongly calls LR and RF v1 -> v2 significant.)
- RF relies on the cue ~3x more than other models: best on original (beats SVM by 0.21, p 0.019),
  3rd on v1/v2. v2 ranking: SVM > LR > RF >> NB, all pairs significant.

Phase-II M3 done (8_style_markers.py, v2, M1 split; k=0 reproduces M1 v2 LR/RF exactly).
Tables: results/style_removal_curve.csv, style_removed_features.csv, title_only.csv.
- Top RF features on v2 are stylistic: said, video, via, image, image via, president donald,
  images, america, like, watch, minister, gop, weekday names, actually.
- Removal curve F1 % (k = 0/10/25/50/100/250/500): LR 98.63/97.89/97.61/97.53/97.23/96.30/95.51,
  RF 98.14/97.12/96.91/96.56/95.86/94.02/93.38. Largest drop in first 10 features, then gradual.
- Title-only F1 %: SVM 94.78, LR 94.22, NB 93.24, RF 93.03. Only 125 of 7,814 test titles also
  occur in training; F1 on unseen titles is <= 0.2 pts lower (not memorisation).
- Interpretation: ISOT classes are separable largely by source style (Reuters wire conventions
  vs fake-site boilerplate/tone), well beyond the "Reuters" token. M4 is the decisive test.
- Marker counts now in results/style_marker_counts.csv (8_style_markers.py part c; run alone with
  `--markers-only`). Raw 44,898 articles, real / fake %: "featured image" in text 0 / 34.8;
  "image via" 0 / 26.7; VIDEO or WATCH (whole word, caps) in title 0 / 29.1; "said" 93.7 / 54.4.
  On the 39,069 deduplicated articles the fake % is higher (45.6, 35.0, 29.8, 55.2): say which.

Phase-II M4 done (9_out_of_distribution.py; M1 models, no retraining).
Tables: results/ood_results.csv (F1 + 95% bootstrap CI, drop vs results.csv), ood_datasets.csv.
Figure: results/figures/ood_f1.png. External set is McIntire fake_or_real_news.csv (not Kaggle UTK):
6,267 articles after dropping 36 empty bodies and 32 duplicates; 0 identical to an ISOT article.
- McIntire F1 % original / v2: LR 49.5/54.4, NB 42.5/43.8, RF 12.6/55.3, SVM 46.2/54.3
  (accuracy 51-64%, drops of 43-87 pts). Models call most real articles fake (21-33% predicted real).
  v2 transfers better than original for every model (RF +42.7 pts): the Reuters cue hurts OOD.
- Hand set (50 real articles vs 50 short fake posts; 31 fake rows are paraphrases, 19 verbatim):
  as collected v2 F1 LR 87.0, NB 73.8, RF 95.2, SVM 88.1, but this is confounded by format
  (451 vs 17 words; "said" in 92% of real, 0% of fake). Length-matched (real cut to headline + first
  sentence, 32 words): v2 LR 78.0, NB 72.9, RF 38.8, SVM 74.2; original RF 0.0 (predicts all fake);
  title-only models 66.7-76.8. Verbatim-fakes subset (n=69) is as high as as-collected (89-99).
  CIs on n=100 are about +-10 pts.
- Conclusion: in-ISOT 94-99.7% F1 does not transfer; performance mostly reflects source style.

Short-view model (formerly "WhyFake model", "app v3"): code in whyfake_app/ (scripts 9 and 11 load it
from there since 2026-11-19; files byte-identical to the aibc copy) (training/train_app_model.py, textprep.py,
models/app_model.pkl + app_vectorizer.pkl). TF-IDF + LR on
ISOT only, trained on full articles + titles + first 2/4 sentences, with its OWN preprocessing
(textprep.preprocess: v2 Reuters removal + boilerplate removal, embedded stop words, no NLTK), so the
byte-identical preprocess_text() rule covers the thesis models, not this one. In-ISOT F1 97.57
(its own split; script 9 reproduces it exactly). File/CSV names app_model.pkl, "app_v3_augmented" kept.
- M4 rows: model_family "short_view_model", model "short-view model" in results/ood_results.csv; figure
  results/figures/ood_shortview_vs_v2lr.png (script 9 re-run 2026-11-19, numbers unchanged).
  F1 % short-view vs v2 LR: McIntire 41.4 vs 54.4 (CIs do not overlap), as collected 77.3 vs 87.0,
  length-matched 75.2 vs 78.0, verbatim fakes 88.5 vs 96.9
  (hand-set CIs overlap). Short-text training makes it call short fake posts real: 23 of 50 fakes
  predicted real (v2 LR 11), 8 of 19 verbatim fakes (v2 LR 0). It is not better OOD than v2 LR.

Phase-II M5 latency done for text input (11_latency.py -> results/latency.csv). 1,000 McIntire
articles (mean 802 words), one at a time, model pipeline only (no Flask/HTTP), this laptop:
v2 LR mean 5.12 ms, p95 11.65 ms; short-view model mean 2.90 ms, p95 5.84 ms (NLTK tokenising is most
of the v2 LR time). Re-runs vary ~10%.
URL input done (12_url_latency.py -> row input="url" in results/latency.csv, per-link times in
results/url_latency_details.csv; 11_ and 12_ each keep the other's rows). The app's own code
(whyfake_app/url_fetch.py + thesis_prep.py) on the 50 real article links of data/ood_links.csv
(Al Jazeera 30, Daily Star 20), one at a time, 2026-11-19 17:48, this laptop and home internet:
50/50 worked; total mean 464 ms, median 405, p95 996, max 2,011 ms; download is almost all of it
(mean 437 ms), extraction 25 ms, preprocessing 1.1 ms, model 0.9 ms. Network times vary between runs
much more than text times: always quote the date with them.

WhyFake app (whyfake_app/, Flask; run from fake_news_detection: `python whyfake_app/app.py` ->
http://localhost:5000; `python whyfake_app/app.py --selftest` checks preprocessing):
- Models: "v2" (default) = models/v2/logistic_regression.pkl + vectorizer.pkl; "original" =
  models/original/... (compare mode only); "short_view" = whyfake_app/models/app_model.pkl (optional).
  The thesis models are loaded from ../models, not copied.
- thesis_prep.py = exact copies of preprocess_text(), DATELINE_RE, REUTERS_RE, raw_original(),
  raw_v2() from scripts 6_/9_. Pasted text -> raw_v2("", text); URL -> raw_v2(title, body).
  --selftest: 2,000 random ISOT articles identical to data/clean_original.csv and clean_v2.csv (passed).
- url_fetch.py: download via trafilatura's SSRF-safe urllib3 pool (private/local IPs refused),
  hard 10 s budget incl. up to 5 redirects, max 5 MB, HTML only; trafilatura.bare_extraction for
  title + text; < 30 words -> "no article text" error. Errors are user-readable (HTTP 422).
- Explanation: TF-IDF value x LR coefficient per word; server returns 10 per side (was 6), "Why this result"
  shows them all as chips (hover = value).
- Compare mode: checkbox "Compare original vs v2" (as in the original interface); /api/predict with compare=true returns original LR and v2 LR results for
  the same input + whether "reuters" occurs. Verdict thresholds: see "Verdicts" below.
- History: browser localStorage only (search, filter All / Likely real / Likely fake / Low confidence / Not
  judged, CSV export incl. url and compare columns; CSV "result" = real/fake/not_judged, "confidence" = level);
  old "veritas_*" keys are migrated to "whyfake_*". The server stores nothing. No SQLite: 2026-11-19
  decision to keep the browser history instead.
- Models page numbers come from results/cv_summary.csv, results/ood_results.csv,
  results/bangla_results.csv and whyfake_app/results/app_model_metrics.csv.
- Bangla (M6): auto-detected (> 30% Bangla letters) -> models/bangla LR; explanation shows top words toward
  real AND toward fake for every model; compare mode is English-only (Bangla shows a note); other languages
  (e.g. Hindi) get a clear "English and Bangla only" message (no verdict).
- Verdicts (since 2026-11-25, all languages; replaces the 2026-11-20 Uncertain band): server returns "verdict"
  = "real" if P(real) >= 0.50 else "fake" (verdict_from() in app.py; the same 0.50 threshold as every thesis
  metric) and "confidence" (confidence_from()): high P >= 0.80 or <= 0.20, medium 0.65-0.80 or 0.20-0.35,
  low 0.35-0.65. Page: "Likely fake · Low confidence (58% fake)". There is NO "uncertain" verdict any more.
  Only exception: model knows < 4 words -> verdict "not_enough_text", confidence null ("Not enough text to
  judge"). Old browser-history entries with v "unsure" are converted with the 0.50 rule from their stored
  real_conf (old entries do not record known words). History v = real / fake / none, c = confidence.
- Writing-style cues = the old "warning-sign check" (demo() in templates/index.html, inherited from the aibc
  hackathon app; hand-written word lists, never evaluated). TIPS ONLY: highlights, claim tags and signal pills,
  radar chart, labelled as hand-written rules, shown openly; they NEVER change the verdict; no server -> no
  verdict. Reason: app verdicts must be traceable to the thesis model.
- Link gate (2026-11-25), in app.py predict(): 1 url_fetch.validate_link() (http/https, valid host labels,
  2+ letter TLD; IP literals pass the format step) -> 422 stage "format". 2 source check BEFORE download:
  known -> continue; lookalike / satire -> HTTP 200 {"gate": {"level": "danger", ...}} (red: "This link
  imitates X. It is not X's official website." / satire: "...a known satire or fake-news site...") with a
  small "Analyze the text anyway" link; unknown -> {"gate": {"level": "warning"}} (amber: "This site is not in
  our list of recognised news portals.") with an "Analyze anyway" button. "Anyway" re-sends "force": true.
  A redirect to another non-known host is gated the same way (after_redirect). 3 after download:
  url_fetch.not_article_reason(): headline AND >= 120 words of body; if og:type ("pagetype") is present and
  not article/news AND there is no date -> not an article -> 422 stage "not_article" ("This page doesn't look
  like a news article: ..."). fetch_article() itself still only rejects < 30 words (scripts 12/14 unchanged).
  The gate stops or allows analysis; it never changes the model's verdict.
- Source check (M7): whyfake_app/source_check.py + trusted_sources.json (since 2026-11-25: 99 entries = 97
  outlet names, ~100 outlets: major international + Bangladesh national dailies, portals, TV, BSS, UNB; real
  domains only; BBC Bangla bbc.com/bengali, DW Bangla dw.com/bn; ABC News abcnews.go.com has
  "lookalike_check": false because go.com is shared; 7 satire/fake sites). Tricks: non_latin, subdomain,
  other_tld, char_swap, extra_words, edit_distance (2 edits for names of 8+ letters, 1 for 6-7, none for
  <= 5: changed 2026-11-25). Server field "source_check" (also on 422 errors; "redirected_to").
- Interface (decision 2026-11-25): the ORIGINAL page is kept (branch old-ui-with-fixes, merged into main):
  hero banner, clock, XP/levels, radar, side menu (bottom bar on phones) with separate
  Analyze, Dashboard, Claims, History, Models, Learn, System pages; compare, writing-style cues, source check
  and word explanation shown openly; Google Fonts link kept (Bricolage Grotesque / Hind Siliguri, offline
  fallbacks). Changed only: verdict text (stamp LIKELY REAL / LIKELY FAKE / NOT JUDGED + line "Likely fake ·
  Low confidence (58% fake)"), Uncertain removed from verdict, history filter, Dashboard (4th tile = Low
  confidence; chart grey = not judged) and Models page (50% rule + confidence table + link steps); link gate
  box #gate (.lgate: amber --un / red --no) under the link field with "Analyze anyway"; System page row
  "Source check list"; phone CSS in @media(max-width:600px) only (model list full row, which removed the
  492 px sideways scroll at 375 px; buttons/chips/tabs >= 44 px tall). Desktop CSS unchanged.
  Logo, tip of the day and hero emoji were already hidden on phones in the original design (still are).
  Quiz stays removed. The "Clean Newsroom" redesign (one column, "More details", About page) is kept ONLY on
  branch app-verdict-linkgate-redesign (commit 1b37957); do not use it for screenshots.
- Themes and branding (2026-11-25, at the team's request; nothing else changed): ONLY 2 themes, data-t="light" /
  "dark" (the 5 themes day/midnight/ocean/sunset/neon and their CSS/JS are deleted). One sun/moon toggle #thm
  (>= 44 px, label Light/Dark, Bangla লাইট/ডার্ক) where the 5 dots were. Theme is set by a small script in <head>
  (themeOf()): saved choice "whyfake_theme", else prefers-color-scheme; saved only on a click. Old saved values
  converted: day/ocean/sunset -> light, midnight/neon -> dark, anything else removed. Background: faded
  newspaper collage fixed behind the page (body::before), local SVGs whyfake_app/static/bg/news-{light,dark}[-phone].svg
  drawn by whyfake_app/make_background.py (random_state 42; INVENTED generic headlines, no paper names/logos;
  system serif fonts; phones: 4 sheets, little print, opacity .75). Light = cream paper #ece3cf, cards #fffcf4,
  ink #2a2118; Dark = blue-grey paper #1b2431, navy cards #131c2e, text #e9eef6. No older "Slate/Classic/Vintage/
  Coffee" themes exist in git history, _archive or ../aibc_fake_news_detection (searched 2026-11-25), so the
  background and palettes were made new in that spirit. Wordmark "WhyFake?" (.wm, red .q = --brand, the same
  colour as the Check news button: light #c0262d with white text, dark #ff5f5f with navy text) in the side menu,
  on the System page and in the tab title ("WhyFake? – ..."); favicon = red "?" (data URI). Hero = --h1/--h2
  gradient; stat tiles darkened for white text >= 4.5:1. Google Fonts link unchanged (fallbacks offline).
- Bangla interface (2026-11-24): the "বাংলা" button now translates the WHOLE page, not just the menu. Static
  text: `data-bn` / `data-bn-ph` attributes in index.html; JS text: T()/F() with the BNS dictionary; server
  messages (errors, notice, compare note) translated client-side by regex table SRV/trS(); Source check label
  and reason rebuilt in Bangla by srcT() from status/outlet/trick/registered_domain. Server and models
  unchanged. Switching language redraws the current result and page. Example texts stay English.
- Every Bangla result shows the notice "Bangla model is trained on news from 2018-2020; results on recent
  news may be less reliable." (server field "notice"; under the verdict).
- Smoke test 2026-11-19 (3 texts + 1 Al Jazeera URL, compare on): all HTTP 200; error cases
  (bad link, 127.0.0.1, 404, too short) give clear messages. Page JS parses; not yet clicked
  through in a browser.

Phase-II M6 done (13_bangla.py; time-boxed: must work by Sun 2026-11-22 or be dropped). Bangla fake news,
BanFakeNews-2.0 (cite: H. Majumdar Shibu, "BanFakeNews-2.0," Mendeley Data, V1, 2024, doi: 10.17632/kjh887ct4j.1).
Tables: results/bangla_dataset_summary.csv, bangla_results.csv, bangla_top_features.csv; figures
results/figures/bangla_cm_logistic_regression.png, bangla_f1_comparison.png; latency row "Bangla Logistic Regression".
- Data: 61,581 rows (48,678 real / 12,903 fake). 1,911 distinct texts occur with BOTH labels -> all their copies
  dropped (61,581 -> 57,750); then exact duplicates (-> 56,046: 46,579 real / 9,467 fake, 16.9% fake).
  No source/category column, so no unseen-category test; the audit removes cue words instead.
- Preprocessing: NFC, lowercase, URLs, punctuation, English + Bangla digits removed, NLTK Bengali stop words (398),
  1-char tokens dropped; headline + " " + content. TF-IDF as English BUT token_pattern \S+ (sklearn's default
  \w\w+ cuts Bangla words at vowel signs; a buggy first run with it gave
  LR macro-F1 82.9 vs 85.9: dev note only, not in a CSV, do not cite). class_weight balanced
  for LR, SVM, RF (NB has none).
- 5-fold CV, mean +- SD %: macro-F1 LR 86.17+-0.47, NB 84.11+-0.33, RF 87.89+-0.43, SVM 85.23+-0.33;
  F1 fake LR 77.28, NB 73.11, RF 79.63, SVM 75.90 (SD 0.5-0.7); F1 real 94.6-96.1; accuracy 91.1-93.5.
  Fake class is the weak side. LR 80/20: 81.1% of fake and 93.9% of real articles correct.
- Shortcut audit: 16 of the top-30 "fake" and 22 of the top-30 "real" LR features flagged. Real side: outlet
  names and sign-offs (ইত্তেফাক, ঢাকাটাইমস, বিডি প্রতিদিন, আরটিএনএন, রাইজিংবিডি, "বাংলাদেশ সময় ... ঘণ্টা", editor
  initials এমএস/পিআর/জেআইএম) and dates (অক্টোবর = top real feature, weekdays). Fake side: satire site মতিকণ্ঠ
  (byline মতিবেদক, formula "আবেগঘন কণ্ঠে"), fact-check page HTML ("card"), "ভুয়ো" (articles ABOUT fake news),
  করোনা (fake items are newer than the 2018 real ones). The fake class mixes satire, fact-check write-ups,
  West Bengal news and COVID-era rumours.
- Cue removal, 80/20 macro-F1 all words -> source/boilerplate/label cues removed -> also dates/COVID removed:
  LR 85.94 -> 84.49 -> 83.73, NB 83.72 -> 82.56 -> 82.30, RF 87.74 -> 85.87 -> 85.08, SVM 85.20 -> 83.14 -> 82.06
  (LR F1 fake 76.90 -> 74.63 -> 73.36). Drop 1.6-3.1 pts: shortcuts are real but most of the score survives the
  listed cues (other, unlisted cues may remain). Only the top-30 cues + all months/weekdays were removed.
- App: Bangla LR is used automatically when > 30% of letters are U+0980-U+09FF (bangla_prep.py = exact copy of
  the preprocessing; --selftest 2,000/2,000 identical). Bangla latency (text, model pipeline, 1,000 raw articles,
  mean 277 words): mean 0.94 ms, p95 1.98 ms (no NLTK tokenizer, so faster than English).
- App test 2026-11-20: Daily Star Bangla URL 85.3% real, Prothom Alo URL 78.6% real (both real news, correct);
  two short Bangla texts written by us (a central-bank news item and a lemon-water cancer rumour) both ~52% real
  -> "Unsure": the model does not catch an invented rumour, and "প্রতিদিন" (also part of "বিডি প্রতিদিন") pushed the
  rumour toward real. Dates (অক্টোবর, মঙ্গলবার) appear in URL explanations: the period cue is visible to users.
- Recent-news check (14_bangla_recent_check.py -> results/bangla_recent_check.csv, bangla_recent_summary.csv;
  items in data/bangla_recent_items.csv). n = 20, INDICATIVE ONLY. 10 real 2025-26 articles (Prothom Alo 4,
  BBC Bangla 3, Daily Star Bangla 3; fetched with whyfake_app/url_fetch.py, headline + body) and 10 Rumor
  Scanner claims rated "False" (2025-26, ten topics; only the claim's own quoted wording, no verdict words;
  script asserts this). Preprocessing imported from 13_bangla.py itself.
  Real predicted real 70% (7/10), fake predicted fake 60% (6/10), accuracy 65.0, macro-F1 64.9 (in-dataset
  macro-F1 86.2): a large drop. 3 real items predicted fake (P(real) 0.45 Gopalganj bus, 0.49 Bell's palsy
  health, 0.40 Jamaat programme); 2 of the 3 have time words in their top-3 (বৃহস্পতিবার; ডিসেম্বর + নভেম্বর)
  -> the time shortcut does push some recent real news toward fake. Two of the three are 0.45-0.49 (app
  shows "Unsure"); only the Jamaat article would be "Likely fake". Outlet cue: "বিবিসি" is a top-3 "real"
  word in all 3 BBC articles; removing the outlet names lowers their P(real) slightly but changes no
  prediction. 4 fake claims predicted real (Indian hospital, French police, internet shutdown, Neymar).
  Length confound as in English: real articles mean 849.7 words, fake claims 15.0.
  App decision (rule: notice only if > 3 of 10 real predicted fake): 3 -> no notice at first (borderline);
  2026-11-20 the team decided to add it anyway (see WhyFake app section).
  Re-run 2026-11-25 with the new app rule (P(real) and predictions unchanged): app_verdict = prediction
  (>= 0.50), new column app_confidence. Real items: 6 high (6 correct), 1 medium (1 correct), 3 low (0 correct:
  the 3 misses, P 0.45 / 0.49 / 0.40). Fake items: 2 high (0 correct: French police 0.86, internet shutdown
  0.83 predicted real), 5 medium (4 correct; Indian hospital 0.70 wrong), 3 low (2 correct; Neymar 0.59 wrong).
  Overall correct: high 6/8, medium 5/6, low 2/6. (Old 3-way numbers with "uncertain" are retired.)
- whyfake_app/url_fetch.py now also returns the page's publication date ("date"), used by script 14.

Phase-II M7 done (15_source_check.py -> results/source_check_results.csv, source_check_items.csv).
Link strings only, nothing downloaded. Re-run 2026-11-25 with the ~100-outlet list and the 6+-letter
edit-distance rule (first run 2026-11-24 had 46 entries: 29/30 unlisted correct, cbsnews.com false alarm).
A: 30 real outlet links (18 article links from data/ood_links.csv + bangla_recent_items.csv, 12 section/home
links): 30/30 "Known outlet", right name. A2 (new): the 28 first-run set-C links that are now listed (incl.
cbsnews.com): 28/28 Known outlet, right name. B: 30 lookalikes (6 tricks x 5, random_state 42, re-drawn from
the new list): 30/30 flagged with the right outlet. C: 30 real UNLISTED sites (2 from the first run +
28 never used before; 20 English, 10 Bangla): 28/30 "Unknown source", 2 false alarms (6.7%): news24.com and
mtnews24.com -> "Lookalike of bdnews24.com" by edit distance (bdnews24 has 8 letters -> 2 edits allowed;
"news24" is generic). NOT tuned away after seeing the test set; a fix (ignore generic parts like news/24/bd in
edit distance) would need a fresh test set. Note: cbsnews.com is now correct because it is LISTED; unlisted, it
would still be 1 edit from tbsnews (7 letters) under the 6+ rule.
Limitation: we generated the lookalikes with the same tricks the checker looks for, so 100% shows each
rule works, not robustness to unseen tricks.

Phase-II M8 done (16_calibration.py -> results/calibration_results.csv, calibration_bins.csv,
calibration_selective.csv, calibration_decision.csv; figure results/figures/calibration_reliability.png).
CalibratedClassifierCV(sigmoid, cv=5, ensemble=False) on the training split only; the refitted LR is
identical to the saved model (checked), so only the probability scale changes. ECE (10 bins) before -> after:
English ISOT test 0.043 -> 0.003, McIntire 0.201 -> 0.296, hand as collected 0.130 -> 0.073, length-matched
0.102 -> 0.127, verbatim fakes 0.116 -> 0.062; Bangla holdout 0.120 -> 0.012, Bangla recent (n=20)
0.197 -> 0.332. Macro-F1 McIntire 62.01 -> 60.38, verbatim 94.80 -> 93.15, Bangla recent 64.91 -> 60.11.
Rule 1 (ECE lower on McIntire and all 3 hand sets, macro-F1 <= 1 pt lower; Bangla analogue on holdout +
recent): NOT met for either language -> app keeps the UNCALIBRATED models. Meaning: calibration fitted on
in-dataset data makes the model more confident, which helps in-dataset and hurts on other sources.
Rule 2 (band): McIntire Fake precision with the uncalibrated v2 LR: 0.40-0.60 62.50% (coverage 86.66%),
0.35-0.65 63.97% (+1.47), 0.30-0.70 65.25% (+2.75): none gains 5 pts -> keep 0.40-0.60.

Phase-II M9 done (17_multisource.py -> results/multisource_results.csv, multisource_top_features.csv,
multisource_decision.csv; figure results/figures/multisource_macro_f1.png; model models/v3/).
v3 = v2 recipe on ISOT-v2 train (31,255) + 80% McIntire (5,013). Macro-F1 % v2 -> v3 (95% CI in CSV):
ISOT test 98.49 -> 98.02, McIntire test (n=1,254) 61.08 -> 85.62, hand as collected 85.91 -> 90.00,
length-matched 78.00 -> 74.42, verbatim fakes 94.80 -> 91.55 (hand CIs overlap widely).
Rule (beat v2 on McIntire-test AND length-matched, <= 2 pts loss on ISOT): length-matched fails ->
app KEEPS v2. McIntire-test is in-distribution for v3, so its gain is expected and not evidence of
generalisation. Audit: 23 of top-30 "real" and 15 of top-30 "fake" v3 features flagged (said, weekdays,
"president donald", contractions such as thats/dont typical of McIntire real, possessives trumps/clintons;
via, image, video, watch, "century wire" (ISOT fake site), october/november (McIntire fake period), breaking).
Adding a second source mostly adds that source's style cues.

App test 2026-11-24 (after M7-M9, server + headless Edge): 3 English texts, 2 Bangla texts, 2 real URLs (Al
Jazeera 98.0% real, Prothom Alo 86.4% real, both "Known outlet"), 2 lookalike strings on the reserved .invalid
ending (download fails with a clear message, source check "Lookalike of Prothom Alo" (subdomain) / "Lookalike
of BBC" (extra_words) still shown), compare mode: all as expected; --selftest PASSED. Note: the Bangla rumour
test text (lemon water cures cancer) got P(real) 59.9% (then "Uncertain"; since 2026-11-25 "Likely real ·
Low confidence").
These changes were made 2026-11-24, after the 2026-11-23 code freeze, at the team's request.
The 2026-11-25 changes (verdict rule, link gate, outlet list, redesign) are also post-freeze, at the team's
request. Models unchanged (no retraining).

## Remaining work (in order)
1. (M4 done, see Status.) Open item: one fake hand-collected row (Northeast News, "headline only")
   still lacks its article body from archive.is; fill it in data/ood_links.csv and re-run 10_ then 9_.
2. (M5 done for text and URL input, see Status.)
3. Web app (Nakib): automated tests cover check text/URL, link gate, compare, history search/filter, Bangla
   UI, every old page/panel + layout at 375/1280 px (tests/test_app.py). Still for a PERSON: click through once in a normal browser
   and on a real phone (dark mode, CSV export download, Print/PDF) and read the Bangla wording (written by
   Claude, not yet checked by a native speaker). Decide on the 2 M7 false alarms (news24.com, mtnews24.com). Old apps are archived in _archive/ (delete later if wanted).
4. Optional only if ahead: Google Fact Check Tools API lookup; public deployment.
5. Thesis book: add M7-M9 (numbers only from the CSVs; results/SUMMARY.md lists them with figure captions).
6. GitHub: create the repository and push (steps in the 2026-11-24 session; set git user.name/email first).
