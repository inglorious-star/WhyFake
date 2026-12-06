# Real-Time Fake News Detection System Using NLP and Machine Learning

Final Year Design Project (FYDP Phase-II), Dept. of CSE, Daffodil International University.
The web app is **WhyFake** (`whyfake_app/`, see its own README), live at **https://whyfake.onrender.com**.

**Research question:** how well do classical ML models with TF-IDF features detect fake news, and how much
of their score comes from real content versus dataset-specific style (e.g. the Reuters byline in ISOT)?

## Use it online

**Live app: https://whyfake.onrender.com**: nothing to install. Paste an English or Bangla headline or
article, or switch to **Article URL** and paste a link, then press **Check news**.

- It runs on Render's free plan, which sleeps after about 15 minutes without visitors. The first visit after a
  pause takes up to a minute to load; after that it is fast.
- Server status (JSON): https://whyfake.onrender.com/api/health. `"status": "ok"` means the models are loaded.
- The API takes the same input as the page: `POST https://whyfake.onrender.com/api/predict` with JSON
  `{"text": "..."}` or `{"url": "https://..."}`.
- Texts are checked in memory and not stored; the check history stays only in your own browser.

## How the online version is deployed

The live app is a free web service on [Render](https://render.com), built from this repository with the
`render.yaml` Blueprint:

| Setting | Value |
|---|---|
| Python | 3.14 (from `.python-version`) |
| Build | `pip install -r requirements.txt gunicorn==23.0.0`, then the NLTK word lists are downloaded into `whyfake_app/nltk_data` |
| Start | `gunicorn --chdir whyfake_app app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120` |
| Health check | `/api/health` |
| Updates | every push to `main` re-deploys automatically (about 3-5 minutes) |

To run your own copy: on Render choose **New > Blueprint**, pick your fork of this repository and click
**Deploy Blueprint**. The models in `models/` and `whyfake_app/models/` are in the repository; `data/` is not
needed to serve the app.

## Run it on your own computer (optional)

Only needed for development or to re-run the experiments. Tested on Windows 11 with Python 3.14.7 (plain
`python`, no virtual environment). No GPU needed.

1. **Install the packages** (once), from the repository folder:

   ```powershell
   python -m pip install -r requirements.txt
   ```

   The NLTK word lists (stopwords, punkt) are downloaded automatically the first time the app starts.

2. **Start WhyFake.** Either double-click `run_whyfake.bat` (it starts the server and opens
   http://localhost:5000 when the models are loaded; keep its window open, close it to stop), or:

   ```powershell
   python whyfake_app/app.py
   ```

   and open http://localhost:5000. The app needs `models/v2/`, `models/original/`, `models/bangla/` and
   `whyfake_app/models/`; it never needs `data/`.

3. **Check it** (optional):

   ```powershell
   python tests/test_app.py
   ```

   runs the app tests (English, Bangla, links and the link warnings, the model comparison on the Models tab,
   history, confidence levels, layout at phone and laptop width, errors; see the top of the file).
   `python whyfake_app/app.py --selftest` checks that the app cleans text exactly like the training scripts
   (needs `data/`, which is not in the repository).

To re-run the experiments, see "Reproduce the results" below.

## Reproduce the results

Run the scripts **from the `scripts/` folder, in this order** (later scripts read what earlier ones write).
Everything uses `random_state=42`, so re-runs give the same numbers, except the timing results (M5),
which depend on the computer and, for links, on the internet connection.
Times are for the development laptop (no GPU); the ones marked ~ are rough estimates, not measured.

```powershell
cd scripts
```

| # | Script (exp.) | Needs (besides earlier outputs) | Writes | Time |
|---|---|---|---|---|
| 1 | `6_full_evaluation.py` (M1) | `data/True.csv`, `data/Fake.csv` | `data/clean_original.csv`, `clean_v1.csv`, `clean_v2.csv` (cache); `results/results.csv`, `dataset_summary.csv`, `ablation_f1.csv`; figures `cm_*.png`, `roc_*.png`; `models/original|v1|v2/` | ~15-25 min first run (preprocessing is cached afterwards) |
| 2 | `7_cross_validation.py` (M2) | the three `data/clean_*.csv` | `results/cv_fold_scores.csv`, `cv_summary.csv`, `cv_significance_versions.csv`, `cv_significance_models.csv`; `cv_f1_by_version.png` | 30-45 min |
| 3 | `8_style_markers.py` (M3) | `data/clean_v2.csv`, raw ISOT, `results/results.csv` | `results/style_removal_curve.csv`, `style_removed_features.csv`, `title_only.csv`, `style_marker_counts.csv`; `style_removal_curve.png`, `title_only_f1.png` | 10-15 min |
| 4 | `10_fetch_ood_articles.py` (M4 data) | `data/ood_links.csv`; internet (texts are cached in `data/ood_fetch_cache.csv`) | `data/ood_handcollected.csv` | ~1-2 min (seconds with cache) |
| 5 | `9_out_of_distribution.py` (M4) | `data/fake_or_real_news.csv`, `data/ood_handcollected.csv`, `models/original|v2/`, `whyfake_app/models/`, `results/title_only.csv` | `results/ood_results.csv`, `ood_datasets.csv`; `ood_f1.png`, `ood_shortview_vs_v2lr.png` | 2-3 min |
| 6 | `11_latency.py` (M5, text) | `data/fake_or_real_news.csv`, v2 and short-view models | `results/latency.csv` (text rows; other rows kept) | under 1 min |
| 7 | `12_url_latency.py` (M5, links) | `data/ood_links.csv`; **internet** | `results/latency.csv` (url row), `url_latency_details.csv` | ~2 min |
| 8 | `13_bangla.py` (M6) | `data/banfakenews2/All60Kdataset.csv` (or cache `data/clean_bangla.csv`) | `data/clean_bangla.csv`; `results/bangla_dataset_summary.csv`, `bangla_results.csv`, `bangla_top_features.csv`, Bangla row of `latency.csv`; `bangla_cm_logistic_regression.png`, `bangla_f1_comparison.png`; `models/bangla/` | 15-25 min |
| 9 | `14_bangla_recent_check.py` (M6) | `data/bangla_recent_items.csv`, `models/bangla/`; internet the first time (cache `data/bangla_recent_fetched.csv`) | `results/bangla_recent_check.csv`, `bangla_recent_summary.csv` | ~1 min (seconds with cache) |
| 10 | `15_source_check.py` (M7) | `whyfake_app/trusted_sources.json`, `data/ood_links.csv`, `data/bangla_recent_items.csv` (link text only) | `results/source_check_items.csv`, `source_check_results.csv` | a few seconds |
| 11 | `16_calibration.py` (M8) | clean caches, McIntire, hand set, Bangla data, `models/v2/`, `models/bangla/` | `results/calibration_results.csv`, `calibration_bins.csv`, `calibration_selective.csv`, `calibration_decision.csv`; `calibration_reliability.png`; `models/calibrated/` | 5-8 min |
| 12 | `17_multisource.py` (M9) | clean caches, McIntire, hand set, `models/v2/` | `results/multisource_results.csv`, `multisource_top_features.csv`, `multisource_decision.csv`; `multisource_macro_f1.png`; `models/v3/` | 3-5 min |

All tables go to `results/`, all figures to `results/figures/` (200 dpi). A summary of every experiment,
its key numbers and decision is in [results/SUMMARY.md](results/SUMMARY.md).

Notes
- Total: roughly 2-2.5 hours for a full re-run, most of it M1, M2, M3 and M6.
- `6_full_evaluation.py` and `13_bangla.py` **re-write the models the app uses** (`models/v2/`,
  `models/original/`, `models/bangla/`). With the same data and `random_state=42` they come out the same;
  run `python whyfake_app/app.py --selftest` and `python tests/test_app.py` afterwards to confirm.
- The short-view model (`whyfake_app/models/app_model.pkl`) is trained by
  `whyfake_app/training/train_app_model.py`; it is only needed for M4 and M5, not for 6-8 or 13-17.
- Scripts `1_` to `5c_` are Phase-I and are not needed for the Phase-II results.
- `data/` is not in the git repository (size and licences). Download ISOT (`True.csv`, `Fake.csv`),
  McIntire `fake_or_real_news.csv` and BanFakeNews-2.0 into `data/` as listed under "Data" below; the
  hand-collected files (`ood_links.csv`, `ood_handcollected.csv`, `bangla_recent_items.csv`) come from the team.

## Experiments (scripts and result tables)

Every number in the thesis comes from a CSV in `results/`; figures are in `results/figures/`.

| Exp. | Script | What it asks | Main tables |
|---|---|---|---|
| M1 | `6_full_evaluation.py` | 4 models x 3 ISOT versions (original, dateline removed, every "Reuters" removed) | `results.csv` |
| M2 | `7_cross_validation.py` | 10-fold CV + corrected t-tests | `cv_summary.csv`, `cv_significance_*.csv` |
| M3 | `8_style_markers.py` | Which style words remain after "Reuters" is gone | `style_removal_curve.csv`, `title_only.csv` |
| M4 | `9_out_of_distribution.py` | Do ISOT models work on other news? | `ood_results.csv` |
| M5 | `11_latency.py`, `12_url_latency.py` | How fast is a check (text, link) | `latency.csv` |
| M6 | `13_bangla.py`, `14_bangla_recent_check.py` | Bangla fake news (BanFakeNews-2.0) | `bangla_*.csv` |
| M7 | `15_source_check.py` | Can WhyFake spot lookalike news domains? | `source_check_results.csv` |
| M8 | `16_calibration.py` | Are the probabilities trustworthy? Is 0.40-0.60 a good Uncertain band? (band retired 2026-11-25) | `calibration_*.csv` |
| M9 | `17_multisource.py` | Does training on two sources (ISOT + McIntire) generalise better? | `multisource_*.csv` |

## M7-M9 in simple words (2026-11-24)

**M7 Source check.** The text model cannot see *who* published a story, so WhyFake now also checks the
link's web address against a list of real outlets (46 entries at first, about 100 since 2026-11-25; English and
Bangla) and 7 satire/fake sites (`whyfake_app/trusted_sources.json`). It answers *Known outlet*, *Lookalike of X* (tricks such as
`prothomalo.com.fake-site.net`, `pr0thomalo.com`, `prothomalo-news.com`, a different ending, Cyrillic letters),
*Known satire/fake source* or *Unknown source*. Tested on link strings only (no fake site was created or
visited). Latest run (2026-11-25, ~100 outlets): all 30 real outlet links and all 28 newly listed links
recognised, all 30 generated lookalikes caught, and 2 false alarms on 30 real sites that are not on the list
(`news24.com` and `mtnews24.com` look like `bdnews24.com`, because "news24" is a common name). The first run
(46 outlets) had 1 false alarm (`cbsnews.com`, one letter from `tbsnews.net`; CBS News is now on the list).
We generated the lookalikes ourselves, so this shows that each rule works, not that it would catch every
trick. Since 2026-11-25 the check runs before the download and can stop it (see below); it never changes the
model's verdict.

**M8 Calibration.** Calibration (Platt/sigmoid scaling, fitted on training data only) makes the
probabilities almost perfect *inside* each dataset, but on news from other sources (McIntire) it makes
them worse: the model becomes more sure of itself exactly where it is often wrong. By the rule we set in
advance, the app keeps the uncalibrated models. Widening the Uncertain band to 0.35-0.65 or 0.30-0.70 raised
the precision of "Likely fake" on McIntire by less than 3 points, short of the 5 points the rule asks for,
so the band stayed 0.40-0.60. (On 2026-11-25 the team removed the Uncertain band altogether; see below.)

**M9 Multi-source model ("v3").** Adding 80% of McIntire to the training data lifts McIntire-test results a
lot, as expected, because that is now the same collection it learned from. But on our own 2025-26
hand-collected set (length-matched), the fair test, v3 is *worse* than v2, so by the rule the app keeps v2.
Its top words show why: it learned McIntire's style (contractions, election-month names) on top of ISOT's
(said, weekdays, "image via").

Overall: in-dataset scores are very high, but the models largely learn source style; WhyFake's verdict is
a signal, and the source check and the "search trusted news" button help users verify it.

## App changes of 2026-11-25 in simple words

**One clear verdict.** WhyFake now always says *Likely real* (the model's probability of "real" is 50% or
more) or *Likely fake* (below 50%), the same 50% line that every number in the thesis uses. Next to it, a
confidence level says how far the probability is from 50%: High (80% or more, or 20% or less), Medium
(65-80% or 20-35%), Low (35-65%), e.g. "Likely fake · Low confidence (58% fake)". The old "Uncertain" answer
is gone. If the model knows only 2-3 words of the text (a short headline), it still gives a verdict, always with
Low confidence and marked "short text" (since 2026-11-27; before, it refused below 4 known words). The only
time there is no verdict is when it knows fewer than 2 words ("Not enough text to judge"). The models did not change. On the 20 recent Bangla items (`14_bangla_recent_check.py`)
High-confidence answers were right 6 of 8 times, Medium 5 of 6, Low 2 of 6.

**Links are checked first.** Before WhyFake downloads a link it checks (1) that it is a real web address and
(2) who it is from: a known outlet goes on; a copy of a real outlet's address or a known satire/fake site gets
a red warning; a site that is not on the list gets an amber warning. In both cases the user can still choose
"Analyze anyway". After downloading, (3) the page must look like a news article (a headline and at least 120
words). The outlet list grew to about 100 real outlets, and near-misspellings are only checked for outlet
names of 6 or more letters.

**Same interface as before.** The app keeps its original interface: the banner, clock, XP levels, the
writing-style radar, and the separate Analyze, Dashboard, Claims, History, Models, Learn and System pages,
with compare mode, source check and the word explanation shown openly. Only the verdict text, the link
warnings and the phone layout changed (at 375 px wide: no sideways scrolling, buttons at least 44 px tall).
A redesigned "Clean Newsroom" page was tried on 2026-11-25 and dropped; it is kept only on the git branch
`app-verdict-linkgate-redesign`.

## Data

- ISOT (`data/True.csv`, `data/Fake.csv`), McIntire *Fake or Real News* (`data/fake_or_real_news.csv`),
  our hand-collected 2025-26 set (`data/ood_handcollected.csv`, `data/ood_links.csv`).
- BanFakeNews-2.0: H. Majumdar Shibu, "BanFakeNews-2.0," Mendeley Data, V1, 2024, doi: 10.17632/kjh887ct4j.1.
