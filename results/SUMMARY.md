# WhyFake / FYDP Phase-II: results summary

Every number below is copied from the CSV named next to it (in `results/`); when the thesis cites a
number, cite the CSV, not this page. F1 is for the **real** class (label 1) unless it says macro-F1.
English data: ISOT (21,417 real Reuters articles, 23,481 fake; 39,069 after removing empty texts and
duplicates). Versions: **original** (as downloaded), **v1** (opening "CITY (Reuters) -" dateline removed),
**v2** (v1 + every "reuters" removed). Models: Logistic Regression (LR), Naive Bayes (NB), Random Forest
(RF), Linear SVM; TF-IDF 5,000 features, 1-2 grams; `random_state=42`. Written 2026-11-24.

**Research question.** How well do classical ML models with TF-IDF features detect fake news, and how much
of that performance is content-based versus dataset-specific style (e.g. the Reuters attribution in ISOT)?

**Overall answer.** Inside ISOT the models score 94-99.7% F1, but most of that comes from source style:
removing the Reuters dateline costs little in-dataset, yet on news from other sources F1 falls to 13-55%.
WhyFake therefore uses the v2 LR (the model that transfers best) and presents its verdict as a signal.

---

## M1  Full evaluation: 4 models x 3 versions
- **Question:** how much does performance change when the Reuters cue is removed?
- **Script:** `scripts/6_full_evaluation.py` (80/20 stratified split)
- **Tables:** `results.csv`, `dataset_summary.csv`, `ablation_f1.csv`
- **Figures:** `cm_<version>_<model>.png` (12), `roc_original.png`, `roc_v1.png`, `roc_v2.png`
- **Key numbers (F1 %, original / v1 / v2):** Linear SVM 99.56 / 98.98 / 98.93; LR 99.01 / 98.64 / 98.63;
  NB 95.16 / 94.55 / 94.43; RF 99.72 / 98.29 / 98.14.
- **Decision:** keep all three versions for the later experiments; the drop is small in-dataset, so the
  question of what the models learn needs M2-M4.

## M2  10-fold cross-validation with corrected significance tests
- **Question:** are the version differences and the model ranking statistically real?
- **Script:** `scripts/7_cross_validation.py` (same folds for every version and model; Nadeau-Bengio
  corrected resampled t-test, Holm-adjusted per family, alpha 0.05)
- **Tables:** `cv_fold_scores.csv`, `cv_summary.csv`, `cv_significance_versions.csv`, `cv_significance_models.csv`
- **Figure:** `cv_f1_by_version.png`
- **Key numbers (mean F1 %, original / v1 / v2; SD 0.12-0.43):** SVM 99.50 / 98.97 / 98.95;
  LR 99.02 / 98.55 / 98.49; NB 95.20 / 94.74 / 94.62; RF 99.71 / 98.30 / 98.13.
  v2 - original: SVM -0.553, LR -0.525, NB -0.577, RF -1.576 points.
  original -> v1 and original -> v2 significant for all 4 models (Holm p < 2e-5);
  v1 -> v2 not significant for LR, RF, SVM (Holm p 0.109, 0.109, 0.591), significant only for NB (-0.116, p 0.0126).
- **Decision:** the shortcut is the dateline, not the other "reuters" mentions. RF relies on it most
  (best on original, 3rd on v1/v2). v2 ranking: SVM > LR > RF >> NB, all pairs significant.

## M3  What style remains after "Reuters" is gone
- **Question:** are the v2 classes separable by content, or by other style markers?
- **Script:** `scripts/8_style_markers.py` (v2, M1 split; k = 0 reproduces M1 exactly)
- **Tables:** `style_removal_curve.csv`, `style_removed_features.csv`, `title_only.csv`, `style_marker_counts.csv`
- **Figures:** `style_removal_curve.png`, `title_only_f1.png`
- **Key numbers:** top v2 RF features are stylistic (said, video, via, image, "image via", "president donald", ...).
  Removing the top k features (k = 0/10/25/50/100/250/500), F1 %: LR 98.63/97.89/97.61/97.53/97.23/96.30/95.51,
  RF 98.14/97.12/96.91/96.56/95.86/94.02/93.38. Title-only F1 %: SVM 94.78, LR 94.22, NB 93.24, RF 93.03
  (only 125 of 7,814 test titles also occur in training; unseen-title F1 at most 0.2 points lower).
  Markers (raw 44,898 articles, real / fake %): "featured image" 0 / 34.8, "image via" 0 / 26.7,
  VIDEO or WATCH in title 0 / 29.1, "said" 93.7 / 54.4.
- **Decision:** ISOT is separable largely by source style (wire conventions vs fake-site boilerplate);
  M4 is the decisive test.

## M4  Out-of-distribution test (no retraining)
- **Question:** do ISOT-trained models work on news from other sources?
- **Scripts:** `scripts/10_fetch_ood_articles.py` (builds the hand set), `scripts/9_out_of_distribution.py`
- **Tables:** `ood_results.csv` (F1 + 95% bootstrap CI, drop vs in-dataset), `ood_datasets.csv`
- **Figures:** `ood_f1.png`, `ood_shortview_vs_v2lr.png`
- **Key numbers (F1 %):** McIntire (n = 6,267), original / v2: LR 49.48 / 54.40, NB 42.46 / 43.78,
  RF 12.62 / 55.29, SVM 46.15 / 54.28 (accuracy 51-64%). Hand set (50 real vs 50 short fake posts), v2:
  as collected LR 87.04, NB 73.85, RF 95.15, SVM 88.07; length-matched LR 78.00, NB 72.87, RF 38.81,
  SVM 74.23 (original RF 0.00); verbatim fakes (n = 69) LR 96.91, RF 98.99. Short-view model: McIntire 41.40,
  as collected 77.31, length-matched 75.21, verbatim 88.46. Hand-set CIs are about +-10 points.
- **Decision:** in-ISOT performance does not transfer; v2 transfers better than original for every model,
  so **v2 LR is the app's default**. The short-view model is not better out of distribution (optional in the app).

## M5  Latency
- **Question:** is WhyFake fast enough for real-time use?
- **Scripts:** `scripts/11_latency.py` (text), `scripts/12_url_latency.py` (links)
- **Tables:** `latency.csv`, `url_latency_details.csv`
- **Key numbers (this laptop, model pipeline only):** text, 1,000 McIntire articles (mean 802 words):
  v2 LR mean 5.12 ms (p95 11.65), short-view 2.90 ms (p95 5.84); Bangla LR (mean 277 words) 0.94 ms
  (p95 1.98). Links, 50 real articles, 2026-11-19 17:48: 50/50 worked, mean 464 ms, median 405, p95 996,
  max 2,011 ms, of which download 437 ms on average.
- **Decision:** the model is never the bottleneck; link checks are dominated by the download. Quote the
  date and machine with these numbers.

## M6  Bangla fake news (BanFakeNews-2.0)
- **Question:** does the same pipeline work for Bangla, and does it also rely on shortcuts?
- **Scripts:** `scripts/13_bangla.py`, `scripts/14_bangla_recent_check.py`
- **Tables:** `bangla_dataset_summary.csv`, `bangla_results.csv`, `bangla_top_features.csv`,
  `bangla_recent_check.csv`, `bangla_recent_summary.csv` (+ a row in `latency.csv`)
- **Figures:** `bangla_cm_logistic_regression.png`, `bangla_f1_comparison.png`
- **Key numbers:** 56,046 articles after cleaning (16.9% fake). 5-fold CV macro-F1 %: LR 86.17 +- 0.47,
  NB 84.11 +- 0.33, RF 87.89 +- 0.43, SVM 85.23 +- 0.33; F1 fake LR 77.28. Removing outlet names, sign-offs
  and boilerplate, then also dates/COVID words (80/20, LR macro-F1): 85.94 -> 84.49 -> 83.73.
  Recent 2025-26 items (n = 20, indicative only): accuracy 65.0, macro-F1 64.9; 7/10 real and 6/10 fake correct.
  App confidence on these items (re-run 2026-11-25, `bangla_recent_check.csv` column `app_confidence`,
  counts in `bangla_recent_summary.csv`): High 8 items (6 correct), Medium 6 (5 correct), Low 6 (2 correct);
  2 fake claims were called real with High confidence.
- **Decision:** Bangla LR is used automatically for Bangla text (> 30% Bangla letters), with the notice
  "trained on news from 2018-2020". Shortcuts exist but most of the score survives the listed cues.

## M7  Source check (lookalike domains)
- **Question:** can WhyFake tell from a link alone whether it comes from a known outlet or a lookalike?
- **Script:** `scripts/15_source_check.py` (link strings only, nothing downloaded)
- **Tables:** `source_check_results.csv`, `source_check_items.csv`
- **Key numbers (re-run 2026-11-25, list of ~100 outlets, edit distance only for names of 6+ letters):**
  30/30 real outlet links "Known outlet" (0 false alarms); 28/28 links that were unlisted in the first run and
  are now listed (incl. cbsnews.com) "Known outlet"; 30/30 generated lookalikes flagged with the right outlet
  (5/5 for each of 6 tricks); 28/30 unlisted real sites "Unknown source" (2 false alarms, 6.7%: news24.com and
  mtnews24.com flagged as lookalikes of bdnews24.com). First run (2026-11-24, 46 entries): 29/30, 1 false
  alarm (cbsnews.com vs tbsnews.net).
- **Decision:** add the Source check for link input; it never changes the verdict. Since 2026-11-25 it runs
  before the download and gates it: lookalike or satire -> red warning, unlisted -> amber warning, both with
  "Analyze anyway". Limitation: the lookalikes were generated with the tricks the checker looks for; the two
  false alarms were not tuned away, because the same 30 sites would then no longer be a fair test.

## M8  Calibration and the Uncertain band
- **Question:** would calibrated probabilities or a wider Uncertain band make the app more trustworthy?
- **Script:** `scripts/16_calibration.py` (sigmoid calibration fitted on the training split only)
- **Tables:** `calibration_results.csv`, `calibration_bins.csv`, `calibration_selective.csv`, `calibration_decision.csv`
- **Figure:** `calibration_reliability.png`
- **Key numbers (ECE before -> after):** ISOT test 0.043 -> 0.003, McIntire 0.201 -> 0.296, hand as collected
  0.130 -> 0.073, length-matched 0.102 -> 0.127, verbatim 0.116 -> 0.062; Bangla holdout 0.120 -> 0.012,
  Bangla recent 0.197 -> 0.332. McIntire macro-F1 62.01 -> 60.38. Band: McIntire "Likely fake" precision
  62.50% at 0.40-0.60 (coverage 86.66%), 63.97% at 0.35-0.65, 65.25% at 0.30-0.70.
- **Decision (rules set before running):** calibration rule not met for either language -> the app keeps the
  **uncalibrated** models; no wider band gains 5 points -> the band stays **0.40-0.60**.
- **Later (2026-11-25):** the app no longer has an Uncertain band at all (see "App verdict rule" below); the
  M8 band results stay as an experiment record.

## M9  Multi-source training ("v3")
- **Question:** does training on two sources (ISOT + McIntire) generalise better?
- **Script:** `scripts/17_multisource.py` (v2 recipe on ISOT-v2 train + 80% of McIntire)
- **Tables:** `multisource_results.csv`, `multisource_top_features.csv`, `multisource_decision.csv`
- **Figure:** `multisource_macro_f1.png`
- **Key numbers (macro-F1 %, v2 -> v3):** ISOT test 98.49 -> 98.02, McIntire test 61.08 -> 85.62,
  hand as collected 85.91 -> 90.00, length-matched 78.00 -> 74.42, verbatim fakes 94.80 -> 91.55.
  23 of the top-30 "real" and 15 of the top-30 "fake" v3 features are flagged as source-style cues.
- **Decision:** the rule needs a gain on McIntire-test AND length-matched; length-matched fails ->
  **the app keeps v2**. Adding a source mostly adds that source's style cues.

---

## Figures (`results/figures/`, 200 dpi)

| File | Caption |
|---|---|
| `cm_original_logistic_regression.png` | Confusion matrix of Logistic Regression on the ISOT original test split (M1). |
| `cm_original_naive_bayes.png` | Confusion matrix of Naive Bayes on the ISOT original test split (M1). |
| `cm_original_random_forest.png` | Confusion matrix of Random Forest on the ISOT original test split (M1). |
| `cm_original_linear_svm.png` | Confusion matrix of Linear SVM on the ISOT original test split (M1). |
| `cm_v1_logistic_regression.png` | Confusion matrix of Logistic Regression on ISOT v1 (Reuters dateline removed) (M1). |
| `cm_v1_naive_bayes.png` | Confusion matrix of Naive Bayes on ISOT v1 (Reuters dateline removed) (M1). |
| `cm_v1_random_forest.png` | Confusion matrix of Random Forest on ISOT v1 (Reuters dateline removed) (M1). |
| `cm_v1_linear_svm.png` | Confusion matrix of Linear SVM on ISOT v1 (Reuters dateline removed) (M1). |
| `cm_v2_logistic_regression.png` | Confusion matrix of Logistic Regression on ISOT v2 (every "Reuters" removed); the model WhyFake uses (M1). |
| `cm_v2_naive_bayes.png` | Confusion matrix of Naive Bayes on ISOT v2 (every "Reuters" removed) (M1). |
| `cm_v2_random_forest.png` | Confusion matrix of Random Forest on ISOT v2 (every "Reuters" removed) (M1). |
| `cm_v2_linear_svm.png` | Confusion matrix of Linear SVM on ISOT v2 (every "Reuters" removed) (M1). |
| `roc_original.png` | ROC curves of the four models on the ISOT original test split (M1). |
| `roc_v1.png` | ROC curves of the four models on ISOT v1, dateline removed (M1). |
| `roc_v2.png` | ROC curves of the four models on ISOT v2, every "Reuters" removed (M1). |
| `cv_f1_by_version.png` | F1 of each of the 10 cross-validation folds (thin lines) and their mean (thick line) per model, original -> v1 -> v2; y-axes differ per model (M2). |
| `style_removal_curve.png` | F1 of LR and RF on ISOT v2 as the top-k most important features are removed (M3). |
| `title_only_f1.png` | F1 of the four models trained and tested on ISOT headlines only (M3). |
| `ood_f1.png` | F1 of the original and v2 ISOT models on McIntire and the three hand-collected sets (plus title-only models on the length-matched set); in-dataset F1 was 94-99.7% (M4). |
| `ood_shortview_vs_v2lr.png` | Short-view model vs v2 Logistic Regression on the out-of-distribution test sets (M4). |
| `bangla_cm_logistic_regression.png` | Confusion matrix of the Bangla Logistic Regression on the BanFakeNews-2.0 80/20 test split (M6). |
| `bangla_f1_comparison.png` | Bangla models on BanFakeNews-2.0: macro-F1, F1 fake and F1 real (5-fold CV, SD bars), and macro-F1 after removing source/boilerplate cues and also dates/COVID words (80/20) (M6). |
| `calibration_reliability.png` | Reliability diagrams (10 bins of P(real)) of the English v2 LR and the Bangla LR before and after sigmoid calibration, on in-dataset and other-source test sets, with ECE (M8). |
| `multisource_macro_f1.png` | Macro-F1 of v2 (ISOT only) vs v3 (ISOT + McIntire) on each test set, with 95% CIs (M9). |

Captions of `cv_f1_by_version`, `ood_f1`, `bangla_f1_comparison` and `calibration_reliability` were checked
against the images; the others were written from the scripts, so glance at each figure before pasting.

## App verdict rule and link gate (2026-11-25, not an experiment)
- **Verdict:** Likely real if P(real) >= 0.50, else Likely fake: the threshold every metric above uses, so the
  app's verdicts match the reported numbers. Confidence: High (P >= 0.80 or <= 0.20), Medium (0.65-0.80 or
  0.20-0.35), Low (0.35-0.65). No "Uncertain" verdict; only "Not enough text to judge" when the model knows
  fewer than 4 words. Models unchanged.
- **Link gate:** valid link -> source check before download (known: continue; lookalike/satire: red warning;
  unlisted: amber warning; "Analyze anyway" possible) -> after download, a news article needs a headline and
  120+ words. Source list expanded to ~100 outlets (`whyfake_app/trusted_sources.json`, 99 entries); M7 re-run.
- Tables touched: `bangla_recent_check.csv` (new column `app_confidence`), `bangla_recent_summary.csv` (confidence
  counts replace the old Uncertain counts), `source_check_items.csv`, `source_check_results.csv` (new set
  `now_listed`).
- **Interface:** the app keeps its original interface (all pages and panels); only the verdict text, the link
  warnings and the phone layout changed. The "Clean Newsroom" redesign is kept only on the git branch
  `app-verdict-linkgate-redesign` (not used for screenshots).
