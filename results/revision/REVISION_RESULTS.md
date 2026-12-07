
## REVISION after Pre-Defense (6 Dec 2026) — examiners: "Major revision"
Feedback: classic/outdated models; old dataset; only 99 trusted URLs; accuracy ~60% (must be > 80); system looks like if-else; unknown sources can't be checked.

### R1 — Transformer (XLM-RoBERTa-base), training/train_xlmr.py (= WhyFake_train_xlmr.ipynb)
- Data: training/train_mix.csv (prep_train_data.py) = 38,988 items: BanFakeNews-2.0 9,554 fake / 9,713 real (conflicting-label texts removed, fakes all kept, reals sampled); ISOT 6,454 fake / 6,967 real (Reuters/boilerplate cleaned); McIntire 3,146 / 3,154. Text = title + text, ≤ 1,500 chars.
- Split 80/10/10 stratified by language+label, seed 42 → 31,190 / 3,899 / 3,899. Colab T4, 2 epochs, lr 2e-5, batch 16, max_len 256, warmup_steps 234 (= 6%; transformers 5.x removed warmup_ratio), fp16. Train time 19 min (1,158 s).
- Held-out test (same datasets), accuracy / macro-F1 %: ALL 95.13 / 95.12; Bangla 91.07 / 91.05; English 99.09 / 99.09; ISOT 99.93 / 99.93; McIntire 97.24 / 97.23. (models/whyfake_xlmr/xlmr_test_results.csv)
- **Does NOT transfer:** on the dev set (120 hand-collected) accuracy 50.8%, on the fresh 2026 set 51.7% — calls almost everything real (mean P(real): fakes 0.86, reals 0.88; fake recall 13.3%). Same shortcut lesson as M3/M4/M9, now for a transformer: trained on long dataset articles, it learned dataset style, not truth.

### R2 — Fresh test set, data/fresh_test_2026.csv (collected 6 Dec 2026, Claude+Fahim)
- 60 items, 1 Nov–6 Dec 2026: 15 EN fake, 15 EN real, 15 BN fake, 15 BN real.
- Fakes: claims debunked by Full Fact, Lead Stories, BOOM (EN) / Rumor Scanner, Fact Watch, Dismislab, BOOM Bangladesh (BN); claim text reconstructed from the fact-check headline (not verbatim) — stated in notes column.
- Reals: headlines (RSS) from ABC Australia, BBC, CBC, DW, NPR, Al Jazeera, Guardian, The Hindu, TBS / BBC Bangla, Prothom Alo, Bangla Tribune, Dhaka Post, Ittefaq, Jago News. Headline only (format gap: real = headline, fake = claim sentence).

### R3 — Evidence layer (whyfake_app/evidence.py, domain_reputation.py)
- Google Fact Check Tools API (claims:search; key in whyfake_app/.env, project "WhyFake", key restricted to this API) + Google News RSS corroboration; source reputation = Lin et al. 2023 PNAS Nexus domain quality (11,520 domains, pc1) + curated BD list when Lin has no rating.
- Features: fc_vote, fc_n_match, fc_best_sim, co_n_reliable, co_n_unreliable, co_n_debunks, co_best_sim.
- Two settings: STANDARD (all results) and **STRICT = the item's own source left out** (real: its outlet; fake: the fact-checker it was collected from) → "do OTHER outlets/fact-checkers confirm or debunk it?". STRICT is the honest headline number.

### R4 — Learned fusion (logistic regression, standardised features, class_weight balanced) — trained on dev (120 = 100 hand-collected + 20 Bangla recent), tested ONCE on fresh (60). results/revision/fusion_results_{standard,strict}.csv
Fresh test, accuracy % (macro-F1 / fake recall / real recall / EN acc / BN acc):
| System | STANDARD | STRICT (own source excluded) |
|---|---|---|
| Old system (TF-IDF + LR) | 66.7 (66.1 / 80.0 / 53.3 / 70.0 / 63.3) | same |
| XLM-R alone | 51.7 (43.3 / 13.3 / 90.0 / 53.3 / 50.0) | same |
| Evidence only | 95.0 (95.0 / 93.3 / 96.7 / 93.3 / 96.7) | 78.3 (78.3 / 73.3 / 83.3 / 76.7 / 80.0) |
| Fusion without fact-check API | 88.3 | 75.0 |
| Fusion without news corroboration | 81.7 | 60.0 |
| **Full fusion (XLM-R + all evidence)** | **95.0** (95.0 / 93.3 / 96.7 / 93.3 / 96.7) | **78.3** (78.3 / 73.3 / 83.3 / 76.7 / 80.0) |
| Full fusion + old TF-IDF score | 88.3 | 70.0 (overfits dev) |
- Fusion weights (strict, standardised): XLM-R −0.04 (≈ ignored), co_n_debunks −1.11, co_n_reliable +0.87, fc_best_sim −0.88, co_best_sim +0.63, fc_n_match −0.39, co_n_unreliable −0.24, fc_vote +0.17.
- n = 60 → 95% CI about ±11 pts. Dev-CV (strict) 73.3%.
- Interpretation: on new 2026 claims, text classifiers (old LR 66.7%, XLM-R 51.7%) are weak; checking evidence (fact-checks + who else reports it) is what works. Even with the claim's own fact-checker / outlet excluded, fusion reaches 78.3% vs 66.7% (old) — honest; do not tune further on the fresh set.

### R5 — XLM-R attempt 2: SHORT texts (training/train_xlmr_short.py; prep_short_data.py) — 6 Dec 2026, 23:35
- Why: attempt 1 trained on long articles (≤1,500 chars) but real inputs are headlines/claims (mean 62–210 chars).
- Data: training/train_short.csv = 74,004 texts from the same articles: headline only (37,934) and headline + first sentence (36,070); BN 17,712 fake / 19,104 real; ISOT 12,441 / 12,502; McIntire 6,101 / 6,144. Split 80/10/10 BY ARTICLE (both views of one article stay together), seed 42. max_len 128, batch 32, 2 epochs, lr 2e-5, warmup 6%, fp16, T4.
- Held-out test (same datasets), accuracy / macro-F1 %: ALL 91.11 / 91.06; Bangla 85.60 / 85.32; English 96.43 / 96.43; ISOT 98.67; McIntire 91.82; headline only 89.73; headline+lead 92.55. (models/whyfake_xlmr_short/xlmr_short_test_results.csv)
- **Selection rule fixed before looking at fresh: keep attempt 2 only if it beats attempt 1 on DEV.** Dev accuracy: attempt 2 56.7% vs attempt 1 50.8% → attempt 2 chosen. Dev mean P(real): fakes 0.63, reals 0.79 (attempt 1: 0.86 / 0.88 → no separation).
- Fresh (alone): attempt 2 73.3% (macro-F1 72.9; fake recall 60.0; real recall 86.7; EN 73.3; BN 73.3) vs attempt 1 51.7%.

### R6 — Fusion with attempt 2 (FINAL numbers; results/revision/fusion_results_{standard,strict}.csv)
| System (fresh 2026, n = 60) | STANDARD acc | STRICT acc (own source excluded) | STRICT macro-F1 / fake rec / real rec / EN / BN |
|---|---|---|---|
| Old system (TF-IDF + LR) | 66.7 | 66.7 | 66.1 / 80.0 / 53.3 / 70.0 / 63.3 |
| XLM-R attempt 1 alone | 51.7 | 51.7 | 43.3 / 13.3 / 90.0 / 53.3 / 50.0 |
| XLM-R attempt 2 alone | 73.3 | 73.3 | 72.9 / 60.0 / 86.7 / 73.3 / 73.3 |
| Evidence only | 95.0 | 78.3 | 78.3 / 73.3 / 83.3 / 76.7 / 80.0 |
| Fusion without fact-check API | 88.3 | 76.7 | 76.7 / 76.7 / 76.7 / 73.3 / 80.0 |
| Fusion without news corroboration | 85.0 | 78.3 | 78.2 / 70.0 / 86.7 / 80.0 / 76.7 |
| **Full fusion (XLM-R attempt 2 + all evidence)** | **95.0** | **78.3** | **78.3 / 76.7 / 80.0 / 76.7 / 80.0** |
- Fusion weights strict (standardised): XLM-R +0.53 (now used), co_n_debunks −1.19, co_n_reliable +0.93, fc_best_sim −0.87, co_best_sim +0.62, fc_n_match −0.37, co_n_unreliable −0.24, fc_vote +0.22.
- Dev-CV strict 71.7%. n = 60 → ±11 pts. STOP tuning here (fresh set already used twice: attempt 1 and attempt 2; selection was by dev only).
- Headline for report/slides: old 66.7% → new 78.3% (strict) / 95.0% (standard) on brand-new Nov–Dec 2026 claims; transformer alone 73.3%.

### R7 — App integration (6–7 Dec 2026, night)
- New `whyfake_app/pipeline.py`: claim = headline + first sentence (or start of pasted text) → XLM-R attempt 2 (models/whyfake_xlmr_short, loaded once in background) → evidence.gather (link's own domain left out) → fusion LR with weights from `whyfake_app/data/fusion_params.json` (exported from the dev-trained fusion; checked identical to sklearn). Every feature's push (weight × standardised value) is returned and drawn as bars.
- Fallbacks: news search unreachable → XLM-R alone ("model_only"); light mode (no torch, WHYFAKE_LIGHT=1) → evidence-only fusion trained the same way; light mode + no news → old LR verdict with a note.
- `app.py`: verdict/confidence now from the fusion; old TF-IDF+LR kept as `baseline` (shown under Evidence); unknown-source links are NO LONGER stopped (only lookalike/satire get the red gate); link responses add `reputation` (Lin 2023 / curated list); `/api/health` reports pipeline status. Backups: `_archive/app_before_revision.py`, `_archive/index_before_revision.html`.
- `index.html`: new "Evidence: why this verdict" card (EN + বাংলা): engine, website reputation, fact-checks with rating/publisher/link, news coverage with debunk flags and outlet ratings, push bars, old-model comparison; About-page "How the verdict is decided" and link-check text updated; Claims-page "evidence lookup is planned" note updated.
- Smoke test (`test_revision_app.py` → results/revision/app_smoke_test.json): XLM-R loaded, API key OK, 1.1–2.9 s per check; EN fake (Full Fact) → fake high; EN real (BBC) → real high (17 reliable outlets); BN real → real high; BN fake (Rumor Scanner) → real low (miss: no fact-check/debunk found).
- Known limitation seen in the UI: Bangladeshi outlets (Prothom Alo, Bangla Tribune …) are "not rated" in the corroboration count because Lin 2023 barely covers BD; the curated list is used only for the link's own reputation. Not changed (would invalidate the evaluated features) → report as limitation / future work.
- TODO: restart the running server to load the last app.py edit (notice/model line); light build for Render; report, "Changes after Pre-Defense", slides, viva answers.

### R8 — Fully online on Render free (7 Dec 2026, 00:00–01:00)
- Problem: Render free = 512 MB RAM; original XLM-R (556 MB file, PyTorch) does not fit. HF Spaces free CPU effectively paywalled since Jul 2026.
- Same trained model made small, NO retraining (scripts/revision/shrink_model.py, shrink_variants.py, finalize_onnx.py, try_nbits.py, install_w8.py, prune_tokenizer.py):
  1. vocabulary pruning 250,002 → 31,008 tokens (all tokens seen in 113,172 EN+BN training/dev/fresh texts); pruned vs original max |dP| = 0.0 on dev and fresh;
  2. ONNX export; compression compared by FIDELITY to the original on DEV (not by labels): dynamic int8 changed 12–15/120 dev verdicts (rejected); fp16 identical but ~520 MB RAM on CPU (rejected); 4-bit weight-only 108/120 (rejected); **8-bit weight-only (MatMulNBits, block 32): 120/120 dev and 60/60 fresh identical verdicts, mean |dP| 0.005, fresh accuracy 73.3% (= original)** → deployed (196 MB file in 3 parts < 100 MB for GitHub);
  3. tokenizer pruned to the same 31,008 pieces (17 MB → 1.4 MB; 262 MB → ~0 RAM); 0 of 20,180 texts tokenised differently; 180/180 verdicts unchanged.
- Memory, whole app (laptop, Windows): before 897 MB → after ~470 MB (peak 479). No PyTorch in the app (onnxruntime + tokenizers).
- Deploy: deploy_render.bat (temporary clone of github.com/inglorious-star/WhyFake; aborts if GitHub's app.py/index.html/requirements changed). First run correctly aborted: GitHub had Nov 27 changes (short-text rule, About/team photos, link preview) that the laptop lacked → revision re-applied on top of GitHub's app.py and index.html; laptop synced to GitHub's whyfake_app (sync_static.bat) and re-tested; then pushed. Only summary results pushed (no article/claim texts: licences).
- render.yaml: wsgi.py entry (transformer loaded first), 1 worker, 2 threads, MALLOC_ARENA_MAX=2, WHYFAKE_THREADS=1, model parts joined at build, FACTCHECK_API_KEY as dashboard secret (sync: false).
- Live check (7 Dec 00:50): /api/health → engine fusion, xlmr_backend onnx, xlmr_loaded true; checks ~3 s each; same P_model as laptop (0.9912, 0.9236). Fact-check API key not yet set on Render (fc_ok false) → TODO in dashboard.

### R9 — News-coverage matching fix (7 Dec 2026, evening; found by user testing, not by test scores)
- Problem seen in the live app: for "The UK plans to join EU again" the News coverage list showed unrelated headlines. Causes in `evidence.py`: (1) 2-letter words were dropped, so UK/EU/US/UN never reached the search or the matching; (2) `sim()` divided by the SHORTER of claim and headline, so a short unrelated headline sharing 1–2 generic words ("plans", "again") counted as a match.
- Fix (`whyfake_app/evidence.py`, `strict_evidence.py`): acronyms and numbers kept; filler words (again, plans, viral, video …) ignored; a headline now matches when it contains at least half of the CLAIM's key words (claim = its own headline / first sentence, `claim_head()`), with ≥ 2 shared words, and — when the overlap is weak — at least one of the claim's names/acronyms/numbers; numbers stay out of the search query ("22.54%" was searched as "22 54" and found nothing). `domain_reputation.py`: when Lin et al. (2023) has no rating, the curated outlet list is used (reliable 0.85) and known satire sites are unreliable (0.0) → 11,567 rated domains. Lin still wins where it has a rating (e.g. bdnews24.com 0.32 "unreliable"; kept as is, noted as a limitation).
- Two intermediate runs had bugs and were NOT used (kept for transparency): run 1 compared the first 400 characters of the item with a one-line headline (dev real items lost all matches; full fusion fell to 46.7%) → `results/revision/fix_attempt1/`; run 2 still had numbers in the query → `fix_attempt2/`. Original evidence: `before_fix/`.
- All evidence re-collected (standard + strict), fusion refitted on dev only, then evaluated once on fresh. This is the third look at the fresh set; the change is a bug fix of the matching rule, not tuned on fresh results.
- Matches after the fix — real items with ≥ 1 reliable outlet reporting the story: dev 36 → 54 / 60, fresh 14 → 29 / 30; fake items with such a match: dev 17 → 15 / 60, fresh 11 → 11 / 30.

| System (fresh, n = 60) | Standard before → after | Strict before → after | Dev-CV (std / strict) after |
|---|---|---|---|
| Evidence only | 95.0 → 95.0 | 78.3 → 75.0 | 87.5 / 70.8 |
| Fusion without fact-check API | 88.3 → 85.0 | 76.7 → 75.0 | 83.3 / 66.7 |
| Fusion without news corroboration | 85.0 → 85.0 | 78.3 → 78.3 | 70.0 / 64.2 |
| **Full fusion (deployed)** | **95.0 → 95.0** | **78.3 → 78.3** | **89.2 / 70.8** |

- Full fusion after the fix, fresh: standard macro-F1 95.0, fake recall 93.3, real recall 96.7, EN 96.7, BN 93.3; strict macro-F1 78.3, fake recall 76.7, real recall 80.0, EN 80.0, BN 76.7. Accuracy is unchanged; what improved is that the listed news matches are about the same story, and real Bangladeshi news is now confirmed by rated outlets.
- New standard weights: co_best_sim +1.56, co_n_debunks −1.33, fc_best_sim −1.23, co_n_reliable +0.72, fc_n_match −0.48, p_xlmr +0.45, co_n_unreliable −0.45, fc_vote +0.29. Exported to `whyfake_app/data/fusion_params.json`.
- UI: old TF-IDF models are labelled "Old comparison model" (dropdown and word chips) with a note that they do not decide the verdict; an unreadable server answer now says "The server is restarting or busy. Please try again in a minute."

### R10 — Smarter evidence, larger dev set, second untouched test set (7–8 Dec 2026, night)
- Trigger (user testing): the true Bangla claim "সীমান্তে নিষিদ্ধ সংগঠন কুকিচিন হাতে নির্মমভাবে মারা গেলেন বাংলাদেশের একাধিক সেনা সদস্য" (KNF attack, 3 Dec 2026) got "Likely fake 96%": the 9-word search found nothing, and outlets wrote কেএনএফ / নিহত / সেনাসদস্য instead.
- `evidence.py` v5: (1) if the first Google News search finds no matching story, up to two shorter searches are added (most specific words; common news wording, e.g. কুকিচিন→কেএনএফ, মারা→নিহত) and results merged; Fact Check API gets one shorter retry when it returns nothing; (2) Bangla word endings matched by prefix (বান্দরবানে = বান্দরবান), synonym groups (নিহত/মারা/মরদেহ/লাশ; সেনা/সৈনিক; কেএনএফ/কুকি-চিন; killed/dies …), Bangla filler words ignored; (3) every check stores ALL headlines and fact-check reviews it saw, so standard and strict features and the matching rule are computed offline (`derive_features.py`) from ONE collection run (`build_evidence_v5.py`).
- "Unverified" verdict (app): no fact-check, no matching news story and no debunk → shown as "Unverified: no fact-check or news coverage found" (lean kept for the record) instead of a confident verdict.
- Data: 100 new items from fact-checker and outlet RSS feeds (fetched 7 Dec 22:50; `fetch_fresh2_candidates.py`): reals picked at random (seed 2026, round-robin over outlets), fakes = every usable debunk, claim text rewritten from the fact-check page; each of the 50 fact-check pages was opened and its rating and the post's claim checked (Claude, 7 Dec night; `data/fresh2_checked.csv`, column `check`). Random split (seed 20261207) → **dev_extra 40** (10 per language×label) and **test set 2: 60** (15 per cell). Same-story repeats with set 1 / dev removed and replaced (5 items; listed in fresh2_checked.csv). Test set 2 frozen before any use: sha256 c05b9f08…59373 (`data/fresh_test2_frozen_sha256.txt`).
- Model selection without test set 2: matching rule chosen by (dev-CV standard + set-1 strict)/2 among 4 candidate rules (`fusion_v5.py`, `results/revision/v5/rule_selection*.csv`): selected "a headline contains ≥ 40% of the claim's key words, or ≥ 3 shared words incl. a name/number when it covers ≥ 30%". With dev 160: dev-CV 90.6%, set 1 (now validation) standard 96.7%, strict 80.0%. Fusion refitted on dev 160 → `whyfake_app/data/fusion_params.json`.
- **Final test, run ONCE on test set 2 (n = 60, 1–7 Dec 2026, 30 EN + 30 BN), 95% bootstrap CI:**

| System | Standard | Strict (own source hidden) | Strict fake / real recall | Strict EN / BN |
|---|---|---|---|---|
| Old system (TF-IDF + LR) | 51.7 (40.0–63.3) | 51.7 | 66.7 / 36.7 | 53.3 / 50.0 |
| XLM-R (short texts) alone | 68.3 (56.7–80.0) | 68.3 | 53.3 / 83.3 | 53.3 / 83.3 |
| Evidence only | 90.0 (81.7–96.7) | 66.7 (55.0–78.3) | 56.7 / 76.7 | 80.0 / 53.3 |
| **Full fusion (deployed)** | **91.7 (85.0–98.3)** | **80.0 (70.0–90.0)** | **80.0 / 80.0** | **86.7 / 73.3** |

- Strict: 14 of 60 items have no evidence once their own source is hidden ("Unverified" in the app); accuracy on the other 46 is 87.0%. Standard: 3 unverified, 91.2% on the rest.
- Remaining errors (strict, 12): small local real stories that only their own outlet reported (5: 4 Bangla, 1 English; all shown as Unverified); fakes (6), mostly about a topic that is genuinely in the news (KNF, Awami League lockdown, Mathura mosque, Op Sindoor) where outlets report the topic but not the false detail, one of them Unverified; one real story where fact-checks of related claims pulled it to fake (Macron/Trump).
- Final weights (standardised): co_best_sim +1.90, co_n_debunks −1.76, fc_best_sim −0.86, fc_n_match −0.80, fc_vote +0.70, p_xlmr +0.55, co_n_unreliable +0.39, co_n_reliable +0.27.
- Headline for report/slides: on 60 brand-new claims never used for any choice, old system 51.7% → WhyFake 91.7% (standard) / 80.0% (strict, own source hidden); set 1 (validation) 96.7% / 80.0%.
