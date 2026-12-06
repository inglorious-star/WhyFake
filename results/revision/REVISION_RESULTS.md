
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
