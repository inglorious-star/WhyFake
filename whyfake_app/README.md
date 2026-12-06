# WhyFake: fake news detection that shows its reasoning

**Try it: https://whyfake.onrender.com** (free plan: the first visit after a quiet spell takes up to a minute to load).

WhyFake checks an English or Bangla news headline, article or article link and says **Likely real** or **Likely fake**, with a confidence level (High / Medium / Low), for example *Likely fake · Low confidence (58% fake)*. It shows the words that drove the model's decision. The verdict comes only from the ML model.

WhyFake is the web app of our Final Year Design Project (FYDP Phase-II, Dept. of CSE, Daffodil International University): *Real-Time Fake News Detection System Using NLP and Machine Learning*. It started as our International AI Builders Congress 2026 entry (CivicSphere AI, Team Glory Hunters) and now lives inside the thesis project folder, so it serves the thesis models directly.

## What it does

| Feature | How |
|---|---|
| Text input | Paste a headline or article. |
| URL input | Three checks before the model runs: (1) is it a valid link (http/https, a real domain)? (2) source check, **before downloading**: a known outlet goes on; a lookalike of an outlet or a known satire/fake site stops with a red warning ("This link imitates X. It is not X's official website.") and a small "Analyze the text anyway" link; a site not on the list stops with an amber warning ("This site is not in our list of recognised news portals.") and an "Analyze anyway" button; (3) after the download (10-second limit, private/local addresses refused, trafilatura extraction): a headline and at least 120 words of text, else "This page doesn't look like a news article." |
| Default model | **v2 Logistic Regression** from the thesis (`../models/v2/`): Reuters dateline and every "reuters" removed before training. Thesis experiment M4 found it transfers best to news from other sources. |
| Verdict | Likely real if the model's P(real) is 50% or more, else Likely fake (the threshold of every thesis metric). Confidence: High (P ≥ 80% or ≤ 20%), Medium (65–80% or 20–35%), Low (35–65%). If the model knows fewer than 4 words of the text: *Not enough text to judge*, no verdict. |
| Word-level explanation | For each word of the text the model knows: TF-IDF value × the model's coefficient. "Why this result" lists up to 10 words toward real and 10 toward fake (hover a word for its value). |
| Compare mode | Tick "Compare original vs v2": the original LR (trained on ISOT as downloaded) and the v2 LR side by side for the same English text or link, each with its own verdict, confidence and words. |
| History and Dashboard | Every check is saved in the browser only (search, filter by Likely real / Likely fake / Low confidence / Not judged, delete, CSV export). The Dashboard counts them. Old "Uncertain" entries are converted with the 50% rule. The server stores nothing. |
| Source check | For a link: who published it, from the web address only (no extra download), checked against `trusted_sources.json` (about 100 real outlets: major international and Bangladesh outlets in English and Bangla; 7 satire/fake sites): *Known outlet*, *Lookalike of X* (fake sub-names like `prothomalo.com.fake-site.net`, extra words, another ending, 1/l 0/o rn/m swaps, near-misspellings, non-Latin look-alike letters), *Known satire/fake source* or *Unknown source* (most real sites are not listed, so this is an amber "check it" warning, not a "fake" label). It decides whether the link is downloaded (see URL input); it never changes the model's verdict. A button searches the headline on Google News. Tested in thesis experiment M7 (`../scripts/15_source_check.py`). |
| Model choices tested | Thesis experiments M8 (calibrated probabilities) and M9 (a "v3" model trained on ISOT + McIntire) did not meet their decision rules, so the app keeps the v2 LR. The Uncertain band that M8 also tested was removed on 2026-11-25. See `../README.md`. |
| Optional model | The short-view model (trained on articles plus titles and opening sentences, `models/app_model.pkl`). Not the default: out of distribution it is worse than v2 LR. |

All numbers on the Models page are read from the thesis CSVs (`../results/cv_summary.csv`, `../results/ood_results.csv`) and `results/app_model_metrics.csv`.

**Limitation:** ISOT is 2016–2017 English news, and all its real articles come from one wire service (Reuters), so the models also learn writing style. On news from other sources accuracy is much lower (see the Models page). A verdict is a signal, not proof.

## How it works

```
text, or link -> valid link? -> source check (red/amber warning stops here) -> download (10 s)
  -> trafilatura: headline + article text -> is it a news article (headline, 120+ words)?
  -> v2 rule: remove "CITY (Reuters) -" dateline, then every "reuters"
  -> preprocess_text(): lowercase, no URLs, letters only, NLTK tokens, no stop words / short words
  -> TF-IDF (5,000 uni/bigrams) -> Logistic Regression -> P(real), P(fake)
  -> words that pushed it (TF-IDF value x coefficient)
  -> Likely real (P(real) >= 50%) / Likely fake (< 50%), with confidence High / Medium / Low
     ("Not enough text to judge" if the model knows fewer than 4 words of the text)

Shown next to the verdict, never changing it: writing-style cues from hand-written rules in the page
("sensational wording": ALL CAPS, "!", clickbait phrases, emotional words; "attribution wording": named
sources, "said", figures). They are untested advice, not the model, and say nothing about truth.
Interface: the original WhyFake page (banner, clock, XP levels, radar chart, separate Dashboard, Claims,
History, Models, Learn and System pages). Red and green only for the model's verdict
(and the red link warning); amber for the writing-style cues and the amber link warning; blue-grey for
attribution wording. On phones (up to 600 px wide) the model list takes a full row and every button is at
least 44 px tall; nothing is hidden. The "Clean Newsroom" redesign of 2026-11-25 is NOT used; it is kept
only on the git branch app-verdict-linkgate-redesign.
Themes and branding (2026-11-25): two themes, **Light** (cream newspaper paper, light cards, dark text) and
**Dark** (blue-grey newspaper paper, dark navy cards, light text), switched with the sun/moon button at the
top right. The first visit follows the computer's light/dark setting; after a click the choice is remembered
in the browser. Themes saved by older versions (Day, Ocean, Sunset -> Light; Midnight, Neon -> Dark) are
converted automatically. Behind the page is a faded collage of newspaper pages with invented headlines
(`static/bg/*.svg`, drawn by `make_background.py`; local files, works offline; a simpler, fainter version on
phones). The name is written **WhyFake?** with a red "?" in the same red as the Check news button (also in the
browser tab title and on the System page). All text has a contrast of at least 4.5:1 in both themes
(`python tests/ui_screenshots.py` checks this and saves screenshots to `results/ui_screenshots/`).
Without the server there is no verdict (the page says the server is not reachable).
```

| File | What it is |
|---|---|
| `app.py` | Flask backend: `/`, `POST /api/predict`, `/api/health`, `/api/models`; `python app.py --selftest` |
| `thesis_prep.py` | Exact copies of the training `preprocess_text()` and the v2 Reuters rule |
| `source_check.py`, `trusted_sources.json` | Source check of a link (Known outlet / Lookalike / Satire / Unknown) and its list of outlets |
| `url_fetch.py` | Link format check, download (10 s limit, clear errors), trafilatura extraction, news-article check |
| `templates/index.html` | The interface: Analyze, Dashboard, Claims, History, Models, Learn, System (English and বাংলা UI, Light and Dark theme) |
| `make_background.py`, `static/bg/` | Draws the newspaper-collage background (4 SVG files: light/dark, laptop/phone) |
| `textprep.py` | Cleaning used only by the optional short-view model |
| `training/train_app_model.py` | Rebuilds the short-view model and `results/app_model_metrics.csv` |
| `models/` | Short-view model only. The thesis models are loaded from `../models/v2/` and `../models/original/`. |

`python app.py --selftest` rebuilds 2,000 ISOT articles with `thesis_prep.py` and checks they are identical to the cached training texts (`../data/clean_original.csv`, `../data/clean_v2.csv`).

## Online version

WhyFake runs at **https://whyfake.onrender.com** on Render's free plan, deployed from the `render.yaml`
Blueprint at the repository root (Python 3.14, gunicorn, health check `/api/health`). Every push to `main`
re-deploys it in about 3-5 minutes. Free instances sleep after about 15 minutes without visitors, so the first
visit after that can take about a minute. Details: "How the online version is deployed" in the main README.

## Run locally (optional, Windows)

For development only. From the repository folder:

```powershell
python -m pip install -r requirements.txt    # once
python whyfake_app\app.py
```

Open http://localhost:5000. Stop with Ctrl+C. Another port: `$env:PORT=5050; python whyfake_app\app.py`.

To retrain the short-view model (about 1 minute):

```powershell
cd whyfake_app
python training\train_app_model.py
```

## Roadmap

- Evidence lookup: related coverage from trusted outlets (Google Fact Check Tools API)
- More recent, multi-source training data (English and Bangla)

## Team

Fahim Montasir (data preparation, model training and experiments) and Ahsanur Rahman Nakib (web app and interface). Supervisor: Shah Md. Tanvir Siddiquee, Assistant Professor, Dept. of CSE, DIU.

AI assistance: Claude (Anthropic) was used as a coding and writing assistant. All code and results were reviewed and run by the team.
