# WhyFake: fake news detection that shows its reasoning

WhyFake checks an English news headline, article or article link and says **Likely real**, **Likely fake** or **Uncertain**. It shows the words that drove the model's decision, adds simple writing-style cues, and lists the claims worth verifying. The verdict comes only from the ML model.

WhyFake is the web app of our Final Year Design Project (FYDP Phase-II, Dept. of CSE, Daffodil International University): *Real-Time Fake News Detection System Using NLP and Machine Learning*. It started as our International AI Builders Congress 2026 entry (CivicSphere AI, Team Glory Hunters) and now lives inside the thesis project folder, so it serves the thesis models directly.

## What it does

| Feature | How |
|---|---|
| Text input | Paste a headline or article. |
| URL input | WhyFake downloads the page (10-second limit, private/local addresses refused), extracts headline and article text with trafilatura, then classifies it. Failures get a clear reason (timeout, HTTP 403/404, not a web page, no article text found). |
| Default model | **v2 Logistic Regression** from the thesis (`../models/v2/`): Reuters dateline and every "reuters" removed before training. Thesis experiment M4 found it transfers best to news from other sources. |
| Word-level explanation | For each word of the text the model knows: TF-IDF value × the model's coefficient. The words with the largest contributions toward the chosen side are shown (hover a word for its value). |
| Compare mode | Tick "Compare original vs v2" to see the original LR (trained on ISOT as downloaded) and the v2 LR side by side for the same text or link, each with its own score and words. |
| History | Every check is saved in the browser only (search, filter, delete, CSV export). The server stores nothing. |
| Source check | For a link: who published it, from the web address only (no extra download), checked against `trusted_sources.json` (46 real outlets, English and Bangla; 7 satire/fake sites): *Known outlet*, *Lookalike of X* (fake sub-names like `prothomalo.com.fake-site.net`, extra words, another ending, 1/l 0/o rn/m swaps, near-misspellings, non-Latin look-alike letters), *Known satire/fake source* or *Unknown source* (not a warning: most real sites are not listed). Shown in its own card, also when the download fails; it never changes the verdict. A button searches the headline on Google News. Tested in thesis experiment M7 (`../scripts/15_source_check.py`). |
| Model choices tested | Thesis experiments M8 (calibrated probabilities, wider Uncertain bands) and M9 (a "v3" model trained on ISOT + McIntire) did not meet their decision rules, so the app keeps the v2 LR and the 0.40-0.60 band. See `../README.md`. |
| Optional model | The short-view model (trained on articles plus titles and opening sentences, `models/app_model.pkl`). Not the default: out of distribution it is worse than v2 LR. |

All numbers on the Models page are read from the thesis CSVs (`../results/cv_summary.csv`, `../results/ood_results.csv`) and `results/app_model_metrics.csv`.

**Limitation:** ISOT is 2016–2017 English news, and all its real articles come from one wire service (Reuters), so the models also learn writing style. On news from other sources accuracy is much lower (see the Models page). A verdict is a signal, not proof.

## How it works

```
text, or link -> download (10 s) -> trafilatura: headline + article text
  -> v2 rule: remove "CITY (Reuters) -" dateline, then every "reuters"
  -> preprocess_text(): lowercase, no URLs, letters only, NLTK tokens, no stop words / short words
  -> TF-IDF (5,000 uni/bigrams) -> Logistic Regression -> P(real), P(fake)
  -> words that pushed it (TF-IDF value x coefficient)
  -> Likely fake (P(real) <= 40%) / Uncertain (40-60%, shown with the probability) / Likely real (>= 60%)
     (also Uncertain if the model knows fewer than 4 words of the text)

Shown next to the verdict, never changing it: writing-style cues from hand-written rules in the page
("sensational wording": ALL CAPS, "!", clickbait phrases, emotional words; "attribution wording": named
sources, "said", figures). They are untested advice, not the model, and say nothing about truth.
Colours: red and green are used only for the model's own Fake / Real verdict (and the model's words toward
fake / real). Writing-style cues use neutral colours: amber = sensational wording, blue-grey = attribution
wording.
Without the server there is no verdict (the page says the server is not reachable).
```

| File | What it is |
|---|---|
| `app.py` | Flask backend: `/`, `POST /api/predict`, `/api/health`, `/api/models`; `python app.py --selftest` |
| `thesis_prep.py` | Exact copies of the training `preprocess_text()` and the v2 Reuters rule |
| `source_check.py`, `trusted_sources.json` | Source check of a link (Known outlet / Lookalike / Satire / Unknown) and its list of outlets |
| `url_fetch.py` | Link download (10 s limit, clear errors) + trafilatura extraction |
| `templates/index.html` | The interface (English and বাংলা UI, 5 themes, history, learn) |
| `textprep.py` | Cleaning used only by the optional short-view model |
| `training/train_app_model.py` | Rebuilds the short-view model and `results/app_model_metrics.csv` |
| `models/` | Short-view model only. The thesis models are loaded from `../models/v2/` and `../models/original/`. |

`python app.py --selftest` rebuilds 2,000 ISOT articles with `thesis_prep.py` and checks they are identical to the cached training texts (`../data/clean_original.csv`, `../data/clean_v2.csv`).

## Run locally (Windows)

From the `fake_news_detection` folder:

```powershell
python -m pip install -r whyfake_app\requirements.txt    # once
python whyfake_app\app.py
```

Open http://localhost:5000. Stop with Ctrl+C. Another port: `$env:PORT=5050; python whyfake_app\app.py`.

To retrain the short-view model (about 1 minute):

```powershell
cd whyfake_app
python training\train_app_model.py
```

## Deploy (Render, free)

The app needs the thesis `models/` and `results/` folders next to it, so deploy the whole `fake_news_detection` folder (without `data/`, which is large and not needed to serve).

1. Build command: `pip install -r whyfake_app/requirements.txt`
2. Start command: `gunicorn --chdir whyfake_app app:app`
3. Free instances sleep when idle, so the first visit can take about a minute.

## Roadmap

- Evidence lookup: related coverage from trusted outlets (Google Fact Check Tools API)
- Bangla model (the interface already has a Bangla mode)

## Team

Fahim Montasir (research/experiments) and Md. Ahsanur Rahman Nakib (web app/system), *(add other members)*. Supervisor: Shah Md. Tanvir Siddiquee, Assistant Professor, Dept. of CSE, DIU.

AI assistance: Claude (Anthropic) was used as a coding and writing assistant. All code and results were reviewed and run by the team.
