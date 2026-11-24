"""
thesis_prep.py  --  thesis preprocessing used by the WhyFake app
================================================================
The app's default model (models/v2/logistic_regression.pkl) and the comparison
model (models/original/logistic_regression.pkl) were trained in
scripts/6_full_evaluation.py. A model only works if it sees text cleaned
exactly the way its training text was cleaned, so this file holds EXACT copies of:

  preprocess_text()   lowercase -> remove URLs -> keep only letters/spaces ->
                      collapse spaces -> NLTK word_tokenize -> drop English stop
                      words and tokens of length <= 2
  DATELINE_RE         the v1/v2 rule: the opening "CITY (Reuters) -" dateline
  REUTERS_RE          the v2 rule: every remaining "reuters" (any case)
  raw_original()      how the original dataset joins title and body
  raw_v2()            how the v2 dataset joins title and body (dateline removed
                      from the body, then every "reuters" removed)

These are copied character for character from scripts/6_full_evaluation.py and
scripts/9_out_of_distribution.py. The app's self-check (python app.py --selftest)
proves it: it rebuilds 2,000 ISOT articles with these functions and compares
them with data/clean_original.csv and data/clean_v2.csv.

Pasted text has no separate title, so the app calls raw_v2("", text): the
dateline rule is then applied to the start of the pasted text (same as
scripts/11_latency.py). For a URL, trafilatura gives title and body separately,
so raw_v2(title, body) is exactly the training construction.
"""

import os
import re

import nltk

# NLTK data: use the normal NLTK folders. On a fresh machine (e.g. a server)
# where the data is missing, download it once into whyfake_app/nltk_data.
_NLTK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")
nltk.data.path.append(_NLTK_DIR)
for _res, _name in [("corpora/stopwords", "stopwords"), ("tokenizers/punkt", "punkt"),
                    ("tokenizers/punkt_tab", "punkt_tab")]:
    try:
        nltk.data.find(_res)
    except LookupError:
        os.makedirs(_NLTK_DIR, exist_ok=True)
        nltk.download(_name, download_dir=_NLTK_DIR, quiet=True)

from nltk.corpus import stopwords          # noqa: E402  (needs the data above)
from nltk.tokenize import word_tokenize    # noqa: E402

STOP_WORDS = set(stopwords.words("english"))


# ----------------------------------------------------------------------------
# Preprocessing -- EXACT copy of preprocess_text() from 2_preprocessing.py / app.py
# ----------------------------------------------------------------------------
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


# Same ablation rules as 6_full_evaluation.py
DATELINE_RE = re.compile(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", re.IGNORECASE)
REUTERS_RE = re.compile(r"reuters", re.IGNORECASE)


def strip_dateline(text):
    return DATELINE_RE.sub("", str(text), count=1)


def strip_all_reuters(text):
    return REUTERS_RE.sub(" ", str(text))


def raw_original(title, body):
    return f"{title} {body}"


def raw_v2(title, body):
    """v2 rule: dateline removed from the body, then every 'reuters' removed."""
    return strip_all_reuters(f"{title} {strip_dateline(body)}")
