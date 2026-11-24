"""
bangla_prep.py  --  Bangla preprocessing used by the WhyFake app (experiment M6)
================================================================================
The Bangla model (models/bangla/logistic_regression.pkl + vectorizer.pkl) was
trained in scripts/13_bangla.py. A model only works if it sees text cleaned
exactly like its training text, so the block marked COPY below is copied
character for character from scripts/13_bangla.py:

  preprocess_bangla()  Unicode NFC -> lowercase (English words only) -> remove
                       URLs -> keep only letters (Bangla without digits ০-৯ and
                       symbols, a-z) -> collapse spaces -> drop the NLTK Bengali
                       stop words and 1-character tokens

`python app.py --selftest` checks it: 2,000 BanFakeNews-2.0 articles cleaned
here must equal data/clean_bangla.csv.

bangla_share() is used by the app to pick the model: if more than 30% of the
letters of a text are Bangla (Unicode block U+0980-U+09FF), the Bangla model is
used, otherwise the English v2 model.
"""

import re
import unicodedata

import thesis_prep  # noqa: F401  (makes sure the NLTK data, incl. stop words, is available)
from nltk.corpus import stopwords

# ---- COPY from scripts/13_bangla.py (do not edit here; edit there and copy) ----
BN_STOP_WORDS = {unicodedata.normalize("NFC", w) for w in stopwords.words("bengali")}
URL_RE = re.compile(r"https?://\S+|www\.\S+")
# Keep: Bangla block up to U+09E5 (letters, vowel signs, hasanta, nukta), U+09F0-09F1
# (letters ra/wa with lower stroke), U+09FC (vedic anusvara), a-z, whitespace.
# Removed: Bangla digits U+09E6-09EF, Bangla symbols (taka sign, fractions...),
# punctuation (incl. danda U+0964), English digits, zero-width joiners.
NON_LETTER_RE = re.compile(r"[^a-z\u0980-\u09E5\u09F0\u09F1\u09FC\s]")
SPACE_RE = re.compile(r"\s+")


def preprocess_bangla(text):
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = URL_RE.sub(" ", text)
    text = NON_LETTER_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return " ".join(w for w in text.split(" ") if w and w not in BN_STOP_WORDS and len(w) > 1)


# ---- end of COPY ----


def bangla_share(text):
    """Share of the letters in text that are Bangla. Letters = Unicode letters and
    combining marks (Bangla vowel signs are marks); digits and punctuation are ignored."""
    n_letters = n_bangla = 0
    for ch in str(text):
        if unicodedata.category(ch)[0] in "LM":
            n_letters += 1
            n_bangla += "\u0980" <= ch <= "\u09FF"
    return n_bangla / n_letters if n_letters else 0.0


def is_bangla(text, threshold=0.30):
    return bangla_share(text) > threshold
