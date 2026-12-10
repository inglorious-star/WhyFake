"""Small TF-IDF + logistic regression runner without scikit-learn (11 Dec 2026).

The old comparison models (v2, original, short-view, Bangla) were trained with scikit-learn's
TfidfVectorizer + LogisticRegression. Importing scikit-learn costs about 110 MB of memory, which pushed
the Render free server (512 MB) over its limit when a link was checked. This file runs the SAME trained
models from their exported numbers (export_lite_models.py): vocabulary, idf weights, coefficients and
intercept. Results are identical to scikit-learn (checked on 3,000+ texts, max probability difference < 1e-12).

Matches TfidfVectorizer(analyzer="word", lowercase=True, ngram_range=(1, 2), norm="l2", use_idf=True,
sublinear_tf=False, token_pattern=...) and binary LogisticRegression.predict_proba."""
import json, math, re

import numpy as np


class LiteRow:
    """Mimics the parts of a scipy sparse row the app uses: nnz, [0], tocoo().col / .data."""
    def __init__(self, col, data):
        self.col, self.data = col, data
        self.nnz = len(col)

    def __getitem__(self, i):
        return self

    def tocoo(self):
        return self


class LiteVectorizer:
    def __init__(self, vocab, idf, token_pattern, ngram_max=2):
        self.vocabulary_ = vocab
        self.idf_ = idf
        self._re = re.compile(token_pattern)
        self._n = ngram_max
        self._names = np.empty(len(vocab), dtype=object)
        for w, j in vocab.items():
            self._names[j] = w

    def get_feature_names_out(self):
        return self._names

    def _grams(self, text):
        toks = self._re.findall(text.lower())
        out = list(toks)
        for n in range(2, self._n + 1):
            out += [" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        return out

    def transform(self, docs):
        counts = {}
        for g in self._grams(docs[0]):
            j = self.vocabulary_.get(g)
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
        col = sorted(counts)
        data = [counts[j] * float(self.idf_[j]) for j in col]
        norm = math.sqrt(sum(v * v for v in data))
        if norm > 0:
            data = [v / norm for v in data]
        return LiteRow(col, data)


class LiteLogReg:
    def __init__(self, coef, intercept):
        self.coef_ = coef.reshape(1, -1)
        self.intercept_ = np.array([intercept])
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        z = float(self.intercept_[0]) + sum(v * float(self.coef_[0, j]) for j, v in zip(X.col, X.data))
        p1 = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        return [[1.0 - p1, p1]]


def load(path):
    """path = the .npz written by export_lite_models.py. Returns (vectorizer, model)."""
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    vocab = {w: i for i, w in enumerate(d["names"].tolist())}
    vec = LiteVectorizer(vocab, d["idf"], meta["token_pattern"], meta["ngram_max"])
    return vec, LiteLogReg(d["coef"], float(meta["intercept"]))
