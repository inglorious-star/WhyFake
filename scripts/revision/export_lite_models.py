"""Export the four old TF-IDF + LR models to scikit-learn-free .npz files (run once, with scikit-learn).
Usage: python export_lite_models.py <project_dir>"""
import json, os, pickle, sys
import numpy as np

P = sys.argv[1] if len(sys.argv) > 1 else "."
PAIRS = {
    "v2": ("models/v2/vectorizer.pkl", "models/v2/logistic_regression.pkl"),
    "original": ("models/original/vectorizer.pkl", "models/original/logistic_regression.pkl"),
    "short_view": ("whyfake_app/models/app_vectorizer.pkl", "whyfake_app/models/app_model.pkl"),
    "bangla": ("models/bangla/vectorizer.pkl", "models/bangla/logistic_regression.pkl"),
}
out_dir = os.path.join(P, "whyfake_app", "models", "lite")
os.makedirs(out_dir, exist_ok=True)
for key, (vp, mp) in PAIRS.items():
    vec = pickle.load(open(os.path.join(P, vp), "rb")); m = pickle.load(open(os.path.join(P, mp), "rb"))
    g = vec.get_params()
    assert g["analyzer"] == "word" and g["lowercase"] and g["norm"] == "l2" and g["use_idf"]
    assert not g["sublinear_tf"] and not g["binary"] and g["preprocessor"] is None and g["tokenizer"] is None
    assert g["stop_words"] is None and g["strip_accents"] is None and g["ngram_range"][0] == 1
    assert list(m.classes_) == [0, 1] and m.coef_.shape[0] == 1
    names = vec.get_feature_names_out()
    order = np.array([vec.vocabulary_[w] for w in names]); assert (order == np.arange(len(names))).all()
    meta = {"token_pattern": g["token_pattern"], "ngram_max": g["ngram_range"][1], "intercept": float(m.intercept_[0]),
            "source": [vp, mp]}
    np.savez_compressed(os.path.join(out_dir, f"{key}.npz"), names=np.array(names, dtype=str),
                        idf=vec.idf_.astype(np.float64), coef=m.coef_[0].astype(np.float64), meta=np.array(json.dumps(meta)))
    print(key, len(names), "->", os.path.join(out_dir, f"{key}.npz"))
