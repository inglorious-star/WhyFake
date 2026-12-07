"""WhyFake decision pipeline (revision after Pre-Defense, Dec 2026).

    claim text --> (1) XLM-RoBERTa (short-text model, ../models/whyfake_xlmr_short)  -> P_model(real)
               --> (2) evidence.gather(): Google Fact Check Tools API + Google News RSS
                       (debunk headlines, reliable / unreliable outlets via domain_reputation)
               --> (3) learned fusion: logistic regression over [P_model + 7 evidence features]
                       -> P(real) -> verdict (>= 0.50 real) + confidence (same bands as before)

The fusion weights are LEARNED from the dev set (120 labelled items) and stored in
data/fusion_params.json (exported from fusion_eval.py); no hand-written if-else rules decide
the verdict. Every feature's push on the decision (weight x standardised value) is returned,
so the page can show WHY.

Light mode (no PyTorch, e.g. the 512 MB Render instance, or WHYFAKE_LIGHT=1): the XLM-R step is
skipped and the evidence-only fusion (same dev set, same procedure) is used. The page says so.
"""
import json, math, os, re, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
MODEL_DIR = os.environ.get("WHYFAKE_XLMR_DIR", os.path.join(PROJECT_DIR, "models", "whyfake_xlmr_short"))
# Small copy of the SAME model for free hosting (shrink_model.py, finalize_onnx.py, try_nbits.py, install_w8.py):
# vocabulary rows our English and Bangla text never uses removed (250,002 -> 31,008), ONNX export, 8-bit weight-only
# quantisation (MatMulNBits; the arithmetic stays float32). Identical verdicts to the original on dev (120/120) and
# fresh (60/60); mean |dP| 0.005; ~210 MB RAM. Used first when present; needs only onnxruntime + tokenizers (no PyTorch).
# On GitHub the file is stored as model.onnx.part00, part01 ... (< 100 MB each) and joined here on first start.
ONNX_DIR = os.environ.get("WHYFAKE_ONNX_DIR", os.path.join(PROJECT_DIR, "models", "whyfake_xlmr_short_onnx"))


def _join_parts(path):
    if os.path.exists(path):
        return
    parts = sorted(f for f in os.listdir(os.path.dirname(path)) if f.startswith(os.path.basename(path) + ".part"))
    if parts:
        with open(path + ".tmp", "wb") as out:
            for f in parts:
                with open(os.path.join(os.path.dirname(path), f), "rb") as src:
                    out.write(src.read())
        os.replace(path + ".tmp", path)
PARAMS = json.load(open(os.path.join(HERE, "data", "fusion_params.json"), encoding="utf-8"))

import evidence  # noqa: E402

FEATURE_TEXT = {
    "p_xlmr": ("Language model (XLM-RoBERTa)", "ল্যাঙ্গুয়েজ মডেল (XLM-RoBERTa)"),
    "fc_vote": ("Fact-checker rating of a matching claim", "মিলে যাওয়া দাবির ফ্যাক্টচেক রেটিং"),
    "fc_n_match": ("Number of matching fact-checks", "মিলে যাওয়া ফ্যাক্টচেকের সংখ্যা"),
    "fc_best_sim": ("Closeness to an already fact-checked claim", "আগে ফ্যাক্টচেক হওয়া দাবির সঙ্গে মিল"),
    "co_n_reliable": ("Reliable outlets reporting the same story", "একই খবর প্রকাশকারী নির্ভরযোগ্য সংবাদমাধ্যম"),
    "co_n_unreliable": ("Low-quality outlets reporting it", "নিম্নমানের সংবাদমাধ্যমে প্রকাশ"),
    "co_n_debunks": ("News headlines calling it false / fake", "খবরের শিরোনামে মিথ্যা/ভুয়া বলা হয়েছে"),
    "co_best_sim": ("How closely news headlines match the text", "খবরের শিরোনামের সঙ্গে লেখার মিল"),
}

_lock = threading.Lock()
_xlmr = None          # (tokenizer, model) once loaded; False if unavailable
_xlmr_error = ""


def light_mode():
    return os.environ.get("WHYFAKE_LIGHT") == "1"


def _load_xlmr():
    """Load the transformer once (about 2-4 s on a laptop CPU). Returns (tok, model) or None."""
    global _xlmr, _xlmr_error
    if _xlmr is not None:
        return _xlmr or None
    with _lock:
        if _xlmr is not None:
            return _xlmr or None
        if light_mode():
            _xlmr, _xlmr_error = False, "light mode (WHYFAKE_LIGHT=1)"
            return None
        onnx_file = os.path.join(ONNX_DIR, "model.onnx")
        if os.path.isdir(ONNX_DIR):
            try:
                _join_parts(onnx_file)
            except Exception as e:
                _xlmr_error = f"joining model parts failed: {e}. "
        if os.path.exists(onnx_file) and os.environ.get("WHYFAKE_BACKEND", "onnx") == "onnx":
            try:
                import numpy as np
                import onnxruntime as ort
                from tokenizers import Tokenizer
                tk = Tokenizer.from_file(os.path.join(ONNX_DIR, "tokenizer.json"))
                tk.enable_truncation(128)
                so = ort.SessionOptions()
                so.intra_op_num_threads = int(os.environ.get("WHYFAKE_THREADS", "1"))
                so.inter_op_num_threads = 1
                # memory: no arena, basic optimisations only (ENABLE_ALL folds fp16->fp32 casts = a second full copy)
                so.enable_cpu_mem_arena = False
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                sess = ort.InferenceSession(onnx_file, so, providers=["CPUExecutionProvider"])
                _xlmr = ("onnx", tk, sess, np.load(os.path.join(ONNX_DIR, "id_map.npy")))
                return _xlmr
            except Exception as e:
                _xlmr_error = f"ONNX: {type(e).__name__}: {str(e)[:120]}; trying PyTorch. "
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
            tok = AutoTokenizer.from_pretrained(MODEL_DIR)
            mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
            _xlmr = ("torch", tok, mdl, None)
        except Exception as e:  # no torch / no model folder -> light mode
            _xlmr, _xlmr_error = False, _xlmr_error + f"{type(e).__name__}: {str(e)[:160]}"
        return _xlmr or None


def status():
    m = _load_xlmr()
    return {"engine": "fusion" if m else "evidence_only", "xlmr_loaded": bool(m), "xlmr_backend": m[0] if m else None,
            "xlmr_dir": os.path.basename(ONNX_DIR if m and m[0] == "onnx" else MODEL_DIR),
            "xlmr_note": _xlmr_error, "factcheck_api_key": bool(evidence._key()), "rated_domains": evidence_rated()}


def evidence_rated():
    try:
        from domain_reputation import N_RATED
        return N_RATED
    except Exception:
        return None


def p_model(text):
    m = _load_xlmr()
    if not m:
        return None
    if m[0] == "onnx":
        import numpy as np
        _, tk, sess, idm = m
        e = tk.encode(text)
        ids = idm[np.array([e.ids])].astype(np.int64)
        lg = sess.run(["logits"], {"input_ids": ids, "attention_mask": np.array([e.attention_mask], dtype=np.int64)})[0][0]
        z = np.exp(lg - lg.max())
        return float(z[1] / z.sum())
    import torch
    _, tok, mdl, _ = m
    enc = tok([text], truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        return float(torch.softmax(mdl(**enc).logits, -1)[0, 1])


def claim_text(title, body):
    """What the models read: headline + first sentence for an article, else the start of the pasted text.
    (Both models were trained / evaluated on headline- and claim-length text.)"""
    body = re.sub(r"\s+", " ", body or "").strip()
    first = re.split(r"(?<=[.!?।])\s+", body, maxsplit=1)[0][:300] if body else ""
    if title and title.strip():
        return f"{title.strip()}. {first}".strip() if first and first not in title else title.strip()
    return body[:400]


def _features(ev, p):
    fc, co = ev["fact_check"], ev["corroboration"]
    f = {"fc_vote": fc.get("vote", 0) or 0, "fc_n_match": fc.get("n_match", 0) or 0, "fc_best_sim": fc.get("best_similarity", 0) or 0,
         "co_n_reliable": co.get("n_reliable_outlets", 0) or 0, "co_n_unreliable": co.get("n_unreliable_outlets", 0) or 0,
         "co_n_debunks": co.get("n_debunks", 0) or 0, "co_best_sim": co.get("best_similarity", 0) or 0}
    if p is not None:
        f["p_xlmr"] = p
    return f


def _fuse(feats, which):
    P = PARAMS[which]
    pushes, s = [], P["intercept"]
    for name, mu, sd, w in zip(P["features"], P["mean"], P["scale"], P["coef"]):
        z = (feats[name] - mu) / sd if sd else 0.0
        s += w * z
        pushes.append({"feature": name, "value": round(float(feats[name]), 3), "push": round(w * z, 3),
                       "label": FEATURE_TEXT[name][0], "label_bn": FEATURE_TEXT[name][1]})
    pushes.sort(key=lambda x: -abs(x["push"]))
    return 1 / (1 + math.exp(-s)), pushes


def check(title, body, url_domain=None):
    """Full decision for one input. url_domain: the link's own site, left out of the news check
    (we ask whether OTHER outlets report it)."""
    t0 = time.perf_counter()
    text = claim_text(title, body)
    p = p_model(text)
    t1 = time.perf_counter()
    ev = evidence.gather(text, url_domain=url_domain)
    feats = _features(ev, p)
    fc, co = ev["fact_check"], ev["corroboration"]
    if co.get("ok"):
        which = "full" if p is not None else "evidence_only"
        p_real, pushes = _fuse(feats, which)
    elif p is not None:      # news search unreachable: missing evidence must not count as "no coverage"
        which, p_real, pushes = "model_only", p, [{"feature": "p_xlmr", "value": round(p, 3), "push": None,
                                                   "label": FEATURE_TEXT["p_xlmr"][0], "label_bn": FEATURE_TEXT["p_xlmr"][1]}]
    else:                    # light mode and no news search -> no fusion verdict
        which, p_real, pushes = "unavailable", None, []
    # No fact-check, no matching news story and no debunk: there is no evidence either way, and the fused score then
    # rests on "nobody reports it" + the language model. The page shows "Unverified" instead of a confident verdict.
    unverified = bool(fc.get("ok") and co.get("ok") and not fc.get("n_match") and not co.get("n_matching") and not co.get("n_debunks"))
    return {
        "engine": which, "claim": text, "unverified": unverified, "p_real": None if p_real is None else round(p_real, 4), "p_model": None if p is None else round(p, 4),
        "features": feats, "pushes": pushes,
        "fact_check": {"ok": fc.get("ok"), "error": fc.get("error"), "query": fc.get("query"), "n_match": fc.get("n_match", 0),
                       "vote": fc.get("vote", 0), "matches": [m for m in fc.get("matches", []) if m.get("similarity", 0) >= 0.35][:3]},
        "news": {"ok": co.get("ok"), "error": co.get("error"), "query": co.get("query"), "queries": co.get("queries"), "n_results": co.get("n_results", 0),
                 "n_matching": co.get("n_matching", 0), "n_reliable": co.get("n_reliable_outlets", 0), "n_unreliable": co.get("n_unreliable_outlets", 0),
                 "n_debunks": co.get("n_debunks", 0), "items": co.get("items", [])[:5], "debunks": co.get("debunk_items", [])[:3],
                 "excluded_domain": url_domain},
        "model_ms": round((t1 - t0) * 1000), "evidence_ms": ev.get("evidence_ms"),
    }
