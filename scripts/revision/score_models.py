# Scores the dev and fresh sets with (a) the new XLM-RoBERTa model and (b) the old TF-IDF + LR models used by the app
# (v2 for English, bangla for Bangla). Output: results/revision/scores_{dev,fresh}.csv
import os, sys, time
import pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, "whyfake_app"))
MD = os.path.join(ROOT, "models", "whyfake_xlmr")
tok = AutoTokenizer.from_pretrained(MD)
model = AutoModelForSequenceClassification.from_pretrained(MD, torch_dtype=torch.float32).eval()
print("XLM-R loaded", model.config.id2label, flush=True)
import app as old
def xlmr(texts, bs=8):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=256, padding=True, return_tensors="pt")
        with torch.no_grad(): out += torch.softmax(model(**enc).logits, -1)[:, 1].tolist()
    return out
for which in ["dev", "fresh"]:
    d = pd.read_csv(f"results/revision/evidence_{which}.csv")
    t0 = time.time(); d["p_real_xlmr"] = xlmr(d.text.astype(str).tolist()); dt = (time.time() - t0) / len(d)
    po = []
    for _, r in d.iterrows():
        res = old.classify("bangla" if r.lang == "bn" else "v2", "", str(r.text))
        po.append(None if res.get("real_conf") is None else res["real_conf"] / 100)
    d["p_real_old"] = po
    d.drop(columns=["evidence_json"]).to_csv(f"results/revision/scores_{which}.csv", index=False)
    for name, col in [("xlmr", "p_real_xlmr"), ("old", "p_real_old")]:
        acc = ((d[col].fillna(0.5) >= 0.5).astype(int) == d.label).mean()
        print(which, name, "accuracy", round(acc * 100, 1), flush=True)
    print(which, "xlmr seconds/item", round(dt, 3), flush=True)
print("DONE")
