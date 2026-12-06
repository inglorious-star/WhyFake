# Scores dev + fresh with the short-text XLM-R (attempt 2) and adds column p_real_xlmr_short to results/revision/scores_{dev,fresh}.csv.
# Model selection rule (decided BEFORE looking at fresh): use attempt 2 only if it beats attempt 1 on the DEV set.
import os, sys, time, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
MD = os.path.join(ROOT, "models", "whyfake_xlmr_short")
tok = AutoTokenizer.from_pretrained(MD); model = AutoModelForSequenceClassification.from_pretrained(MD, dtype=torch.float32).eval()
def score(texts, bs=16):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.no_grad(): out += torch.softmax(model(**enc).logits, -1)[:, 1].tolist()
    return out
for which in ["dev", "fresh"]:
    p = f"results/revision/scores_{which}.csv"; d = pd.read_csv(p)
    d["p_real_xlmr_short"] = score(d.text.astype(str).tolist()); d.to_csv(p, index=False)
    acc = ((d.p_real_xlmr_short >= 0.5).astype(int) == d.label).mean()
    print(which, "attempt2 accuracy", round(acc * 100, 1), "| attempt1", round((((d.p_real_xlmr >= 0.5).astype(int)) == d.label).mean() * 100, 1), flush=True)
    if which == "dev": print("dev mean P(real) by label:", d.groupby("label").p_real_xlmr_short.mean().round(3).to_dict(), flush=True)
print("DONE")
