# XLM-R (the deployed ONNX copy) and old TF-IDF scores for the new item sets. Usage: python score_v5.py dev_extra | test2
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, "whyfake_app")); os.chdir(ROOT)
import pipeline
which = sys.argv[1]
path, pre = {"dev_extra": ("data/dev_extra_2026.csv", "devx"), "test2": ("data/fresh_test2_2026.csv", "t2")}[which]
f = pd.read_csv(path); out = []
import app as old   # old TF-IDF + LR models used by the app (v2 for English, bangla for Bangla), as in score_models.py
for i, r in f.iterrows():
    t = str(r.text); p = pipeline.p_model(t)
    res = old.classify("bangla" if r.lang == "bn" else "v2", "", t)
    old_p = None if res.get("real_conf") is None else res["real_conf"] / 100
    out.append({"id": f"{pre}_{i:03d}", "p_real_xlmr_short": p, "p_real_old": old_p})
    print(i + 1, len(f), round(p, 3), old_p, flush=True)
os.makedirs("results/revision/v5", exist_ok=True)
pd.DataFrame(out).to_csv(f"results/revision/v5/scores_{which}.csv", index=False); print("DONE")
