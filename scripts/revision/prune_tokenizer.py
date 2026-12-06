# Prunes tokenizer.json to the same 31,008 pieces the model keeps, so ids come out already remapped (no id_map needed).
# Check: on every dev + fresh text and 20,000 training texts, new ids must equal id_map[original ids]; then model
# verdicts must be unchanged; then memory of the full app is measured the way Render starts it (wsgi order).
import json, os, shutil, subprocess, sys, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
D = "models/whyfake_xlmr_short_onnx"; src = os.path.join(D, "tokenizer.json")
idm = np.load(os.path.join(D, "id_map.npy")); unk_new = int(idm[3])
shutil.copy(src, os.path.join(D, "tokenizer_full.json.bak"))
tj = json.load(open(src, encoding="utf-8")); vocab = tj["model"]["vocab"]; V = len(vocab)
seen_new = {}
for old in range(V):
    n = int(idm[old])
    if n != unk_new or old == 3: seen_new.setdefault(n, old)
order = [seen_new[n] for n in range(max(seen_new) + 1)]
assert order[:4] == [0, 1, 2, 3], order[:4]
tj["model"]["vocab"] = [vocab[o] for o in order]; tj["model"]["unk_id"] = 3
for t in tj.get("added_tokens", []):
    t["id"] = int(idm[t["id"]]) if int(idm[t["id"]]) != unk_new or t["id"] == 3 else t["id"]
pp = tj.get("post_processor") or {}
for k, v in (pp.get("special_tokens") or {}).items(): v["ids"] = [int(idm[i]) for i in v["ids"]]
new = os.path.join(D, "tokenizer_small.json"); json.dump(tj, open(new, "w", encoding="utf-8"), ensure_ascii=False)
from tokenizers import Tokenizer
full = Tokenizer.from_file(os.path.join(D, "tokenizer_full.json.bak")); small = Tokenizer.from_file(new)
texts = pd.concat([pd.read_csv("results/revision/scores_dev.csv").text, pd.read_csv("results/revision/scores_fresh.csv").text,
                   pd.read_csv("training/train_short.csv").text.sample(20000, random_state=1)]).astype(str).tolist()
bad = 0
for t in texts:
    a = idm[np.array(full.encode(t).ids)]; b = np.array(small.encode(t).ids)
    if len(a) != len(b) or (a != b).any(): bad += 1
print("texts checked", len(texts), "different tokenisations", bad, flush=True)
if bad == 0:
    shutil.move(new, src); np.save(os.path.join(D, "id_map.npy"), np.arange(len(order), dtype=np.int32))   # identity map: ids already remapped
    print("installed small tokenizer", round(os.path.getsize(src) / 1e6, 1), "MB", flush=True)
else:
    print("NOT installed (tokenisation changed)", flush=True)
code = r'''
import os, sys, time, json, psutil, pandas as pd
sys.path.insert(0, "whyfake_app"); p = psutil.Process()
import pipeline; st = pipeline.status(); m1 = p.memory_info().rss
d = pd.concat([pd.read_csv("results/revision/scores_dev.csv"), pd.read_csv("results/revision/scores_fresh.csv")])
same = sum((pipeline.p_model(str(t)) >= .5) == (o >= .5) for t, o in zip(d.text, d.p_real_xlmr_short))
import app as A
m2 = p.memory_info().rss; c = A.app.test_client()
for x in ["MPs are getting a £500 winter fuel allowance this year.", "সুন্দরবনে নিখোঁজ পর্যটকের ১৮ ঘণ্টা পর মরদেহ উদ্ধার"]:
    j = c.post("/api/predict", json={"text": x}).get_json(); print(j["verdict"], j.get("real_conf"), j["evidence"]["engine"], j["evidence"]["p_model"], flush=True)
print(json.dumps({"backend": st.get("xlmr_backend"), "same_verdict_dev_fresh": f"{same}/{len(d)}", "after_model_mb": round(m1/1e6), "after_app_mb": round(m2/1e6),
                  "after_checks_mb": round(p.memory_info().rss/1e6), "peak_mb": round(getattr(p.memory_info(), "peak_wset", 0)/1e6)}))
'''
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT); print(r.stdout[-1500:], r.stderr[-800:] if r.returncode else ""); print("DONE")
