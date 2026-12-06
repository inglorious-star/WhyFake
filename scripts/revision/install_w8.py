# Installs the 8-bit weight-only model (ORT MatMulNBits, block 32, symmetric) as models/whyfake_xlmr_short_onnx/model.onnx,
# re-splits it into <95 MB parts for GitHub, records the comparison, removes temporary files, then measures the full app
# in a fresh process the way Render will start it (wsgi.py: transformer first, then the rest of the app).
import json, os, shutil, subprocess, sys, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
D = "models/whyfake_xlmr_short_onnx"
for f in os.listdir(D):
    if f.startswith("model.onnx"): os.remove(os.path.join(D, f))
shutil.copy(os.path.join(D, "nbits", "w8.onnx"), os.path.join(D, "model.onnx"))
data = open(os.path.join(D, "model.onnx"), "rb").read(); n = 90_000_000
for i in range(0, len(data), n): open(os.path.join(D, f"model.onnx.part{i // n:02d}"), "wb").write(data[i:i + n])
rep = json.load(open(os.path.join(D, "report.json")))
nb = pd.read_csv(os.path.join(D, "nbits_variants.csv")).to_dict(orient="records")
rep["method"] = (f"vocabulary pruning (250,002 -> 31,008 tokens seen in our EN+BN corpora; unseen -> <unk>) + ONNX export + "
                 "8-bit weight-only block quantisation (onnxruntime MatMulNBits, block 32, symmetric; activations stay float32)")
rep["deployed"] = [r for r in nb if r["bits"] == 8][0]; rep["rejected"] = {"fp16": "identical verdicts but ~520 MB RAM on CPU (weights expanded to fp32)",
    "dynamic_int8": "changed 12-15 of 120 dev verdicts", "4bit": [r for r in nb if r["bits"] == 4][0]}
rep.pop("fp16_vs_original", None); rep.pop("int8_rejected", None)
json.dump(rep, open(os.path.join(D, "report.json"), "w"), indent=1)
shutil.rmtree(os.path.join(D, "nbits"))
print("files", sorted(os.listdir(D)), flush=True)
code = r'''
import os, sys, time, json, psutil
sys.path.insert(0, "whyfake_app"); p = psutil.Process()
import pipeline; st = pipeline.status(); m_model = p.memory_info().rss
import app as A
m_app = p.memory_info().rss; c = A.app.test_client(); t = time.time()
for x in ["MPs are getting a £500 winter fuel allowance this year.", "Surfer dies in shark attack in eastern Australia", "সুন্দরবনে নিখোঁজ পর্যটকের ১৮ ঘণ্টা পর মরদেহ উদ্ধার"]:
    j = c.post("/api/predict", json={"text": x}).get_json(); print(j["verdict"], j.get("real_conf"), j["evidence"]["engine"], j["evidence"]["p_model"], flush=True)
print(json.dumps({"backend": st.get("xlmr_backend"), "torch_imported": "torch" in sys.modules, "after_model_mb": round(m_model/1e6), "after_app_mb": round(m_app/1e6),
                  "after_3_checks_mb": round(p.memory_info().rss/1e6), "peak_mb": round(getattr(p.memory_info(), "peak_wset", 0)/1e6), "s_per_check": round((time.time()-t)/3, 2)}))
'''
r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-1200:], r.stderr[-800:] if r.returncode else ""); print("DONE")
