# Installs the fp16 ONNX copy (identical verdicts to the original on dev 120/120 and fresh 60/60) as
# models/whyfake_xlmr_short_onnx/, splits model.onnx into <95 MB parts for GitHub, cleans up, then measures
# the memory of the FULL app (Flask + old models + ONNX transformer, no PyTorch) in a fresh process.
import json, os, shutil, subprocess, sys
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
SRC = "models/whyfake_xlmr_short_int8"; DST = "models/whyfake_xlmr_short_onnx"; os.makedirs(DST, exist_ok=True)
shutil.copy(os.path.join(SRC, "variants", "fp16.onnx"), os.path.join(DST, "model.onnx"))
for f in ["id_map.npy", "tokenizer.json", "tokenizer_config.json"]: shutil.copy(os.path.join(SRC, f), DST)
shutil.copy(os.path.join(SRC, "variants.csv"), os.path.join(DST, "compression_variants.csv"))
rep = json.load(open(os.path.join(SRC, "report.json")))
v = pd.read_csv(os.path.join(SRC, "variants.csv")); fp = v[(v.variant == "fp16") & (v.opt == "basic")].iloc[0].to_dict()
json.dump({"method": "vocabulary pruning (250,002 -> %d tokens seen in our EN+BN corpora; unseen -> <unk>) + ONNX export + float16 weights" % rep["kept_vocab"],
           "pruning_check_max_abs_dp": {"dev": rep["dev_max_abs_diff_pruned"], "fresh": rep["fresh_max_abs_diff_pruned"]},
           "fp16_vs_original": fp, "int8_rejected": "dynamic int8 changed 12-15 of 120 dev verdicts (see compression_variants.csv)"},
          open(os.path.join(DST, "report.json"), "w"), indent=1)
# split for GitHub (<100 MB per file); pipeline.py joins the parts on first start
data = open(os.path.join(DST, "model.onnx"), "rb").read(); n = 90_000_000
for i in range(0, len(data), n):
    open(os.path.join(DST, f"model.onnx.part{i // n:02d}"), "wb").write(data[i:i + n])
print("parts", [f for f in sorted(os.listdir(DST)) if ".part" in f], flush=True)
shutil.rmtree(SRC)   # int8 attempt + variants (all numbers kept in compression_variants.csv / report.json)
for w in ["dev", "fresh"]:
    p = f"results/revision/scores_{w}.csv"; d = pd.read_csv(p)
    if "p_real_xlmr_short_int8" in d: d.drop(columns=["p_real_xlmr_short_int8"]).to_csv(p, index=False)
code = r'''
import os, sys, time, json, psutil
os.environ["WHYFAKE_BACKEND"] = "onnx"
sys.path.insert(0, "whyfake_app"); p = psutil.Process()
import app as A
st = A.pipeline.status(); m1 = p.memory_info().rss
c = A.app.test_client(); t = time.time()
for x in ["MPs are getting a £500 winter fuel allowance this year.", "Surfer dies in shark attack in eastern Australia", "সুন্দরবনে নিখোঁজ পর্যটকের ১৮ ঘণ্টা পর মরদেহ উদ্ধার"]:
    j = c.post("/api/predict", json={"text": x}).get_json(); print(j["verdict"], j.get("real_conf"), j["evidence"]["engine"], j["evidence"]["p_model"], flush=True)
print(json.dumps({"backend": st.get("xlmr_backend"), "torch_imported": "torch" in sys.modules, "rss_after_load_mb": round(m1/1e6),
                  "rss_after_3_checks_mb": round(p.memory_info().rss/1e6), "peak_mb": round(getattr(p.memory_info(), "peak_wset", 0)/1e6), "s_per_check": round((time.time()-t)/3, 2)}))
'''
print(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT).stdout[-1500:])
print("DONE")
