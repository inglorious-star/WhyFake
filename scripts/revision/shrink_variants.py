# Compares compression settings of the pruned model. Selection = FIDELITY to the original model on the DEV set
# (mean |dP| and same-verdict rate), plus memory after load; not accuracy against labels.
import gc, json, os, sys, time, numpy as np, pandas as pd, psutil, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
SRC = "models/whyfake_xlmr_short"; OUT = "models/whyfake_xlmr_short_int8"; W = os.path.join(OUT, "variants"); os.makedirs(W, exist_ok=True)
tok = AutoTokenizer.from_pretrained(SRC); id_map = np.load(os.path.join(OUT, "id_map.npy")); keep = np.where(np.bincount(id_map, minlength=id_map.max() + 1) > 0)[0]
kept_old = np.where(id_map[np.arange(len(id_map))] >= 0)[0]
model = AutoModelForSequenceClassification.from_pretrained(SRC, dtype=torch.float32).eval()
# rebuild pruned embedding (same as shrink_model.py)
old_ids = np.full(id_map.max() + 1, -1); 
for o, n in enumerate(id_map):
    if old_ids[n] == -1 or o == tok.unk_token_id: old_ids[n] = o if (old_ids[n] == -1 or o == tok.unk_token_id) else old_ids[n]
emb = model.roberta.embeddings.word_embeddings
new = torch.nn.Embedding(len(old_ids), emb.embedding_dim, padding_idx=1); new.weight.data = emb.weight.data[torch.tensor(old_ids)].clone()
model.roberta.embeddings.word_embeddings = new; model.config.vocab_size = len(old_ids)
def enc(b):
    e = tok(b, truncation=True, max_length=128, padding=True, return_tensors="np"); return id_map[e["input_ids"]].astype(np.int64), e["attention_mask"].astype(np.int64)
class Wr(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits
fp32 = os.path.join(W, "fp32.onnx"); ids, am = enc(["example headline for export", "a second one"])
torch.onnx.export(Wr(model), (torch.tensor(ids), torch.tensor(am)), fp32, dynamo=False, input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  opset_version=17, dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}})
dev = pd.read_csv("results/revision/scores_dev.csv"); fr = pd.read_csv("results/revision/scores_fresh.csv")
from onnxruntime.quantization import quantize_dynamic, QuantType
import onnxruntime as ort
V = {}
V["int8_matmul_perchannel"] = lambda p: quantize_dynamic(fp32, p, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True)
V["int8_matmul_perchannel_reduced"] = lambda p: quantize_dynamic(fp32, p, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True, reduce_range=True)
V["uint8_matmul_perchannel"] = lambda p: quantize_dynamic(fp32, p, weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul"], per_channel=True)
def fp16(p):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m = onnx.load(fp32); onnx.save(convert_float_to_float16(m, keep_io_types=True), p)
V["fp16"] = fp16
V["fp32_pruned"] = lambda p: __import__("shutil").copy(fp32, p)
res = []
for name, make in V.items():
    p = os.path.join(W, name + ".onnx")
    try: make(p)
    except Exception as e: print(name, "FAILED", e, flush=True); continue
    for lvl_name, lvl in [("basic", ort.GraphOptimizationLevel.ORT_ENABLE_BASIC), ("none", ort.GraphOptimizationLevel.ORT_DISABLE_ALL)]:
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.graph_optimization_level = lvl; so.enable_cpu_mem_arena = False
        gc.collect(); m0 = psutil.Process().memory_info().rss
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]); m1 = psutil.Process().memory_info().rss
        def run(texts):
            out = []
            for i in range(0, len(texts), 16):
                a, b = enc(texts[i:i + 16]); lg = s.run(["logits"], {"input_ids": a, "attention_mask": b})[0]
                e = np.exp(lg - lg.max(1, keepdims=True)); out += (e[:, 1] / e.sum(1)).tolist()
            return np.array(out)
        t0 = time.time(); pd_ = run(dev.text.astype(str).tolist()); ms = (time.time() - t0) / len(dev) * 1000; pf = run(fr.text.astype(str).tolist())
        r = {"variant": name, "opt": lvl_name, "file_mb": round(os.path.getsize(p) / 1e6, 1), "session_mb": round((m1 - m0) / 1e6),
             "dev_mean_abs_dp": round(float(np.abs(pd_ - dev.p_real_xlmr_short).mean()), 4), "dev_same_verdict": int(((pd_ >= .5) == (dev.p_real_xlmr_short >= .5)).sum()),
             "fresh_mean_abs_dp": round(float(np.abs(pf - fr.p_real_xlmr_short).mean()), 4), "fresh_same_verdict": int(((pf >= .5) == (fr.p_real_xlmr_short >= .5)).sum()),
             "dev_acc": round(float(((pd_ >= .5) == dev.label).mean() * 100), 1), "fresh_acc": round(float(((pf >= .5) == fr.label).mean() * 100), 1), "ms_item_dev": round(ms, 1)}
        res.append(r); print(json.dumps(r), flush=True); del s; gc.collect()
pd.DataFrame(res).to_csv(os.path.join(OUT, "variants.csv"), index=False); print("DONE")
