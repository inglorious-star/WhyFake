# Shrinks the trained short-text XLM-R (models/whyfake_xlmr_short) for free hosting, WITHOUT retraining:
#  1) vocabulary pruning: keep only the token rows that occur in our English+Bangla corpora (+ special tokens);
#     ids are remapped through id_map.npy (unseen tokens -> <unk>). Special ids 0-3 keep their ids (pad=1 matters
#     for RoBERTa position ids).
#  2) export to ONNX, 3) dynamic int8 quantisation (onnxruntime).
# Checks: pruned-torch vs original-torch (should be identical on our texts) and int8-ONNX vs original on dev + fresh.
# Output: models/whyfake_xlmr_short_int8/ {model.onnx, id_map.npy, tokenizer.json, tokenizer_config.json, report.json}
import json, os, shutil, sys, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
SRC = "models/whyfake_xlmr_short"; OUT = "models/whyfake_xlmr_short_int8"; os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(SRC)
model = AutoModelForSequenceClassification.from_pretrained(SRC, dtype=torch.float32).eval()
V = model.config.vocab_size; print("original vocab", V, flush=True)
# 1. token ids used by our corpora
texts = []
for f in ["training/train_short.csv", "training/train_mix.csv", "results/revision/scores_dev.csv", "results/revision/scores_fresh.csv"]:
    texts += pd.read_csv(f, usecols=["text"]).text.astype(str).tolist()
cnt = np.zeros(V, dtype=np.int64)
for i in range(0, len(texts), 2000):
    for ids in tok(texts[i:i + 2000], add_special_tokens=True, truncation=False)["input_ids"]:
        np.add.at(cnt, ids, 1)
keep = np.where(cnt > 0)[0]
keep = np.union1d(keep, np.array(sorted(set(tok.all_special_ids) | {0, 1, 2, 3})))
print("texts", len(texts), "kept tokens", len(keep), flush=True)
id_map = np.full(V, int(np.where(keep == tok.unk_token_id)[0][0]), dtype=np.int32)
id_map[keep] = np.arange(len(keep), dtype=np.int32)
assert all(id_map[i] == i for i in (0, 1, 2, 3)), "special ids must keep their position"
# 2. pruned torch model
emb = model.roberta.embeddings.word_embeddings
new = torch.nn.Embedding(len(keep), emb.embedding_dim, padding_idx=1)
new.weight.data = emb.weight.data[torch.tensor(keep)].clone()
model.roberta.embeddings.word_embeddings = new; model.config.vocab_size = len(keep)
orig = AutoModelForSequenceClassification.from_pretrained(SRC, dtype=torch.float32).eval()
def enc(batch):
    e = tok(batch, truncation=True, max_length=128, padding=True, return_tensors="np")
    return e["input_ids"].astype(np.int64), e["attention_mask"].astype(np.int64)
def p_torch(m, texts, remap):
    out = []
    for i in range(0, len(texts), 16):
        ids, am = enc(texts[i:i + 16])
        if remap: ids = id_map[ids].astype(np.int64)
        with torch.no_grad(): out += torch.softmax(m(input_ids=torch.tensor(ids), attention_mask=torch.tensor(am)).logits, -1)[:, 1].tolist()
    return np.array(out)
sets = {w: pd.read_csv(f"results/revision/scores_{w}.csv") for w in ["dev", "fresh"]}
rep = {"original_vocab": int(V), "kept_vocab": int(len(keep)), "corpus_texts": len(texts)}
for w, d in sets.items():
    t = d.text.astype(str).tolist(); po = p_torch(orig, t, False); pp = p_torch(model, t, True)
    rep[f"{w}_max_abs_diff_pruned"] = float(np.abs(po - pp).max()); d["p_orig"] = po
    print(w, "pruned vs original max |dp| =", rep[f"{w}_max_abs_diff_pruned"], flush=True)
del orig
# 3. ONNX export + int8
fp32 = os.path.join(OUT, "model_fp32.onnx"); q8 = os.path.join(OUT, "model.onnx")
ids, am = enc(["example headline for export", "a second one"]); ids = id_map[ids].astype(np.int64)
kw = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"], opset_version=17,
          dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}})
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits
try:
    torch.onnx.export(W(model), (torch.tensor(ids), torch.tensor(am)), fp32, dynamo=False, **kw)
except TypeError:
    torch.onnx.export(W(model), (torch.tensor(ids), torch.tensor(am)), fp32, **kw)
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(fp32, q8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
import onnxruntime as ort
sess = ort.InferenceSession(q8, providers=["CPUExecutionProvider"])
def p_onnx(texts):
    out = []
    for i in range(0, len(texts), 16):
        ids, am = enc(texts[i:i + 16]); ids = id_map[ids].astype(np.int64)
        lg = sess.run(["logits"], {"input_ids": ids, "attention_mask": am})[0]
        e = np.exp(lg - lg.max(1, keepdims=True)); out += (e[:, 1] / e.sum(1)).tolist()
    return np.array(out)
for w, d in sets.items():
    t0 = time.time(); pq = p_onnx(d.text.astype(str).tolist()); ms = (time.time() - t0) / len(d) * 1000
    same = int(((pq >= .5) == (d.p_orig >= .5)).sum())
    rep[w] = {"max_abs_diff_int8": float(np.abs(pq - d.p_orig).max()), "mean_abs_diff_int8": float(np.abs(pq - d.p_orig).mean()),
              "same_verdict": f"{same}/{len(d)}", "acc_original": round(float(((d.p_orig >= .5) == d.label).mean() * 100), 1),
              "acc_int8": round(float(((pq >= .5) == d.label).mean() * 100), 1), "ms_per_item": round(ms, 1)}
    d["p_real_xlmr_short_int8"] = pq; d.drop(columns=["p_orig"]).to_csv(f"results/revision/scores_{w}.csv", index=False)
    print(w, rep[w], flush=True)
np.save(os.path.join(OUT, "id_map.npy"), id_map)
for f in ["tokenizer.json", "tokenizer_config.json"]: shutil.copy(os.path.join(SRC, f), OUT)
os.remove(fp32)
rep["model_onnx_mb"] = round(os.path.getsize(q8) / 1e6, 1); rep["id_map_mb"] = round(os.path.getsize(os.path.join(OUT, "id_map.npy")) / 1e6, 1)
json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1); print(json.dumps(rep, indent=1)); print("DONE")
