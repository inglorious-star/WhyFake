# Weight-only block quantisation (ORT MatMulNBits): activations stay float32, only stored weights are 8- or 4-bit.
# Starting point: the pruned fp32 export (re-created from the fp16 file). Selection by fidelity on DEV + app memory.
import gc, json, os, subprocess, sys, time, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
D = "models/whyfake_xlmr_short_onnx"; W = os.path.join(D, "nbits"); os.makedirs(W, exist_ok=True)
import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16
m16 = onnx.load(os.path.join(D, "model.onnx"))
# fp16 -> fp32 (exact for fp16 values): convert initializers back
from onnx import numpy_helper
for init in m16.graph.initializer:
    if init.data_type == onnx.TensorProto.FLOAT16:
        init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init).astype(np.float32), init.name))
for node in m16.graph.node:
    for a in node.attribute:
        if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == onnx.TensorProto.FLOAT16:
            a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
    if node.op_type == "Cast":
        for a in node.attribute:
            if a.name == "to" and a.i == onnx.TensorProto.FLOAT16: a.i = onnx.TensorProto.FLOAT
for vi in list(m16.graph.value_info) + list(m16.graph.input) + list(m16.graph.output):
    if vi.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16: vi.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
fp32 = os.path.join(W, "fp32.onnx"); onnx.save(m16, fp32); del m16
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
out = {}
for bits, bs in [(8, 32), (4, 32)]:
    try:
        q = MatMulNBitsQuantizer(onnx.load(fp32), bits=bits, block_size=bs, is_symmetric=True) if "bits" in MatMulNBitsQuantizer.__init__.__code__.co_varnames else None
        if q is None: print("this onnxruntime has no 'bits' option; trying 4-bit only", flush=True); q = MatMulNBitsQuantizer(onnx.load(fp32), block_size=bs, is_symmetric=True)
        q.process(); p = os.path.join(W, f"w{bits}.onnx"); q.model.save_model_to_file(p, use_external_data_format=False); out[bits] = p
        print("made", p, round(os.path.getsize(p) / 1e6, 1), "MB", flush=True)
    except Exception as e:
        print(bits, "FAILED", type(e).__name__, str(e)[:300], flush=True)
import onnxruntime as ort
from tokenizers import Tokenizer
tk = Tokenizer.from_file(os.path.join(D, "tokenizer.json")); tk.enable_truncation(128); idm = np.load(os.path.join(D, "id_map.npy"))
dev = pd.read_csv("results/revision/scores_dev.csv"); fr = pd.read_csv("results/revision/scores_fresh.csv")
def score(sess, texts):
    r = []
    for t in texts:
        e = tk.encode(t); lg = sess.run(["logits"], {"input_ids": idm[np.array([e.ids])].astype(np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64)})[0][0]
        z = np.exp(lg - lg.max()); r.append(z[1] / z.sum())
    return np.array(r)
rows = []
for bits, p in out.items():
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.enable_cpu_mem_arena = False; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    pd_ = score(s, dev.text.astype(str).tolist()); pf = score(s, fr.text.astype(str).tolist())
    r = {"bits": bits, "file_mb": round(os.path.getsize(p) / 1e6, 1), "dev_mean_abs_dp": round(float(np.abs(pd_ - dev.p_real_xlmr_short).mean()), 4),
         "dev_same_verdict": int(((pd_ >= .5) == (dev.p_real_xlmr_short >= .5)).sum()), "fresh_mean_abs_dp": round(float(np.abs(pf - fr.p_real_xlmr_short).mean()), 4),
         "fresh_same_verdict": int(((pf >= .5) == (fr.p_real_xlmr_short >= .5)).sum()), "fresh_acc": round(float(((pf >= .5) == fr.label).mean() * 100), 1)}
    del s; gc.collect()
    code = f'''
import os, sys, psutil, numpy as np, onnxruntime as ort
p = psutil.Process(); m0 = p.memory_info().rss
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.enable_cpu_mem_arena = False; so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
s = ort.InferenceSession(r"{p}", so, providers=["CPUExecutionProvider"])
s.run(["logits"], {{"input_ids": np.array([[0, 100, 200, 2]], dtype=np.int64), "attention_mask": np.ones((1, 4), dtype=np.int64)}})
print(round((p.memory_info().rss - m0) / 1e6), round(getattr(p.memory_info(), "peak_wset", 0) / 1e6))'''
    mem = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.split()
    r["model_rss_mb"], r["process_peak_mb"] = (int(mem[0]), int(mem[1])) if len(mem) == 2 else (None, None)
    rows.append(r); print(json.dumps(r), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(D, "nbits_variants.csv"), index=False); print("DONE")
