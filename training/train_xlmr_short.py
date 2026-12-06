# WhyFake XLM-R, attempt 2: trained on SHORT inputs (headline / headline + first sentence). Run in Colab: !python train_xlmr_short.py
# Same settings as attempt 1 except: short texts, max_len 128, split by article (both views of an article stay together).
import os, numpy as np, pandas as pd, torch; os.chdir('/content')
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
df = pd.read_csv('train_short.csv.gz'); print(df.shape); print(df.groupby(['lang', 'source', 'label']).size())
g = df.group.unique(); rng = np.random.default_rng(42); rng.shuffle(g)
n = len(g); tr_g, va_g = set(g[:int(.8 * n)]), set(g[int(.8 * n):int(.9 * n)])
tr = df[df.group.isin(tr_g)]; va = df[df.group.isin(va_g)]; te = df[~df.group.isin(tr_g | va_g)]
print(len(tr), len(va), len(te))
MODEL = 'xlm-roberta-base'; MAXLEN = 128
tok = AutoTokenizer.from_pretrained(MODEL)
def ds(d): return Dataset.from_pandas(d[['text', 'label']].reset_index(drop=True)).map(lambda b: tok(b['text'], truncation=True, max_length=MAXLEN), batched=True)
dtr, dva, dte = ds(tr), ds(va), ds(te)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, id2label={0: 'fake', 1: 'real'}, label2id={'fake': 0, 'real': 1})
steps = int(np.ceil(len(tr) / 32)) * 2
args = TrainingArguments(output_dir='out_short', num_train_epochs=2, per_device_train_batch_size=32, per_device_eval_batch_size=128,
    learning_rate=2e-5, warmup_steps=int(0.06 * steps), weight_decay=0.01, fp16=True, eval_strategy='epoch', save_strategy='epoch',
    load_best_model_at_end=True, metric_for_best_model='macro_f1', save_total_limit=1, logging_steps=200, report_to='none', seed=42)
def metrics(p):
    pred = p.predictions.argmax(-1); return {'accuracy': accuracy_score(p.label_ids, pred), 'macro_f1': f1_score(p.label_ids, pred, average='macro')}
trainer = Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva, data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()
out = trainer.predict(dte); te = te.copy(); te['pred'] = out.predictions.argmax(-1)
rows = []
for gname, d in [('all', te)] + list(te.groupby('lang')) + list(te.groupby('source')) + list(te.groupby('view')):
    p, r, f, _ = precision_recall_fscore_support(d.label, d.pred, average='macro', zero_division=0)
    rows.append({'group': gname, 'n': len(d), 'accuracy': round(accuracy_score(d.label, d.pred) * 100, 2), 'macro_f1': round(f * 100, 2)})
res = pd.DataFrame(rows); print(res.to_string(index=False)); res.to_csv('xlmr_short_test_results.csv', index=False)
trainer.model.half().save_pretrained('whyfake_xlmr_short'); tok.save_pretrained('whyfake_xlmr_short')
import shutil, subprocess; shutil.copy('xlmr_short_test_results.csv', 'whyfake_xlmr_short/')
subprocess.run(['zip', '-rq', 'whyfake_xlmr_short.zip', 'whyfake_xlmr_short'], check=True); print('ZIP', os.path.getsize('whyfake_xlmr_short.zip') // 1_000_000, 'MB')
