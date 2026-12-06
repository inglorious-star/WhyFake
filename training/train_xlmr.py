# WhyFake XLM-R training script (same steps as WhyFake_train_xlmr.ipynb), run in Colab: !python train_xlmr.py
import os; os.chdir('/content')
import os, pandas as pd
df = pd.read_csv('/content/train_mix.csv.gz')
print(df.shape); print(df.groupby(['lang','source','label']).size())

from sklearn.model_selection import train_test_split
df['strat'] = df['lang'] + '_' + df['label'].astype(str)
tr, tmp = train_test_split(df, test_size=0.2, stratify=df['strat'], random_state=42)
va, te = train_test_split(tmp, test_size=0.5, stratify=tmp['strat'], random_state=42)
print(len(tr), len(va), len(te))
import numpy as np, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
MODEL = 'xlm-roberta-base'; MAXLEN = 256
tok = AutoTokenizer.from_pretrained(MODEL)
def enc(b): return tok(b['text'], truncation=True, max_length=MAXLEN)
def ds(d): return Dataset.from_pandas(d[['text','label']].reset_index(drop=True)).map(enc, batched=True)
dtr, dva, dte = ds(tr), ds(va), ds(te)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, id2label={0:'fake',1:'real'}, label2id={'fake':0,'real':1})
def metrics(p):
    pred = p.predictions.argmax(-1); y = p.label_ids
    return {'accuracy': accuracy_score(y, pred), 'macro_f1': f1_score(y, pred, average='macro')}
args = TrainingArguments(output_dir='out', num_train_epochs=2, per_device_train_batch_size=16, per_device_eval_batch_size=64,
    learning_rate=2e-5, warmup_steps=234, weight_decay=0.01, fp16=True, eval_strategy='epoch', save_strategy='epoch',
    load_best_model_at_end=True, metric_for_best_model='macro_f1', save_total_limit=1, logging_steps=100, report_to='none', seed=42)
trainer = Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva, data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()
out = trainer.predict(dte)
te = te.copy(); te['pred'] = out.predictions.argmax(-1)
te['p_real'] = torch.softmax(torch.tensor(out.predictions), -1)[:,1].numpy()
rows = []
for g, d in [('all', te)] + list(te.groupby('lang')) + list(te.groupby('source')):
    p, r, f, _ = precision_recall_fscore_support(d.label, d.pred, average='macro', zero_division=0)
    rows.append({'group': g, 'n': len(d), 'accuracy': round(accuracy_score(d.label, d.pred)*100, 2), 'macro_precision': round(p*100, 2), 'macro_recall': round(r*100, 2), 'macro_f1': round(f*100, 2)})
res = pd.DataFrame(rows); print(res.to_string(index=False))
res.to_csv('xlmr_test_results.csv', index=False); te.to_csv('xlmr_test_predictions.csv', index=False)
model = trainer.model.half()
model.save_pretrained('whyfake_xlmr'); tok.save_pretrained('whyfake_xlmr')
import shutil, subprocess
for f in ['xlmr_test_results.csv','xlmr_test_predictions.csv']: shutil.copy(f, 'whyfake_xlmr/')
subprocess.run(['zip','-rq','whyfake_xlmr.zip','whyfake_xlmr'], check=True)
print('ZIP', os.path.getsize('whyfake_xlmr.zip')//1_000_000, 'MB')
