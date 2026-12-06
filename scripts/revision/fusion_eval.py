# Learned fusion: logistic regression over [model probability + evidence features], trained on the dev set (120),
# evaluated once on the fresh Nov-Dec 2026 set (60). Also reports each component alone (ablation).
import sys, json, pickle, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
base = sys.argv[1] if len(sys.argv) > 1 else "results/revision"
variant = sys.argv[2] if len(sys.argv) > 2 else "standard"   # standard | strict (own source left out)
dev = pd.read_csv(f"{base}/scores_dev.csv"); fr = pd.read_csv(f"{base}/scores_fresh.csv")
if variant == "strict":
    cols = ["fc_vote", "fc_n_match", "fc_best_sim", "co_n_reliable", "co_n_unreliable", "co_n_debunks", "co_best_sim"]
    dev = dev.drop(columns=cols).merge(pd.read_csv(f"{base}/evidence_dev_strict.csv")[["id"] + cols], on="id")
    fr = fr.drop(columns=cols).merge(pd.read_csv(f"{base}/evidence_fresh_strict.csv")[["id"] + cols], on="id")
EV = ["fc_vote", "fc_n_match", "fc_best_sim", "co_n_reliable", "co_n_unreliable", "co_n_debunks", "co_best_sim"]
CO = ["co_n_reliable", "co_n_unreliable", "co_n_debunks", "co_best_sim"]
FC = ["fc_vote", "fc_n_match", "fc_best_sim"]
for d in (dev, fr):
    d["p_real_old"] = d.p_real_old.fillna(0.5)
    d["p_xlmr"] = d.p_real_xlmr_short if "p_real_xlmr_short" in d else d.p_real_xlmr   # attempt 2 chosen on DEV (56.7 vs 50.8)
    for c in EV: d[c] = d[c].fillna(0)
def m(y, p):
    return {"accuracy": round(accuracy_score(y, p) * 100, 1), "macro_f1": round(f1_score(y, p, average="macro") * 100, 1),
            "fake_recall": round(recall_score(y, p, pos_label=0) * 100, 1), "real_recall": round(recall_score(y, p, pos_label=1) * 100, 1)}
systems = {
    "Old system (TF-IDF + LR)": ("prob", "p_real_old"),
    "XLM-R attempt 1 (long articles) alone": ("prob", "p_real_xlmr"),
    "XLM-R attempt 2 (short texts) alone": ("prob", "p_xlmr"),
    "Evidence only (fact-check + news)": ("fit", EV),
    "Fusion without fact-check API": ("fit", ["p_xlmr"] + CO),
    "Fusion without news corroboration": ("fit", ["p_xlmr"] + FC),
    "Full fusion (XLM-R + all evidence)": ("fit", ["p_xlmr"] + EV),
    "Full fusion + old TF-IDF score": ("fit", ["p_xlmr", "p_real_old"] + EV),
}
rows, models = [], {}
for name, (kind, feat) in systems.items():
    if kind == "prob":
        pdv = (dev[feat] >= 0.5).astype(int); pfr = (fr[feat] >= 0.5).astype(int)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
        pdv = cross_val_predict(clf, dev[feat], dev.label, cv=StratifiedKFold(5, shuffle=True, random_state=42))
        clf.fit(dev[feat], dev.label); pfr = clf.predict(fr[feat]); models[name] = (clf, feat)
    fr[f"pred::{name}"] = pfr
    r = {"system": name}
    r.update({f"dev_cv_{k}": v for k, v in m(dev.label, pdv).items() if k in ("accuracy", "macro_f1")})
    r.update({f"fresh_{k}": v for k, v in m(fr.label, pfr).items()})
    for lg in ("en", "bn"):
        s = fr.lang == lg; r[f"fresh_{lg}_acc"] = round(accuracy_score(fr.label[s], np.asarray(pfr)[s.values]) * 100, 1)
    rows.append(r)
res = pd.DataFrame(rows)
pd.set_option("display.width", 250); print(res.to_string(index=False))
res.insert(0, "evidence", variant); res.to_csv(f"{base}/fusion_results_{variant}.csv", index=False)
fr.to_csv(f"{base}/fusion_fresh_predictions_{variant}.csv", index=False)
clf, feat = models["Full fusion (XLM-R + all evidence)"]
lr = clf.named_steps["logisticregression"]
w = dict(zip(feat, [round(float(x), 3) for x in lr.coef_[0]])); print("fusion weights (standardised):", w)
with open(f"{base}/fusion_model_{variant}.pkl", "wb") as f: pickle.dump({"pipeline": clf, "features": feat}, f)
json.dump(w, open(f"{base}/fusion_weights_{variant}.json", "w"), indent=1)
