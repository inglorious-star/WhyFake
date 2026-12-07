# v5 fusion: choose the matching rule on DEV (cross-validation) + set 1 (validation, strict), never on test set 2.
# Usage: python fusion_v5.py <evidence dir> <scores dir> [--final]
import sys, os, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "whyfake_app"))
from derive_features import table, FEAT
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
EVD, SCD = sys.argv[1], sys.argv[2]; FINAL = "--final" in sys.argv
RULES = {"v5 default (0.5, alt 3 words/0.34 + name)": None,
         "v5 strict share only (0.5)": {"share": 0.5, "alt_shared": 99, "alt_share": 1.0},
         "v5 looser (0.4, alt 3/0.3)": {"share": 0.4, "alt_shared": 3, "alt_share": 0.3},
         "v5 tighter (0.6, alt 4/0.4)": {"share": 0.6, "alt_shared": 4, "alt_share": 0.4}}
def scores(name):
    s = pd.read_csv(f"{SCD}/scores_{name}.csv"); col = "p_real_xlmr_short" if "p_real_xlmr_short" in s else "p_xlmr"
    return s[["id", col]].rename(columns={col: "p_xlmr"})
def load(name, rule, strict):
    t = table(f"{EVD}/evidence_{name}.csv", rule, strict)
    return t.merge(scores(name), on="id", how="left")
def dev_sets():
    names = ["dev"] + (["dev_extra"] if os.path.exists(f"{EVD}/evidence_dev_extra.csv") else [])
    return names
def acc(y, p): return round(float((np.asarray(y) == np.asarray(p)).mean() * 100), 1)
def fit(df, feat):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
    return clf.fit(df[feat], df.label)
rows = []; keep = {}
for rname, rule in RULES.items():
    r = {"rule": rname}
    for strict in (False, True):
        tag = "strict" if strict else "std"
        dev = pd.concat([load(n, rule, strict) for n in dev_sets()], ignore_index=True)
        val = load("fresh1", rule, strict)
        feat = ["p_xlmr"] + FEAT
        cv = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)),
                               dev[feat], dev.label, cv=StratifiedKFold(5, shuffle=True, random_state=42))
        m = fit(dev, feat); pv = m.predict(val[feat])
        r[f"dev_cv_{tag}"] = acc(dev.label, cv); r[f"val_{tag}"] = acc(val.label, pv)
        ver = val.unverified == 0
        r[f"val_{tag}_verified_acc"] = acc(val.label[ver], pv[ver.values]); r[f"val_{tag}_unverified_n"] = int((~ver).sum())
        r[f"val_{tag}_ev_only"] = acc(val.label, fit(dev, FEAT).predict(val[FEAT]))
        keep[(rname, tag)] = (m, feat)
    r["select"] = round((r["dev_cv_std"] + r["val_strict"]) / 2, 2)
    rows.append(r)
res = pd.DataFrame(rows); pd.set_option("display.width", 250); print(res.to_string(index=False))
res.to_csv(f"{EVD}/rule_selection.csv", index=False)
best = res.sort_values(["select"], ascending=False).iloc[0]["rule"]
print("SELECTED (dev-CV std + set-1 strict):", best)
json.dump({"selected": best, "rule": RULES[best]}, open(f"{EVD}/selected_rule.json", "w"), indent=1)
