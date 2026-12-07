# Exports the fusion (dev items, standard features, selected rule) for the app: data/fusion_params.json
import sys, json, os, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "whyfake_app"))
from derive_features import table, FEAT
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
EVD, SCD, OUT, NOTE = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rule = json.load(open(f"{EVD}/selected_rule.json"))["rule"]
names = ["dev"] + (["dev_extra"] if os.path.exists(f"{EVD}/evidence_dev_extra.csv") else [])
def sc(n):
    s = pd.read_csv(f"{SCD}/scores_{n}.csv"); return s[["id", "p_real_xlmr_short"]].rename(columns={"p_real_xlmr_short": "p_xlmr"})
dev = pd.concat([table(f"{EVD}/evidence_{n}.csv", rule, False).merge(sc(n), on="id") for n in names], ignore_index=True)
P = {"trained_on": f"{len(dev)} dev items ({' + '.join(names)}), v5 evidence (stored headlines), matching rule {rule}; {NOTE}", "date": "2026-12-08"}
for key, feat in (("full", ["p_xlmr"] + FEAT), ("evidence_only", FEAT)):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(dev[feat], dev.label)
    s, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    P[key] = {"features": feat, "mean": [round(float(x), 6) for x in s.mean_], "scale": [round(float(x), 6) for x in s.scale_],
              "coef": [round(float(x), 6) for x in lr.coef_[0]], "intercept": round(float(lr.intercept_[0]), 6)}
json.dump(P, open(OUT, "w"), indent=1); print(P["trained_on"]); print(dict(zip(P["full"]["features"], P["full"]["coef"])))
