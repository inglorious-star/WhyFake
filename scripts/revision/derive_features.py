# Offline: evidence features (standard + strict) from the stored v5 evidence, for any matching rule.
import json, sys, os, types
import pandas as pd
sys.path.insert(0, os.environ.get("WF_APP", os.path.join(os.path.dirname(os.path.abspath(__file__)), "whyfake_app")))
import evidence as E
FEAT = ["fc_vote", "fc_n_match", "fc_best_sim", "co_n_reliable", "co_n_unreliable", "co_n_debunks", "co_best_sim"]
def features(row, rule=None, strict=False):
    ev = json.loads(row["evidence_json"]); fc, co = ev["fact_check"], ev["corroboration"]
    head = E.claim_head(str(row["text"])); own = row["own_domain"] if strict and isinstance(row["own_domain"], str) else None
    f = {}
    if fc.get("ok"):
        s = E.summarise_fc(head, fc.get("all", []), rule, exclude_domain=own)
        f.update(fc_vote=s["vote"], fc_n_match=s["n_match"], fc_best_sim=s["best_similarity"])
    else:
        f.update(fc_vote=0, fc_n_match=0, fc_best_sim=0)
    if co.get("ok"):
        s = E.summarise_news(head, co.get("seen", []), exclude_domain=own, rule=rule, drop_own=strict)
        f.update(co_n_reliable=s["n_reliable_outlets"], co_n_unreliable=s["n_unreliable_outlets"], co_n_debunks=s["n_debunks"],
                 co_best_sim=s["best_similarity"], co_n_matching=s["n_matching"])
    else:
        f.update(co_n_reliable=0, co_n_unreliable=0, co_n_debunks=0, co_best_sim=0, co_n_matching=0)
    f["unverified"] = int(bool(fc.get("ok") and co.get("ok") and f["fc_n_match"] == 0 and f["co_n_matching"] == 0 and f["co_n_debunks"] == 0))
    return f
def table(path, rule=None, strict=False):
    d = pd.read_csv(path)
    F = pd.DataFrame([features(r, rule, strict) for _, r in d.iterrows()])
    return pd.concat([d[["id", "lang", "label", "text", "own_domain", "fc_ok", "co_ok"]].reset_index(drop=True), F], axis=1)
