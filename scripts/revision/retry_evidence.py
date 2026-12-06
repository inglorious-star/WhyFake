# Re-runs evidence lookups only for rows whose fact-check or news lookup failed (e.g. SSL timeouts).
import json, os, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, "whyfake_app")); os.chdir(ROOT)
from evidence import gather
for which in ["fresh", "dev"]:
    p = f"results/revision/evidence_{which}.csv"; d = pd.read_csv(p)
    bad = d.index[(d.fc_ok != True) | (d.co_ok != True)]
    print(which, "retrying", len(bad), flush=True)
    for i in bad:
        for attempt in range(3):
            ev = gather(str(d.at[i, "text"])); fc, co = ev["fact_check"], ev["corroboration"]
            if fc.get("ok") and co.get("ok"): break
            time.sleep(3)
        d.loc[i, ["fc_ok", "fc_vote", "fc_n_match", "fc_best_sim", "co_ok", "co_n_reliable", "co_n_unreliable", "co_n_debunks", "co_best_sim", "evidence_json"]] = [
            fc.get("ok"), fc.get("vote", 0), fc.get("n_match", 0), fc.get("best_similarity", 0), co.get("ok"), co.get("n_reliable_outlets", 0),
            co.get("n_unreliable_outlets", 0), co.get("n_debunks", 0), co.get("best_similarity", 0), json.dumps(ev, ensure_ascii=False)]
        print(which, d.at[i, "id"], "fc_ok", fc.get("ok"), "co_ok", co.get("ok"), flush=True)
    d.to_csv(p, index=False)
print("DONE")
