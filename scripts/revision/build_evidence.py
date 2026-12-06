# Computes evidence features (fact-check + trusted-news corroboration) for labelled sets.
# Usage: python build_evidence.py dev   |   python build_evidence.py fresh
import json, os, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, "whyfake_app")); os.chdir(ROOT)
from evidence import gather
which = sys.argv[1] if len(sys.argv) > 1 else "dev"
rows = []
if which == "dev":
    h = pd.read_csv("data/ood_handcollected.csv")
    for i, r in h.iterrows(): rows.append({"id": f"hand_{i:03d}", "lang": "en" if not any("ঀ" <= ch <= "৿" for ch in str(r.text)) else "bn", "label": int(r.label), "text": str(r.text)})
    it = pd.read_csv("data/bangla_recent_items.csv"); ft = pd.read_csv("data/bangla_recent_fetched.csv")
    for i, r in it.iterrows():
        if r.label == 1:
            m = ft[ft.url == r.url]
            if len(m): rows.append({"id": f"bnrec_{i:02d}", "lang": "bn", "label": 1, "text": f"{m.iloc[0].title}\n{m.iloc[0].text}"})
        else:
            rows.append({"id": f"bnrec_{i:02d}", "lang": "bn", "label": 0, "text": str(r.claim_text)})
else:
    f = pd.read_csv("data/fresh_test_2026.csv")
    for i, r in f.iterrows():
        rows.append({"id": f"fresh_{i:03d}", "lang": r.lang, "label": 1 if str(r.label).strip().lower() in ("1", "real") else 0, "text": str(r.text)})
out = []
for k, r in enumerate(rows):
    ev = gather(r["text"])
    fc, co = ev["fact_check"], ev["corroboration"]
    out.append({**r, "fc_ok": fc.get("ok"), "fc_vote": fc.get("vote", 0), "fc_n_match": fc.get("n_match", 0), "fc_best_sim": fc.get("best_similarity", 0),
                "co_ok": co.get("ok"), "co_n_reliable": co.get("n_reliable_outlets", 0), "co_n_unreliable": co.get("n_unreliable_outlets", 0),
                "co_n_debunks": co.get("n_debunks", 0), "co_best_sim": co.get("best_similarity", 0), "evidence_json": json.dumps(ev, ensure_ascii=False)})
    print(k + 1, len(rows), r["id"], "fc", fc.get("vote"), fc.get("error", ""), "| co", co.get("n_reliable_outlets"), co.get("n_debunks"), co.get("error", ""), flush=True)
    time.sleep(1.2)
os.makedirs("results/revision", exist_ok=True)
pd.DataFrame(out).to_csv(f"results/revision/evidence_{which}.csv", index=False)
print("DONE", len(out))
