# Revision 7 Dec 2026 (v5): collects evidence ONCE per item and keeps everything that was seen (all fact-check
# reviews, all news headlines with their outlet), so the standard AND the strict features (own source left out)
# can be computed offline (derive_features.py) and the matching rule can be checked without searching again.
# Usage: python build_evidence_v5.py dev | fresh1 | dev_extra | test2
import json, os, sys, time
import pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, "whyfake_app")); os.chdir(ROOT)
from evidence import gather
from domain_reputation import rate_domain
from urllib.parse import urlsplit
def dom(u):
    u = str(u)
    if not u.startswith("http"): return ""
    h = urlsplit(u).hostname or ""
    return rate_domain(h)["domain"] if h else ""
which = sys.argv[1]
rows = []
if which == "dev":
    h = pd.read_csv("data/ood_handcollected.csv")
    for i, r in h.iterrows():
        rows.append({"id": f"hand_{i:03d}", "lang": "en" if not any("ঀ" <= ch <= "৿" for ch in str(r.text)) else "bn", "label": int(r.label), "text": str(r.text), "own_domain": dom(r.url)})
    it = pd.read_csv("data/bangla_recent_items.csv"); ft = pd.read_csv("data/bangla_recent_fetched.csv")
    for i, r in it.iterrows():
        if r.label == 1:
            m = ft[ft.url == r.url]
            if len(m): rows.append({"id": f"bnrec_{i:02d}", "lang": "bn", "label": 1, "text": f"{m.iloc[0].title}\n{m.iloc[0].text}", "own_domain": dom(r.url)})
        else:
            rows.append({"id": f"bnrec_{i:02d}", "lang": "bn", "label": 0, "text": str(r.claim_text), "own_domain": dom(r.url)})
else:
    src = {"fresh1": ("data/fresh_test_2026.csv", "fresh"), "dev_extra": ("data/dev_extra_2026.csv", "devx"), "test2": ("data/fresh_test2_2026.csv", "t2")}[which]
    f = pd.read_csv(src[0])
    for i, r in f.iterrows():
        real = str(r.label).strip().lower() in ("1", "real")
        rows.append({"id": f"{src[1]}_{i:03d}", "lang": r.lang, "label": 1 if real else 0, "text": str(r.text),
                     "own_domain": dom(r.original_url) if real else dom(r.factcheck_url)})
out = []
for k, r in enumerate(rows):
    for attempt in range(3):
        ev = gather(r["text"])
        if ev["fact_check"].get("ok") and ev["corroboration"].get("ok"): break
        time.sleep(4)
    fc, co = ev["fact_check"], ev["corroboration"]
    out.append({**r, "fc_ok": fc.get("ok"), "co_ok": co.get("ok"), "evidence_json": json.dumps(ev, ensure_ascii=False)})
    print(k + 1, len(rows), r["id"], "fc", fc.get("ok"), fc.get("n_match"), "| co", co.get("ok"), co.get("n_reliable_outlets"), co.get("n_debunks"),
          "q", len(co.get("queries", [])), "seen", len(co.get("seen", [])), flush=True)
    time.sleep(1.0)
os.makedirs("results/revision/v5", exist_ok=True)
pd.DataFrame(out).to_csv(f"results/revision/v5/evidence_{which}.csv", index=False)
print("DONE", len(out), "fc_ok", sum(bool(o["fc_ok"]) for o in out), "co_ok", sum(bool(o["co_ok"]) for o in out))
