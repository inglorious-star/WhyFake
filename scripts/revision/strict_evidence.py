# STRICT evidence: same lookups as build_evidence.py, but each item's OWN source is left out
# (real items: the outlet it was taken from; fake items: the fact-checker it was collected from).
# This answers "do OTHER outlets / fact-checkers confirm or debunk it?". Output: results/revision/evidence_{dev,fresh}_strict.csv
import json, os, sys, time, re, html, urllib.parse
import pandas as pd, xml.etree.ElementTree as ET
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(ROOT, "whyfake_app")); os.chdir(ROOT)
import evidence as E
from source_check import registered_domain
def dom(u):
    try: return registered_domain(urllib.parse.urlsplit(str(u)).hostname or "") if str(u).startswith("http") else ""
    except Exception: return ""
def fc_strict(text, own):
    for a in range(3):
        fc = E.fact_check(text)
        if fc.get("ok"): break
        time.sleep(3)
    if not fc.get("ok"): return fc
    ms = [m for m in fc["matches"] if not own or dom(m.get("url")) != own]
    good = [m for m in ms if m["similarity"] >= 0.5]; v = sum(m["vote"] for m in good[:3])
    return {"ok": True, "n_match": len(good), "vote": 1 if v > 0 else (-1 if v < 0 else 0), "best_similarity": ms[0]["similarity"] if ms else 0.0, "matches": ms}
def co_strict(text, own):
    q = E.query_from(text, 9); lg = E.lang_of(text)
    loc = "hl=bn&gl=BD&ceid=BD:bn" if lg == "bn" else "hl=en-US&gl=US&ceid=US:en"
    for a in range(3):
        try: root = ET.fromstring(E._get(f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&{loc}")); break
        except Exception as e: err = str(e); time.sleep(3)
    else: return {"ok": False, "error": err[:120]}
    items = []
    for it in root.iter("item"):
        t = re.sub(r"\s+-\s+[^-]+$", "", html.unescape(it.findtext("title") or "")); src = it.find("source")
        host = urllib.parse.urlsplit(src.get("url") if src is not None else "").hostname or ""
        rep = E.rate_domain(host) if host else {"band": "unknown", "domain": ""}
        if own and rep["domain"] == own: continue
        items.append({"title": t, "domain": rep["domain"], "band": rep["band"], "similarity": round(E.sim(E.claim_head(text), t), 2), "debunk": bool(E.DEBUNK.search(t))})
    match = [x for x in items if x["similarity"] >= 0.5]
    deb = [x for x in match if x["debunk"]]; match = [x for x in match if not x["debunk"]]
    return {"ok": True, "n_reliable_outlets": len({x["domain"] for x in match if x["band"] == "reliable"}),
            "n_unreliable_outlets": len({x["domain"] for x in match if x["band"] == "unreliable"}), "n_debunks": len(deb),
            "best_similarity": max([x["similarity"] for x in items], default=0.0), "items": sorted(match + deb, key=lambda x: -x["similarity"])[:8]}
for which in ["fresh", "dev"]:
    d = pd.read_csv(f"results/revision/evidence_{which}.csv")
    if which == "fresh":
        f = pd.read_csv("data/fresh_test_2026.csv")
        d["own_domain"] = [dom(r.original_url) if str(r.label).strip().lower() in ("1", "real") else dom(r.factcheck_url) for _, r in f.iterrows()]
    else:
        h = pd.read_csv("data/ood_handcollected.csv"); b = pd.read_csv("data/bangla_recent_items.csv")
        own = {f"hand_{i:03d}": dom(u) for i, u in enumerate(h.url)}; own.update({f"bnrec_{i:02d}": dom(u) for i, u in enumerate(b.url)})
        d["own_domain"] = d.id.map(own).fillna("")
    out = []
    for k, r in d.iterrows():
        fc = fc_strict(str(r.text), r.own_domain); co = co_strict(str(r.text), r.own_domain)
        out.append({"id": r.id, "own_domain": r.own_domain, "fc_ok": fc.get("ok"), "fc_vote": fc.get("vote", 0), "fc_n_match": fc.get("n_match", 0), "fc_best_sim": fc.get("best_similarity", 0),
                    "co_ok": co.get("ok"), "co_n_reliable": co.get("n_reliable_outlets", 0), "co_n_unreliable": co.get("n_unreliable_outlets", 0),
                    "co_n_debunks": co.get("n_debunks", 0), "co_best_sim": co.get("best_similarity", 0), "evidence_json": json.dumps({"fc": fc, "co": co}, ensure_ascii=False)})
        print(which, k + 1, len(d), r.id, r.own_domain, "fc", fc.get("vote"), fc.get("ok"), "| co", co.get("n_reliable_outlets"), co.get("n_debunks"), co.get("ok"), flush=True)
        time.sleep(1.0)
    pd.DataFrame(out).to_csv(f"results/revision/evidence_{which}_strict.csv", index=False)
print("DONE")
