# Smoke test of the revised WhyFake app (Flask test client, no server). Writes results/revision/app_smoke_test.json
import json, os, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT); sys.path.insert(0, os.path.join(ROOT, "whyfake_app"))
import app as A
c = A.app.test_client()
print("health:", json.dumps(c.get("/api/health").get_json().get("pipeline")), flush=True)
cases = [
    ("EN fake (fresh, Full Fact)", {"text": "MPs are getting a £500 winter fuel allowance this year."}),
    ("EN real (fresh, BBC)", {"text": "Surfer dies in shark attack in eastern Australia"}),
    ("BN fake (fresh, Rumor Scanner)", {"text": "বিএনপির পাঁচ সংসদ সদস্য পদত্যাগ করেছেন।"}),
    ("BN real (fresh, Bangla Tribune)", {"text": "সুন্দরবনে নিখোঁজ পর্যটকের ১৮ ঘণ্টা পর মরদেহ উদ্ধার"}),
    ("EN user test 7 Dec (UK-EU)", {"text": "The UK plans to join EU again"}),
    ("BN user test 7 Dec (KNF, true story, reworded)", {"text": "সীমান্তে নিষিদ্ধ সংগঠন কুকিচিন হাতে নির্মমভাবে মারা গেলেন বাংলাদেশের একাধিক সেনা সদস্য।"}),
    ("Link, known outlet", {"url": "https://www.bbc.com/news"}),
]
out = []
for name, payload in cases:
    t = time.time(); r = c.post("/api/predict", json=payload); j = r.get_json() or {}
    ev = j.get("evidence") or {}
    row = {"case": name, "http": r.status_code, "verdict": j.get("verdict"), "real_conf": j.get("real_conf"), "confidence": j.get("confidence"),
           "engine": ev.get("engine"), "p_model": ev.get("p_model"), "baseline": (j.get("baseline") or {}).get("verdict"),
           "fc_matches": len((ev.get("fact_check") or {}).get("matches") or []), "news_reliable": (ev.get("news") or {}).get("n_reliable"),
           "debunks": (ev.get("news") or {}).get("n_debunks"), "gate": j.get("gate"), "error": j.get("error") or j.get("evidence_error"),
           "top_push": (ev.get("pushes") or [{}])[0].get("label"),
           "news_titles": [x.get("title") for x in ((ev.get("news") or {}).get("items") or [])[:3]],
           "unverified": j.get("unverified"), "ev_unverified": ev.get("unverified"), "n_matching": (ev.get("news") or {}).get("n_matching"), "fc_ok": (ev.get("fact_check") or {}).get("ok"), "fc_n": (ev.get("fact_check") or {}).get("n_match"), "queries": (ev.get("news") or {}).get("queries"), "seconds": round(time.time() - t, 1)}
    out.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
os.makedirs("results/revision", exist_ok=True)
json.dump(out, open("results/revision/app_smoke_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("DONE")
