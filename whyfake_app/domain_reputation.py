"""Domain reputation for WhyFake.

Two sources, in this order:
1. Bangladesh / project list (trusted_sources.json, curated by the team) -- global
   rating sets cover almost no Bangladeshi outlets.
2. Lin et al. (2023, PNAS Nexus) aggregate expert ratings of 11,520 news domains
   (pc1: 0 = lowest quality, 1 = highest). github.com/hauselin/domain-quality-ratings
A domain in neither list is "unknown": it gets no reputation signal, but its text is still checked.
"""
import csv, json, os
from source_check import registered_domain, decode_host, check_url
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
PC1_CSV = os.path.join(HERE, "data", "domain_pc1.csv")
_SRC = json.load(open(os.path.join(HERE, "trusted_sources.json"), encoding="utf-8"))

def _load_pc1():
    out = {}
    if os.path.exists(PC1_CSV):
        with open(PC1_CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try: out[r["domain"].strip().lower()] = float(r["pc1"])
                except Exception: pass
    return out
PC1 = _load_pc1()
# Revision 7 Dec 2026: the curated list now also counts in the NEWS check, but only for domains the Lin et al.
# ratings do not cover (47 of our 99 outlets, mostly Bangladeshi: Prothom Alo, The Daily Star, Dhaka Tribune ...).
# Where Lin et al. has a rating, that rating wins.
CURATED = {t["domain"].lower(): t.get("name", "") for t in _SRC.get("trusted", []) if t.get("type") != "fact_checker"}   # fact-checkers: source check only
SATIRE = {t["domain"].lower(): t.get("name", "") for t in _SRC.get("satire_or_fake", [])}
N_RATED = len(PC1) + len([d for d in CURATED if d not in PC1])

def band(score):
    if score is None: return "unknown"
    return "reliable" if score >= 0.66 else ("questionable" if score >= 0.33 else "unreliable")

def rate_domain(host):
    """host or registered domain -> dict(score 0..1 or None, band, basis)"""
    h = decode_host(host.lower().strip())
    reg = registered_domain(h)
    for cand in (h, reg):
        if cand in PC1:
            s = PC1[cand]; return {"domain": reg, "score": round(s, 3), "band": band(s), "basis": "Lin et al. 2023 expert ratings (11,520 domains)"}
    for cand in (h, reg):
        if cand in SATIRE:
            return {"domain": reg, "score": 0.0, "band": "unreliable", "basis": "WhyFake list: known satire/fake site"}
        if cand in CURATED:
            return {"domain": reg, "score": 0.85, "band": "reliable", "basis": "WhyFake curated outlet list (not rated by Lin et al.)"}
    return {"domain": reg, "score": None, "band": "unknown", "basis": "not in rating sets"}

def reputation_for_url(url):
    """Combines the lookalike/satire check with the rating sets."""
    sc = check_url(url)                       # existing M7 check (known / lookalike / satire / unknown)
    host = urlsplit(url if "://" in url else "http://" + url).hostname or ""
    r = rate_domain(host)
    status = sc.get("status", "")
    if status in ("lookalike", "satire"):
        r.update(score=0.0, band="unreliable", basis=f"WhyFake source check: {sc.get('label', status)}")
    elif status == "known" and r["score"] is None:
        r.update(score=0.85, band="reliable", basis="WhyFake curated outlet list (Bangladesh + major international)")
    r["source_check"] = sc
    return r
