"""Evidence retrieval for WhyFake (needs internet).

1. fact_check(text)  -> Google Fact Check Tools API (ClaimReview: PolitiFact, Snopes, AFP, BOOM,
                        Rumor Scanner, Dismislab ...). Needs FACTCHECK_API_KEY in whyfake_app/.env
2. corroborate(text) -> Google News RSS search; counts how many *reliable* outlets publish a
                        matching story (title similarity), using domain_reputation.
Both return plain dicts so the app can show the evidence to the user.
"""
import json, os, re, time, html, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from domain_reputation import rate_domain

HERE = os.path.dirname(os.path.abspath(__file__))
def _key():
    k = os.environ.get("FACTCHECK_API_KEY")
    p = os.path.join(HERE, ".env")
    if not k and os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            if line.strip().startswith("FACTCHECK_API_KEY="): k = line.split("=", 1)[1].strip().strip('"')
    return k
UA = {"User-Agent": "Mozilla/5.0 (WhyFake research prototype)"}
BN = re.compile(r"[ঀ-৿]")
STOP_EN = set("a an the of to in on for and or but is are was were be been with by at from as that this it its into about after over said says say will would can could has have had not no yes than then".split())
STOP_BN = set("এবং ও যে এই সেই করে করা হয় হয়েছে হবে না কি একটি থেকে জন্য তার তিনি আর বলে বলেন বলেছেন নিয়ে সঙ্গে সাথে এর".split())

def lang_of(t): return "bn" if len(BN.findall(t)) > 0.3 * max(1, len(re.findall(r"\w", t))) else "en"
# Revision 7 Dec 2026 (bug fix): 2-letter acronyms (UK, EU, US, UN) and numbers used to be dropped with the
# short words, so "The UK plans to join EU" was searched as "plans join". Filler words that say nothing about
# WHICH story it is (again, yet, plans, media ...) are now ignored when matching.
FILLER_EN = set("again yet still just also now new plans plan planning published publish media news report reports reported today latest breaking update viral video photo watch know".split())
def tokens(t):
    stop = STOP_BN | STOP_EN | FILLER_EN
    out = []
    for w in re.findall(r"[ঀ-৿]+|[A-Za-z0-9]+", t):
        lw = w.lower()
        if lw in stop:
            continue
        if len(w) > 2 or w.isdigit() or (len(w) == 2 and w.isupper()):
            out.append(lw)
    return out
def entities(t):
    """Names, acronyms and numbers in English text: capitalised words not at a sentence start, ALL-CAPS words, digits."""
    out = set()
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]+|[A-Z]{2,}|\d+)\b", t.strip()):
        w = m.group(1).lower()
        if w not in STOP_EN and w not in FILLER_EN:
            out.add(w)
    out |= {w.lower() for w in re.findall(r"\b[A-Z]{2,}\b|\b\d+\b", t)}
    return out
def query_from(text, n=10):
    first = re.split(r"(?<=[.!?।])\s+|\n", text.strip())[0]
    toks = tokens(first) or tokens(text)
    words = [w for w in toks if not w.isdigit()]   # "22.54%" would be searched as "22 54" and find nothing;
    if len(words) >= 3: toks = words                # numbers still count when matching headlines (sim)
    seen, out = set(), []
    for w in toks:
        if w not in seen: seen.add(w); out.append(w)
    return " ".join(out[:n])
def claim_head(text):
    """The claim's headline: its first sentence or line (plus the next one if the first is very short).
    Matching compares THIS with a news headline, so a long article body does not dilute the match."""
    parts = [p for p in re.split(r"(?<=[.!?।])\s+|\n", text.strip()) if p.strip()]
    h = parts[0] if parts else text
    if len(tokens(h)) < 4 and len(parts) > 1:
        h = h + " " + parts[1]
    return h[:300]

def sim(a, b):
    """Share of the CLAIM's key words (a) found in the headline (b). A match needs at least 2 shared key words,
    and when the overlap is weak (fewer than 3 words) in English text that names people, places, acronyms or
    numbers, at least one of those."""
    A, B = set(tokens(a)), set(tokens(b))
    if not A or not B:
        return 0.0
    shared = A & B
    if len(shared) < min(2, len(A)):
        return round(len(shared) / len(A) * 0.5, 2)       # one shared word = weak, below the 0.5 match line
    ents = entities(a)
    if len(shared) < 3 and ents and not (ents & B):
        return round(min(0.45, len(shared) / len(A)), 2)  # names/acronyms in the claim but none in the headline
    return len(shared) / len(A)

FAKE_WORDS = re.compile(r"false|fake|incorrect|misleading|pants on fire|fabricated|doctored|altered|no evidence|unproven|satire|scam|hoax|mostly false|partly false|out of context|miscaptioned|মিথ্যা|ভুয়া|বিভ্রান্তিকর|গুজব|বানোয়াট|সম্পাদিত|ভুল|আংশিক", re.I)
TRUE_WORDS = re.compile(r"^(true|correct|accurate|mostly true)$|^সত্য$|^সঠিক$", re.I)
DEBUNK = re.compile(r"fact[- ]?check|false(ly)?|fake|hoax|misleading|debunk|no evidence|rumou?r|viral claim|ফ্যাক্টচেক|ভুয়া|মিথ্যা|গুজব|বিভ্রান্তিকর|অপপ্রচার", re.I)
def rating_to_vote(r):
    r = (r or "").strip()
    if TRUE_WORDS.search(r): return 1
    if FAKE_WORDS.search(r): return -1
    return 0

def _get(url, timeout=8):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()

def fact_check(text, max_age_days=None):
    key = _key()
    if not key: return {"ok": False, "error": "no API key", "matches": []}
    q = query_from(text, 8); lg = lang_of(text)
    params = {"query": q, "key": key, "pageSize": 10, "languageCode": lg}
    if max_age_days: params["maxAgeDays"] = max_age_days
    try:
        data = json.loads(_get("https://factchecktools.googleapis.com/v1alpha1/claims:search?" + urllib.parse.urlencode(params)))
    except Exception as e:
        return {"ok": False, "error": str(e)[:120], "matches": [], "query": q}
    ms = []
    for c in data.get("claims", []):
        s = sim(claim_head(text), c.get("text", ""))
        for rv in c.get("claimReview", [])[:1]:
            ms.append({"claim": c.get("text", ""), "similarity": round(s, 2), "rating": rv.get("textualRating", ""),
                       "vote": rating_to_vote(rv.get("textualRating", "")), "publisher": (rv.get("publisher") or {}).get("name", ""),
                       "url": rv.get("url", ""), "date": rv.get("reviewDate", "")[:10]})
    ms.sort(key=lambda m: -m["similarity"])
    good = [m for m in ms if m["similarity"] >= 0.5]
    vote = 0
    if good:
        v = sum(m["vote"] for m in good[:3]); vote = 1 if v > 0 else (-1 if v < 0 else 0)
    return {"ok": True, "query": q, "matches": ms[:5], "n_match": len(good), "vote": vote,
            "best_similarity": ms[0]["similarity"] if ms else 0.0}

def corroborate(text, exclude_domain=None):
    q = query_from(text, 9); lg = lang_of(text)
    loc = "hl=bn&gl=BD&ceid=BD:bn" if lg == "bn" else "hl=en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&{loc}"
    try:
        root = ET.fromstring(_get(url))
    except Exception as e:
        return {"ok": False, "error": str(e)[:120], "query": q, "items": []}
    items = []
    for it in root.iter("item"):
        title = html.unescape(it.findtext("title") or "")
        src = it.find("source"); su = src.get("url") if src is not None else ""
        sname = src.text if src is not None else ""
        t = re.sub(r"\s+-\s+[^-]+$", "", title)
        host = urllib.parse.urlsplit(su).hostname or ""
        rep = rate_domain(host) if host else {"band": "unknown", "score": None, "domain": ""}
        items.append({"title": t, "source": sname, "domain": rep["domain"], "band": rep["band"], "score": rep["score"],
                      "similarity": round(sim(claim_head(text), t), 2), "link": it.findtext("link") or "", "date": (it.findtext("pubDate") or "")[:16]})
    items.sort(key=lambda x: -x["similarity"])
    for x in items: x["debunk"] = bool(DEBUNK.search(x["title"]))
    match = [x for x in items if x["similarity"] >= 0.5 and x["domain"] != exclude_domain]
    debunks = [x for x in match if x["debunk"]]
    match = [x for x in match if not x["debunk"]]
    rel = {x["domain"] for x in match if x["band"] == "reliable"}
    unrel = {x["domain"] for x in match if x["band"] == "unreliable"}
    return {"ok": True, "query": q, "n_results": len(items), "n_matching": len(match),
            "n_reliable_outlets": len(rel), "n_unreliable_outlets": len(unrel),
            "n_debunks": len(debunks), "best_similarity": items[0]["similarity"] if items else 0.0,
            "items": match[:6], "debunk_items": debunks[:3]}

def gather(text, url_domain=None):
    t0 = time.time()
    fc = fact_check(text); co = corroborate(text, exclude_domain=url_domain)
    return {"fact_check": fc, "corroboration": co, "evidence_ms": int((time.time() - t0) * 1000)}
