"""Evidence retrieval for WhyFake (needs internet).

1. fact_check(text)  -> Google Fact Check Tools API (ClaimReview: PolitiFact, Snopes, AFP, BOOM,
                        Rumor Scanner, Dismislab ...). Needs FACTCHECK_API_KEY in whyfake_app/.env
2. corroborate(text) -> Google News RSS search; counts how many *reliable* outlets publish a
                        matching story (title similarity), using domain_reputation.
Both return plain dicts so the app can show the evidence to the user.
"""
import json, os, re, time, html, unicodedata, urllib.parse, urllib.request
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
# ---- Revision 7 Dec 2026 (v5): matching that understands Bangla word endings and common synonyms ----
# Why: "সীমান্তে কুকিচিন হাতে ... মারা গেলেন ... সেনা সদস্য" (true, 3 Dec 2026) was not matched to headlines like
# "বান্দরবানে কেএনএফের হামলা, চার সৈনিকের মরদেহ উদ্ধার": same story, different words and word endings.
FILLER_EN = set("again yet still just also now new plans plan planning published publish media news report reports reported today latest breaking update viral video photo watch know".split())
FILLER_BN = set("গেলেন গেল গেছে গেছেন হলেন হলো হল হয়েছেন হয়েছে হাতে দ্বারা নির্মমভাবে নির্মম ভয়াবহ চাঞ্চল্যকর একাধিক কয়েকজন বেশ অনেক ভাইরাল ভিডিও ছবি দেখুন আজ ব্রেকিং খবর সংবাদ এখন বাংলাদেশের বাংলাদেশে বাংলাদেশ".split())
BN_SUFFIXES = sorted("গুলোর গুলো গুলি দেরকে দের য়ের য়ে েরা ের রা কে তে টির টি টা র ে য়".split(), key=len, reverse=True)
# words that name the same thing -> one key (both languages; matching is within one language, keys may be shared)
ALIAS_GROUPS = {
 "knf": "কুকিচিন কুকি চিন কেএনএফ কেএনএ বম knf kna kuki chin bawm",
 "die": "নিহত মারা হত্যা খুন প্রাণহানি মৃত্যু মরদেহ লাশ প্রাণ killed kill die died dies dead death deaths",
 "army": "সেনা সেনাসদস্য সেনাবাহিনী সৈনিক সৈন্য সেনাবাহিনীর army soldier soldiers troops military",
 "bgb": "বিজিবি bgb",
 "arrest": "গ্রেপ্তার গ্রেফতার আটক arrest arrested detained",
 "injure": "আহত injured wounded hurt",
 "fire": "অগ্নিকাণ্ড আগুন fire blaze",
 "pm": "প্রধানমন্ত্রী pm",
 "attack": "হামলা আক্রমণ গোলাগুলি গুলি attack attacked ambush gunfight",
}
ALIAS = {}
for k, ws in ALIAS_GROUPS.items():
    for w in ws.split(): ALIAS[w] = k
ENTITY_KEYS = {"knf", "bgb", "pm"}
CANON_SURFACE = {"knf": {"bn": "কেএনএফ", "en": "KNF"}, "die": {"bn": "নিহত", "en": "killed"}, "army": {"bn": "সেনা", "en": "army"},
                 "bgb": {"bn": "বিজিবি", "en": "BGB"}, "arrest": {"bn": "গ্রেপ্তার", "en": "arrested"}, "attack": {"bn": "হামলা", "en": "attack"}}
def _raw_words(t):
    t = unicodedata.normalize("NFC", t).replace("‌", "").replace("‍", "")
    return re.findall(r"[ঀ-৿]+|[A-Za-z0-9]+", t)
def _keep(w):
    lw = w.lower()
    if lw in STOP_EN or lw in FILLER_EN or w in STOP_BN or w in FILLER_BN: return False
    return len(w) > 2 or w.isdigit() or (len(w) == 2 and w.isupper())
def norm(w):
    """One comparable form per word: synonym key if it is a known synonym (also after a Bangla ending), else
    the Bangla word as written (endings are handled by prefix matching in _same) or a simple English stem."""
    lw = w.lower()
    if lw in ALIAS: return ALIAS[lw]
    if BN.search(w):
        for suf in BN_SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 2 and w[: -len(suf)] in ALIAS:
                return ALIAS[w[: -len(suf)]]
        return w
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if lw.endswith(suf) and len(lw) - len(suf) >= 4 and not lw.endswith("ss"):
            lw = lw[: -len(suf)] + rep; break
    return ALIAS.get(lw, lw)
def _same(a, b):
    """Equal, or (Bangla) one word is the other plus an ending of up to 4 letters: বান্দরবানে = বান্দরবান."""
    if a == b: return True
    if BN.search(a) and BN.search(b):
        s, l = (a, b) if len(a) <= len(b) else (b, a)
        return len(s) >= 3 and l.startswith(s) and len(l) - len(s) <= 4
    return False
def _shared(A, B):
    return {a for a in A if any(_same(a, b) for b in B)}
def tokens(t):
    return [norm(w) for w in _raw_words(t) if _keep(w)]
def entities(t):
    """Words that pin down WHICH story: English names/acronyms/numbers, Bangla numbers, named groups (KNF, BGB ...)."""
    out = set()
    for m in re.finditer(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z]+|[A-Z]{2,}|\d+)\b", t.strip()):
        w = m.group(1)
        if w.lower() not in STOP_EN and w.lower() not in FILLER_EN: out.add(norm(w))
    out |= {norm(w) for w in re.findall(r"\b[A-Z]{2,}\b|\b\d+\b|[০-৯]+", t)}
    out |= {k for k in map(norm, _raw_words(t)) if k in ENTITY_KEYS}
    return out
def _surface(text):
    """Key words in their written form (for search queries), first sentence, no fillers, no repeats."""
    first = re.split(r"(?<=[.!?।])\s+|\n", text.strip())[0]
    ws = [w for w in _raw_words(first) if _keep(w)] or [w for w in _raw_words(text) if _keep(w)]
    seen, out = set(), []
    for w in ws:
        k = norm(w)
        if k not in seen: seen.add(k); out.append(w)
    return out
def query_from(text, n=10):
    ws = _surface(text)
    words = [w for w in ws if not re.fullmatch(r"[0-9০-৯]+", w)]   # numbers stay out of the query
    if len(words) >= 3: ws = words
    return " ".join(ws[:n])
def short_queries(text):
    """Fallback searches when the first finds little: (1) the 4 most specific words, names first;
    (2) the same idea in the most common news wording (কুকিচিন -> কেএনএফ, মারা -> নিহত)."""
    lg = lang_of(text); ws = [w for w in _surface(text) if not re.fullmatch(r"[0-9০-৯]+", w)]
    ents = entities(text)
    ranked = sorted(ws, key=lambda w: (norm(w) not in ents and not w[:1].isupper(), norm(w) in ALIAS_GROUPS, -len(w)))
    q1 = " ".join([w for w in ws if w in ranked[:4]])
    canon = []
    for w in ws:
        k = norm(w); s = CANON_SURFACE.get(k, {}).get(lg)
        if s and s not in canon: canon.append(s)
    rest = [w for w in ranked if norm(w) not in CANON_SURFACE][: max(0, 4 - len(canon))]
    q2 = " ".join(canon + rest) if canon else ""
    return [q for q in dict.fromkeys([q1, q2]) if q and q != query_from(text, 9)]
def claim_head(text):
    """The claim's headline: its first sentence or line (plus the next one if the first is very short).
    Matching compares THIS with a news headline, so a long article body does not dilute the match."""
    parts = [p for p in re.split(r"(?<=[.!?।])\s+|\n", text.strip()) if p.strip()]
    h = parts[0] if parts else text
    if len(tokens(h)) < 4 and len(parts) > 1:
        h = h + " " + parts[1]
    return h[:300]

MATCH_RULE = {"share": 0.4, "alt_shared": 3, "alt_share": 0.3}   # chosen on dev (CV) + set 1 (validation), before test set 2 (REVISION_RESULTS R10)
def sim(a, b, rule=None):
    """Share of the CLAIM's key words (a) found in the headline (b), after endings and synonyms are unified.
    Needs >= 2 shared words; with a weak overlap, a name/acronym/number of the claim must be among them.
    A long claim matched on >= alt_shared words incl. a name counts as a match too (value raised to 0.5)."""
    r = rule or MATCH_RULE
    A, B = set(tokens(a)), set(tokens(b))
    if not A or not B:
        return 0.0
    shared = _shared(A, B); share = len(shared) / len(A)
    if len(shared) < min(2, len(A)):
        return round(share * 0.5, 2)
    ents = entities(a)
    if len(shared) < 3 and ents and not _shared(ents, B):
        return round(min(0.45, share), 2)
    matched = share >= r["share"] or (len(shared) >= r["alt_shared"] and share >= r["alt_share"] and (not ents or _shared(ents, B)))
    # 0.5 is the match line everywhere else, so a matched headline scores >= 0.5 and an unmatched one < 0.5
    return round(max(share, 0.5), 2) if matched else round(min(share, 0.49), 2)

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
        if not data.get("claims"):
            for q2 in short_queries(text)[:1]:
                params["query"] = q2
                data = json.loads(_get("https://factchecktools.googleapis.com/v1alpha1/claims:search?" + urllib.parse.urlencode(params)))
                q = q + " | " + q2
    except Exception as e:
        return {"ok": False, "error": str(e)[:120], "matches": [], "query": q}
    ms = []
    for c in data.get("claims", []):
        for rv in c.get("claimReview", [])[:1]:
            ms.append({"claim": c.get("text", ""), "rating": rv.get("textualRating", ""),
                       "vote": rating_to_vote(rv.get("textualRating", "")), "publisher": (rv.get("publisher") or {}).get("name", ""),
                       "url": rv.get("url", ""), "date": rv.get("reviewDate", "")[:10]})
    out = {"ok": True, "query": q, "all": ms}
    out.update(summarise_fc(claim_head(text), ms))
    return out

def summarise_fc(head, ms, rule=None, exclude_domain=None):
    """Fact-check features from all returned reviews (exclude_domain: drop that fact-checker's own reviews)."""
    ms = [dict(m, similarity=round(sim(head, m["claim"], rule), 2)) for m in ms
          if not (exclude_domain and _dom(m.get("url", "")) == exclude_domain)]
    ms.sort(key=lambda m: -m["similarity"])
    good = [m for m in ms if m["similarity"] >= 0.5]
    vote = 0
    if good:
        v = sum(m["vote"] for m in good[:3]); vote = 1 if v > 0 else (-1 if v < 0 else 0)
    return {"matches": ms[:5], "n_match": len(good), "vote": vote, "best_similarity": ms[0]["similarity"] if ms else 0.0}
def _dom(u):
    """Registered domain of a URL, the same way outlets are keyed in domain_reputation (for the strict test)."""
    h = urllib.parse.urlsplit(u if "://" in u else "http://" + u).hostname or ""
    return rate_domain(h)["domain"] if h else ""
def _rss(q, lg):
    loc = "hl=bn&gl=BD&ceid=BD:bn" if lg == "bn" else "hl=en-US&gl=US&ceid=US:en"
    root = ET.fromstring(_get(f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&{loc}"))
    out = []
    for it in root.iter("item"):
        title = html.unescape(it.findtext("title") or "")
        src = it.find("source"); su = src.get("url") if src is not None else ""
        host = urllib.parse.urlsplit(su).hostname or ""
        rep = rate_domain(host) if host else {"band": "unknown", "score": None, "domain": ""}
        out.append({"title": re.sub(r"\s+-\s+[^-]+$", "", title), "source": src.text if src is not None else "",
                    "domain": rep["domain"], "band": rep["band"], "score": rep["score"],
                    "link": it.findtext("link") or "", "date": (it.findtext("pubDate") or "")[:16]})
    return out
def summarise_news(head, seen, exclude_domain=None, rule=None, drop_own=False):
    """Features from ALL headlines seen. drop_own=True: the excluded site is removed completely (strict test)."""
    items = []
    for x in seen:
        if drop_own and exclude_domain and x["domain"] == exclude_domain: continue
        y = dict(x); y["similarity"] = round(sim(head, x["title"], rule), 2); y["debunk"] = bool(DEBUNK.search(x["title"]))
        items.append(y)
    items.sort(key=lambda x: -x["similarity"])
    match = [x for x in items if x["similarity"] >= 0.5 and x["domain"] != exclude_domain]
    debunks = [x for x in match if x["debunk"]]
    match = [x for x in match if not x["debunk"]]
    rel = {x["domain"] for x in match if x["band"] == "reliable"}
    unrel = {x["domain"] for x in match if x["band"] == "unreliable"}
    return {"n_results": len(items), "n_matching": len(match), "n_reliable_outlets": len(rel), "n_unreliable_outlets": len(unrel),
            "n_debunks": len(debunks), "best_similarity": items[0]["similarity"] if items else 0.0,
            "items": match[:6], "debunk_items": debunks[:3]}
def corroborate(text, exclude_domain=None):
    """Google News search; if the first search finds no matching story, up to two shorter searches are added
    and all results are merged. Every headline seen is kept in `seen` (so the matching rule can be re-checked)."""
    lg = lang_of(text); head = claim_head(text)
    queries = [query_from(text, 9)]; seen, keys = [], set(); errors = []
    def add(q):
        try:
            for x in _rss(q, lg):
                k = (x["title"], x["domain"])
                if k not in keys: keys.add(k); seen.append(x)
        except Exception as e:
            errors.append(str(e)[:120])
    add(queries[0])
    if summarise_news(head, seen, exclude_domain)["n_matching"] + summarise_news(head, seen, exclude_domain)["n_debunks"] == 0:
        for q in short_queries(text):
            queries.append(q); add(q)
    if errors and not seen:
        return {"ok": False, "error": errors[0], "query": queries[0], "queries": queries, "items": [], "seen": []}
    out = {"ok": True, "query": queries[0], "queries": queries}
    out.update(summarise_news(head, seen, exclude_domain))
    out["seen"] = [{k: x[k] for k in ("title", "domain", "band")} for x in seen[:60]]
    return out

def gather(text, url_domain=None):
    t0 = time.time()
    fc = fact_check(text); co = corroborate(text, exclude_domain=url_domain)
    return {"fact_check": fc, "corroboration": co, "evidence_ms": int((time.time() - t0) * 1000)}
