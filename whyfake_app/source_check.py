"""
source_check.py  --  who published this link?  (WhyFake, experiment M7)
=======================================================================
Used by the WhyFake app (the "Source check" panel) and by scripts/15_source_check.py.
It looks ONLY at the link text. It never downloads anything, and it never
changes the model's verdict: it answers a different question ("which website is
this?"), not "is this article true?".

check_url(url) returns a dict:
    status   "known" | "lookalike" | "satire" | "unknown" | "invalid"
    label    "Known outlet" | "Lookalike of <outlet>" | "Known satire/fake source"
             | "Unknown source" | "Not a valid link"
    outlet   outlet name for known / lookalike / satire, else ""
    host     the website name, punycode decoded (what the user really visits)
    registered_domain   the part of the host that someone registers and owns
    trick    for lookalikes: which trick was found (see below), else ""
    reason   one plain sentence for the user

Steps
  1. Read the host from the link (a link without "http://" is accepted too),
     lowercase it, decode punycode ("xn--..." labels are how browsers send
     non-Latin letters).
  2. Registered domain = the name someone owns. Usually the last two labels
     (news.example.com -> example.com), but three when the ending is a
     two-part country ending such as .com.bd or .co.uk
     (ittefaq.com.bd), or a free hosting service where every user gets
     their own sub-name (motikontho.wordpress.com). The endings are a small
     hand-picked part of the Public Suffix List (SUFFIXES below), enough for the
     sites WhyFake meets; the full list (the tldextract package) is not installed
     here and would need an internet download.
     This is what catches "prothomalo.com.fake-site.net": its owner is
     fake-site.net, not Prothom Alo.
  3. Known outlet / known satire: the host is a listed domain or one of its
     sub-sites (www., m., bangla., ...), and the path matches if the entry has
     one (BBC Bangla = bbc.com/bengali). The most specific entry wins.
  4. Otherwise, lookalike tests against every listed outlet, in this order:
       non_latin     the host has non-Latin letters (e.g. Cyrillic "о") that look
                     like a listed name once mapped to Latin
       subdomain     a listed domain (or its name, if 4+ letters) is used as a
                     sub-name of someone else's domain
       other_tld     same name, different ending (prothomalo.net)
       char_swap     same name after undoing 1->l, 0->o, rn->m, vv->w, cl->d
                     (pr0thomalo, jugantor -> jugantor with rn)
       extra_words   listed name + only filler words such as news, 24, live, bd,
                     today, online, bangla (prothomalo-news, banglaprothomalo)
       edit_distance at most 2 letters different (insert, delete, change, swap
                     two neighbours) for names of 8+ letters, at most 1 for 6-7
                     letters, and never for names of 5 letters or fewer (changed
                     2026-11-25 from "1 for 5-7, 0 for 4 or fewer"). Short names get a
                     stricter limit because one letter turns them into another real
                     name (bbc / abc / cbc, itvbd, ...). The limit was chosen before
                     the evaluation was re-run.
     An entry with "lookalike_check": false in trusted_sources.json is recognised
     as a known outlet but is not used for these tests: ABC News lives on
     abcnews.go.com, whose registered domain go.com belongs to Disney as a whole, so
     "go" would otherwise become an outlet name to compare every site against.
  5. Nothing matched -> "Unknown source". That is NOT a warning that the site
     is fake: most real news sites are simply not on the list.
"""

import json
import os
import re
import unicodedata
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES_JSON = os.path.join(HERE, "trusted_sources.json")

# Endings under which people register names (a small part of the Public Suffix List)
# and hosting services that give every user a sub-name.
SUFFIXES = {
    "com.bd", "net.bd", "org.bd", "gov.bd", "edu.bd", "ac.bd", "info.bd", "co.bd",
    "co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au", "co.in", "net.in",
    "org.in", "gov.in", "co.jp", "com.pk", "com.co", "com.my", "co.za", "com.sg", "co.nz",
    "com.br", "com.np", "com.tr", "com.cn",
    # hosting services (each user's sub-name is a separate site)
    "wordpress.com", "blogspot.com", "github.io", "netlify.app", "pages.dev", "web.app",
    "wixsite.com", "weebly.com",
}

# Non-Latin and special Latin letters that look like Latin ones (Cyrillic, Greek, others).
CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ӏ": "l", "к": "k", "м": "m", "т": "t",
    "ν": "v", "ο": "o", "α": "a", "ρ": "p", "τ": "t", "ι": "i", "κ": "k", "υ": "u",
    "ε": "e", "ı": "i", "ɡ": "g", "ɑ": "a", "ʟ": "l",
}
# Latin look-alike swaps that typosquatters use.
SWAPS = [("rn", "m"), ("vv", "w"), ("cl", "d"), ("1", "l"), ("|", "l"), ("0", "o")]
FILLER = ["24x7", "breaking", "bangladesh", "official", "english", "updates", "update",
          "bangla", "online", "latest", "portal", "today", "daily", "world", "news", "live",
          "info", "now", "the", "web", "net", "tv", "bd", "en", "hd", "24"]


def _load_sources(path=SOURCES_JSON):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["trusted"], data["satire_or_fake"]


TRUSTED, SATIRE = _load_sources()


# ---------------------------------------------------------------------------
# Host and registered domain
# ---------------------------------------------------------------------------
def decode_host(host):
    """Lowercase, strip the trailing dot, decode punycode labels ('xn--...')."""
    out = []
    for label in host.lower().strip(".").split("."):
        if label.startswith("xn--"):
            try:
                label = label[4:].encode("ascii").decode("punycode")
            except (UnicodeError, ValueError):
                pass
        out.append(label)
    return ".".join(out)


def registered_domain(host):
    """All listed endings have two labels: if the host ends in one, the owned name has three."""
    labels = host.split(".")
    if len(labels) > 2 and ".".join(labels[-2:]) in SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def split_domain(domain):
    """'ittefaq.com.bd' -> ('ittefaq', 'com.bd'); 'prothomalo.com' -> ('prothomalo', 'com')."""
    label, _, suffix = domain.partition(".")
    return label, suffix


def to_latin(s):
    """Map look-alike letters to Latin; drop accents (é -> e)."""
    s = unicodedata.normalize("NFKC", s)
    s = "".join(CONFUSABLES.get(ch, ch) for ch in s)
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def skeleton(name):
    s = name.replace("-", "")
    for a, b in SWAPS:
        s = s.replace(a, b)
    return s


def only_filler(rest):
    """True if rest (hyphens removed) is made only of filler words."""
    rest = rest.replace("-", "")
    if not rest:
        return False
    i = 0
    while i < len(rest):
        for w in FILLER:
            if rest.startswith(w, i):
                i += len(w)
                break
        else:
            return False
    return True


def edit_distance(a, b):
    """Optimal string alignment distance: insert, delete, change, swap neighbours = 1 each."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def allowed_distance(name):
    """Edit-distance lookalikes only for outlet names of 6+ letters (2 edits for 8+)."""
    return 2 if len(name) >= 8 else 1 if len(name) >= 6 else 0


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------
def _listed(host, path, entries):
    """Most specific entry whose domain is host or a parent of host (and whose path matches)."""
    best = None
    for e in entries:
        d, p = e["domain"], e.get("path", "")
        if (host == d or host.endswith("." + d)) and (not p or path == p or path.startswith(p + "/")):
            score = len(d) + len(p)
            if best is None or score > best[0]:
                best = (score, e)
    return best[1] if best else None


def _outlets():
    """One (name, label, suffix, domain) per listed registered domain. The name is that of the
    entry for the bare domain (bbc.com -> BBC, not BBC News Bangla), else of the first entry."""
    out = {}
    for e in TRUSTED:
        if e.get("lookalike_check") is False:
            continue
        dom = registered_domain(e["domain"])
        if dom not in out or (e["domain"] == dom and not e.get("path")):
            out[dom] = e["name"]
    return [(name, *split_domain(dom), dom) for dom, name in out.items()]


OUTLETS = _outlets()


def find_lookalike(host, reg):
    """(trick, outlet name, outlet domain, detail) or None."""
    label, suffix = split_domain(reg)
    sub = host[: -len(reg)].rstrip(".") if host != reg else ""
    sub_labels = sub.split(".") if sub else []
    ascii_host = all(ord(c) < 128 for c in host)
    latin_label = to_latin(label)

    if not ascii_host:
        for name, ol, os_, od in OUTLETS:
            if latin_label == ol or skeleton(latin_label) == skeleton(ol) or to_latin(host).endswith(od):
                try:
                    code = host.encode("idna").decode("ascii")
                except UnicodeError:
                    code = host
                return "non_latin", name, od, ("it uses non-Latin letters that look like Latin ones "
                                               f"(the browser's real address is {code})")
    for name, ol, os_, od in OUTLETS:
        if od in sub or (len(ol) >= 4 and (ol in sub_labels or ol.replace("-", "") in
                                            [s.replace("-", "") for s in sub_labels])):
            return "subdomain", name, od, f"“{od}” is only the first part; the site really belongs to {reg}"
    for name, ol, os_, od in OUTLETS:
        if latin_label.replace("-", "") == ol.replace("-", "") and suffix != os_:
            return "other_tld", name, od, f"same name with a different ending (.{suffix} instead of .{os_})"
    for name, ol, os_, od in OUTLETS:
        if skeleton(latin_label) == skeleton(ol) and latin_label != ol:
            return "char_swap", name, od, "letters are swapped for look-alikes (like 1 for l, 0 for o, rn for m)"
    for name, ol, os_, od in OUTLETS:
        flat, ofl = latin_label.replace("-", ""), ol.replace("-", "")
        if len(ofl) >= 3 and flat != ofl and ofl in flat:
            before, _, after = flat.partition(ofl)
            if (not before or only_filler(before)) and (not after or only_filler(after)):
                return "extra_words", name, od, f"the outlet's name with extra words added (“{label}”)"
    best = None
    for name, ol, os_, od in OUTLETS:
        a, b = latin_label.replace("-", ""), ol.replace("-", "")
        k = allowed_distance(b)
        if a != b and k:
            dist = edit_distance(a, b)
            if dist <= k and (best is None or dist < best[0]):
                best = (dist, name, od)
    if best:
        dist, name, od = best
        return "edit_distance", name, od, f"{dist} letter{'s' if dist > 1 else ''} different from {od}"
    return None


def check_url(url):
    raw = (url or "").strip()
    if raw and "://" not in raw:
        raw = "http://" + raw
    try:
        parts = urlsplit(raw)
        host = parts.hostname or ""
    except ValueError:
        host = ""
    if not host or "." not in host:
        return {"status": "invalid", "label": "Not a valid link", "outlet": "", "host": host,
                "registered_domain": "", "trick": "", "reason": "This does not look like a web address."}
    host = decode_host(host)
    path = (parts.path or "/").lower()
    out = {"host": host, "registered_domain": "", "outlet": "", "trick": ""}
    if re.fullmatch(r"[\d.]+", host) or ":" in host:
        return {**out, "status": "unknown", "label": "Unknown source",
                "reason": "The link uses a bare IP address instead of a website name, which news sites do not do."}
    reg = registered_domain(host)
    out["registered_domain"] = reg

    e = _listed(host, path, SATIRE)
    if e:
        return {**out, "status": "satire", "label": "Known satire/fake source", "outlet": e["name"],
                "reason": f"{e['name']} is on WhyFake's list of satire or fake sites ({e['note']})."}
    e = _listed(host, path, TRUSTED)
    if e and e.get("type") == "fact_checker":
        return {**out, "status": "known", "kind": "fact_checker", "label": "Known fact-checker", "outlet": e["name"],
                "reason": f"This link is from {e['name']} ({e['domain']}), a fact-checking organisation on WhyFake's list. "
                          "Its articles usually explain a claim and give their own rating; read that rating too. "
                          "WhyFake checks the headline as a claim and leaves this site out of the news-coverage count."}
    if e:
        return {**out, "status": "known", "label": "Known outlet", "outlet": e["name"],
                "reason": f"This link is from {e['name']} ({e['domain']}{e.get('path', '')}), a news outlet on "
                          "WhyFake's list. A known outlet can still make mistakes, and the link does not "
                          "prove the text you see is theirs."}
    hit = find_lookalike(host, reg)
    if hit:
        trick, name, od, detail = hit
        return {**out, "status": "lookalike", "label": f"Lookalike of {name}", "outlet": name, "trick": trick,
                "reason": f"This site is {reg}, not {od}: {detail}. Fake sites copy real outlet names "
                          "this way. Open the real site yourself to compare."}
    return {**out, "status": "unknown", "label": "Unknown source",
            "reason": f"{reg} is not on WhyFake's list. That does not make it fake: most real news sites "
                      "are not listed. Check who runs the site and whether trusted outlets report the same story."}
