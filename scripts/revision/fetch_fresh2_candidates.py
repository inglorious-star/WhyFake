# Collects fresh (2026-11-01 onwards) candidate items from public RSS feeds of fact-checkers (fake claims)
# and news outlets (real news). Output: data/fresh2_candidates_" + STAMP + ".csv  -- final 60 are picked from this.
import csv, html, re, os, urllib.request, email.utils, datetime as dt
import xml.etree.ElementTree as ET
os.chdir(os.path.dirname(os.path.abspath(__file__)))
FEEDS = [
 # (lang, kind, name, url)
 ("en","fact","PolitiFact","https://www.politifact.com/rss/factchecks/"),
 ("en","fact","Snopes","https://www.snopes.com/feed/"),
 ("en","fact","Full Fact","https://fullfact.org/feed/"),
 ("en","fact","Lead Stories","https://leadstories.com/atom.xml"),
 ("en","fact","BOOM","https://www.boomlive.in/fact-check/feed"),
 ("en","fact","FactCheck.org","https://www.factcheck.org/feed/"),
 ("en","fact","AFP Fact Check","https://factcheck.afp.com/rss.xml"),
 ("bn","fact","Rumor Scanner","https://rumorscanner.com/feed"),
 ("bn","fact","Fact Watch","https://www.fact-watch.org/feed/"),
 ("bn","fact","Dismislab","https://dismislab.com/feed/"),
 ("bn","fact","BOOM Bangladesh","https://www.boombd.com/feed"),
 ("en","news","BBC World","https://feeds.bbci.co.uk/news/world/rss.xml"),
 ("en","news","Al Jazeera","https://www.aljazeera.com/xml/rss/all.xml"),
 ("en","news","The Guardian World","https://www.theguardian.com/world/rss"),
 ("en","news","NPR","https://feeds.npr.org/1001/rss.xml"),
 ("en","news","DW","https://rss.dw.com/rdf/rss-en-all"),
 ("en","news","ABC Australia","https://www.abc.net.au/news/feed/51120/rss.xml"),
 ("en","news","CBC","https://www.cbc.ca/webfeed/rss/rss-world"),
 ("en","news","The Hindu","https://www.thehindu.com/news/international/feeder/default.rss"),
 ("en","news","Dhaka Tribune","https://www.dhakatribune.com/feed"),
 ("en","news","The Business Standard","https://www.tbsnews.net/top-news/rss.xml"),
 ("en","news","New Age","https://www.newagebd.net/rss/rss.xml"),
 ("en","news","bdnews24","https://bdnews24.com/?widgetName=rssfeed&widgetId=1150&getXmlFeed=true"),
 ("bn","news","Prothom Alo","https://www.prothomalo.com/feed/"),
 ("bn","news","BBC Bangla","https://feeds.bbci.co.uk/bengali/rss.xml"),
 ("bn","news","Jugantor","https://www.jugantor.com/feed/rss.xml"),
 ("bn","news","Samakal","https://samakal.com/feed"),
 ("bn","news","Kaler Kantho","https://www.kalerkantho.com/rss.xml"),
 ("bn","news","Bangla Tribune","https://www.banglatribune.com/feed/"),
 ("bn","news","Dhaka Post","https://www.dhakapost.com/rss/rss.xml"),
 ("bn","news","Ittefaq","https://www.ittefaq.com.bd/feed/"),
 ("bn","news","DW Bangla","https://rss.dw.com/rdf/rss-bn-all"),
 ("bn","news","Jago News","https://www.jagonews24.com/rss/rss.xml"),
]
SINCE = dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)
STAMP = dt.datetime.now().strftime("%Y%m%d_%H%M")
def strip(s): return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(s or ""))).strip()
def pdate(s):
    s = (s or "").strip()
    try: return email.utils.parsedate_to_datetime(s)
    except Exception: pass
    try: return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception: return None
rows = []
for lang, kind, name, url in FEEDS:
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25).read()
        root = ET.fromstring(raw)
    except Exception as e:
        print("FAIL", name, str(e)[:80]); continue
    n = 0
    for it in root.iter():
        tag = it.tag.split("}")[-1]
        if tag not in ("item", "entry"): continue
        g = lambda k: next((c for c in it if c.tag.split("}")[-1] == k), None)
        title = strip(g("title").text if g("title") is not None else "")
        desc = g("description") or g("summary") or g("content")
        desc = strip(desc.text if desc is not None else "")
        link = g("link"); link = (link.text or link.get("href", "")) if link is not None else ""
        d = None
        for k in ("pubDate", "published", "updated", "date"):
            e = g(k)
            if e is not None and e.text: d = pdate(e.text); break
        if d and d.tzinfo is None: d = d.replace(tzinfo=dt.timezone.utc)
        if not d or d < SINCE: continue
        rows.append([lang, kind, name, d.date().isoformat(), title, desc[:900], link.strip()]); n += 1
    print("OK", name, n)
with open("data/fresh2_candidates_" + STAMP + ".csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["lang", "kind", "source", "date", "title", "description", "link"]); w.writerows(rows)
print("DONE", len(rows))
