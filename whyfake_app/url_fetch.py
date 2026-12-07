"""
url_fetch.py  --  download a news article from a link and extract its text
=========================================================================
Used by the WhyFake app (URL input) and by scripts/12_url_latency.py.

fetch_article(url) returns {"url", "final_url", "title", "text", "date", "pagetype", "words",
"fetch_ms", "extract_ms"} or raises FetchError with a message a user can act on.
validate_link(url) is the app's first step for a link (format only, nothing downloaded).
not_article_reason(article) is the app's last step: is the downloaded page a news article?

The app's order for a link (since 2026-11-25): validate_link -> source check
(source_check.py, before any download) -> fetch_article -> not_article_reason -> model.

How it works
  1. Check the link: it must start with http:// or https://.
  2. Download the page with trafilatura's download pool, which refuses to
     connect to private or local addresses (127.0.0.1, 192.168.x.x, ...), so a
     public server running WhyFake cannot be used to probe its own network.
  3. Hard 10-second budget for the whole download, redirects included (at most
     5 redirects). Every step gets only the time that is left, and the download
     is stopped if the budget runs out while the page is still arriving.
     (Exception: looking up the website's name (DNS) has no timeout in Python;
     it is normally a few milliseconds.)
  4. Refuse answers that are not a normal web page: HTTP errors (403, 404, 5xx),
     non-HTML files (PDF, images) and pages over 5 MB.
  5. trafilatura.bare_extraction() pulls out the headline and the article body,
     leaving out menus, adverts and comments (the same extractor as
     scripts/10_fetch_ood_articles.py). Fewer than 30 words of body text means
     the page is probably not an article (a homepage, a video page, a paywall or a
     page built by JavaScript), and the user is told to paste the text instead.
  6. not_article_reason() (used by the app, not by scripts 12 and 14) is stricter: a news
     article needs a headline AND at least 120 words of body text. If the page says what
     it is (og:type, which trafilatura reads as "pagetype") and that is not an article
     (e.g. "website" for a homepage, "video.other"), and the page also has no publication
     date, it is not treated as an article either. Pages without og:type are judged on
     headline + length alone.

The download is done here, not with trafilatura.fetch_url(), because fetch_url()
returns only None on any failure. Doing it here gives the user the reason.
"""

import re
import time
import warnings
from urllib.parse import unquote, urljoin, urlsplit

import certifi
import urllib3

# urllib3 warns at import that optional SOCKS-proxy support is missing; WhyFake uses no proxy.
warnings.filterwarnings("ignore", category=urllib3.exceptions.DependencyWarning)
import trafilatura  # noqa: E402
from trafilatura.downloads import create_pool  # noqa: E402

TIMEOUT_S = 10.0
MAX_REDIRECTS = 5
MAX_BYTES = 5_000_000
MIN_WORDS = 30            # fewer -> no article text at all (scripts 12 and 14 use this limit)
MIN_ARTICLE_WORDS = 120   # the app's news-article check (not_article_reason)
ARTICLE_TYPES = {"article", "news", "newsarticle", "blogposting", "reportagenewsarticle"}
NOT_ARTICLE = "This page doesn't look like a news article"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) WhyFake/1.0 (student fact-check app)",
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
    "Accept-Language": "en;q=0.9",
}

# One shared pool; connections to non-public IP addresses are refused on every hop.
_POOL = create_pool(ssrf_protection=True, ca_certs=certifi.where(), cert_reqs="CERT_REQUIRED")


class FetchError(Exception):
    """A download or extraction problem, with a message meant for the user."""


def _check_link(url):
    try:
        parts = urlsplit(url)
        ok = parts.scheme in ("http", "https") and parts.hostname and " " not in url
        parts.port                                    # raises ValueError for a bad port
    except ValueError:
        ok = False
    if not ok:
        raise FetchError("Enter a full link that starts with http:// or https://")
    return parts.hostname


def validate_link(url):
    """Step 1 for a link: is it a well-formed web address? Returns the link (with https://
    added if the user left it out) or raises FetchError. Nothing is downloaded.
    Checks: http or https; a host name made of valid labels (letters, digits, hyphens,
    not starting or ending with a hyphen, at most 63 characters each) with at least two
    labels, and an ending (top-level domain) of 2+ letters, like example.com. Non-Latin
    names (IDN) are checked in their punycode form. A bare IP address passes this format
    check; the source check then marks it as not a news site."""
    url = (url or "").strip()
    if not url:
        raise FetchError("Paste a link to a news article.")
    if "://" not in url:
        url = "https://" + url               # "bbc.com/news/..." -> "https://bbc.com/news/..."
    bad = ("This is not a valid web address. A link looks like "
           "https://www.example.com/news/story")
    try:
        parts = urlsplit(url)
        parts.port                            # raises ValueError for a bad port
        host = parts.hostname or ""
    except ValueError:
        raise FetchError(bad)
    if parts.scheme not in ("http", "https"):
        raise FetchError("Enter a full link that starts with http:// or https://")
    if not host or any(c.isspace() for c in url):
        raise FetchError(bad)
    if re.fullmatch(r"[\d.]+", host) or ":" in host:          # IPv4 / IPv6 literal
        return url
    try:
        ascii_host = host.rstrip(".").encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise FetchError(bad)
    labels = ascii_host.split(".")
    ok = len(labels) >= 2 and all(re.fullmatch(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?", l) for l in labels)
    tld = labels[-1]
    if not ok or not (re.fullmatch(r"[a-z]{2,63}", tld) or re.fullmatch(r"xn--[a-z0-9-]{2,59}", tld)):
        raise FetchError(f"“{host}” is not a real website name (it should look like example.com). "
                         "Check the link.")
    return url


def not_article_reason(article):
    """Step 3 for a link: None if the downloaded page looks like a news article,
    else a short reason (shown after NOT_ARTICLE)."""
    body_words = len((article.get("text") or "").split())
    if not (article.get("title") or "").strip():
        return "it has no headline"
    if body_words < MIN_ARTICLE_WORDS:
        return f"it has only {body_words} words of text (a news article has at least {MIN_ARTICLE_WORDS})"
    kind = (article.get("pagetype") or "").strip().lower()
    if kind and kind not in ARTICLE_TYPES and not article.get("date"):
        return f"the page calls itself “{kind}”, not an article, and has no publication date"
    return None


def _status_message(status, host):
    if status in (401, 403):
        return (f"{host} refused the request (HTTP {status}). The site may block automated "
                "access or need a login. Paste the article text instead.")
    if status in (404, 410):
        return f"The page was not found on {host} (HTTP {status}). Check the link."
    if status == 429:
        return f"{host} says too many requests (HTTP 429). Wait a minute and try again."
    if status >= 500:
        return f"{host} had a server error (HTTP {status}). Try again later."
    return f"{host} answered with HTTP {status} instead of the page."


def _download(url, deadline):
    """Follow redirects by hand so that each hop is checked and timed. Returns (bytes, final_url)."""
    for _ in range(MAX_REDIRECTS + 1):
        host = _check_link(url)
        left = deadline - time.monotonic()
        if left <= 0:
            raise FetchError(f"{host} did not answer within {TIMEOUT_S:.0f} seconds.")
        try:
            resp = _POOL.request("GET", url, headers=HEADERS, redirect=False, retries=False,
                                 timeout=urllib3.Timeout(total=left), preload_content=False)
        # Order matters: in urllib3 2.x NewConnectionError is a subclass of ConnectTimeoutError.
        except urllib3.exceptions.NameResolutionError:
            raise FetchError(f"Could not find the website {host}. Check the link for typos.")
        except urllib3.exceptions.NewConnectionError as e:
            if "SSRF protection" in str(e):
                raise FetchError("That link points to a private or local network address, "
                                 "which WhyFake does not open.")
            raise FetchError(f"Could not connect to {host}. Check the link or your internet connection.")
        except (urllib3.exceptions.ConnectTimeoutError, urllib3.exceptions.ReadTimeoutError,
                TimeoutError):
            raise FetchError(f"{host} did not answer within {TIMEOUT_S:.0f} seconds.")
        except urllib3.exceptions.SSLError:
            raise FetchError(f"The security certificate of {host} could not be verified, "
                             "so WhyFake did not open the page.")
        except urllib3.exceptions.HTTPError:
            raise FetchError(f"The connection to {host} failed. Try again, or paste the article text.")

        try:
            if resp.status in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
                url = urljoin(url, resp.headers["Location"])
                continue
            if resp.status != 200:
                raise FetchError(_status_message(resp.status, host))
            ctype = resp.headers.get("Content-Type", "").lower()
            if ctype and "html" not in ctype and "xml" not in ctype:
                raise FetchError(f"The link is not a web page (it is {ctype.split(';')[0]}). "
                                 "Paste the article text instead.")
            chunks, size = [], 0
            try:
                for chunk in resp.stream(65536):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise FetchError("The page is larger than 5 MB, so WhyFake did not read it.")
                    if time.monotonic() > deadline:
                        raise FetchError(f"{host} did not send the page within {TIMEOUT_S:.0f} seconds.")
                    chunks.append(chunk)
            except (urllib3.exceptions.ReadTimeoutError, TimeoutError):
                raise FetchError(f"{host} did not send the page within {TIMEOUT_S:.0f} seconds.")
            except urllib3.exceptions.HTTPError:
                raise FetchError(f"The connection to {host} broke while the page was loading. Try again.")
            return b"".join(chunks), url
        finally:
            # Close instead of reusing the connection: a redirect or error body may be unread.
            resp.close()
            resp.release_conn()
    raise FetchError(f"The link redirected more than {MAX_REDIRECTS} times, so WhyFake stopped.")


def fetch_article(url, timeout=TIMEOUT_S):
    url = (url or "").strip()
    if url and "://" not in url:
        url = "https://" + url               # "bbc.com/news/..." -> "https://bbc.com/news/..."
    _check_link(url)

    t0 = time.perf_counter()
    html, final_url = _download(url, time.monotonic() + timeout)
    t1 = time.perf_counter()
    doc = trafilatura.bare_extraction(html, url=final_url, include_comments=False,
                                      include_tables=False, with_metadata=True)
    t2 = time.perf_counter()

    if doc is not None and not isinstance(doc, dict):   # trafilatura >= 2.0 returns a Document
        doc = doc.as_dict()
    title = ((doc or {}).get("title") or "").strip()
    text = ((doc or {}).get("text") or "").strip()
    words = len(text.split())
    if words < MIN_WORDS:
        raise FetchError(NOT_ARTICLE + ": WhyFake found no article text on it (it may be a homepage, "
                         "a video, a paywall or a page built by JavaScript). Paste the article text instead.")
    return {"url": url, "final_url": final_url, "title": title, "text": text,
            "date": ((doc or {}).get("date") or ""),          # publication date if the page has one
            "pagetype": ((doc or {}).get("pagetype") or ""),  # og:type if the page has one
            "words": words + len(title.split()),
            "fetch_ms": round((t1 - t0) * 1000, 1), "extract_ms": round((t2 - t1) * 1000, 1)}


def headline_from_link(url):
    """Many news links carry the headline in the address itself (e.g. parbattanews.com/সীমান্তে-...-নিহত/).
    When the site refuses the download, this reads that text from the link only (nothing is downloaded),
    so the page can offer it as the headline to check. Returns "" when the link has no readable headline."""
    try:
        path = unquote(urlsplit(url).path or "")
    except Exception:
        return ""
    parts = [p for p in path.split("/") if p.strip()]
    best = ""
    for p in parts:
        p = re.sub(r"\.(html?|php|aspx?|details)$", "", p, flags=re.I)
        words = [w for w in re.split(r"[-_+\s]+", p) if w and not w.isdigit()]
        if len(words) >= 3 and any(re.search(r"[A-Za-zঀ-৿]{2,}", w) for w in words):
            cand = " ".join(words)
            if len(cand) > len(best):
                best = cand
    return best[:300]
