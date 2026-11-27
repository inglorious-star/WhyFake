"""
tests/test_app.py  --  end-to-end tests of the WhyFake app (whyfake_app/)
=========================================================================
Which experiment: none. This checks the thesis web app (system part, Nakib), so that the
screenshots and the demo in the viva behave as the thesis says.

What it does
  1. Starts the real app (python whyfake_app/app.py) on a free port, exactly as a user would,
     and waits until /api/health answers.
  2. API tests: sends requests to /api/predict like the page does and checks the answers:
       English text, Bangla text (language detected + 2018-2020 notice), a real news link,
       compare mode, a Low-confidence case (P(real) between 0.35 and 0.65: still a verdict),
       "Not enough text to judge" (fewer than 2 known words), short text (2-3 known words: Low confidence), very short text, a language
       WhyFake does not read, and the link gate (2026-11-25): bad link formats, lookalike links
       and a satire site (red warning, nothing downloaded), an unlisted site (amber warning),
       "Analyze anyway" (force), a private address. Lookalike and unlisted links use the
       ".invalid" ending: reserved names that can never exist, so no real site is contacted.
     The news-article check (url_fetch.not_article_reason) is tested on made-up page data.
  3. Browser tests (only if Microsoft Edge is installed): opens the page in headless Edge and
     clicks through it with JavaScript: verdict card with confidence ("Likely fake · Low
     confidence (58% fake)"), Low confidence, Not enough text, compare columns, the Bangla notice,
     the red and amber link warnings and "Analyze anyway", the browser history (saved, searched,
     filtered; old "Uncertain" entries converted), the dashboard tiles, the whole interface in
     Bangla, and, at 375 px (phone) and 1280 px (laptop) width, every page and panel of the
     original interface (Analyze with hero, clock, XP, radar, source check, compare, claims;
     Claims; Dashboard; History; Models; Learn; System) plus the layout: no horizontal scrolling,
     nothing wider than the screen, and on the phone buttons at least 44 px tall and panels in
     one column. Light/Dark toggle (2026-11-25): the first visit follows the computer's setting, a click
     changes the theme and its newspaper background, the choice survives a reload, themes saved by older
     versions (midnight, neon, day, ocean, sunset) are converted, the label is translated in Bangla.
     Edge runs with a throw-away profile, so the user's own browser data is never touched.
     (Screenshots and the colour-contrast check of both themes: tests/ui_screenshots.py.)
  4. The preprocessing self-test (python whyfake_app/app.py --selftest), only if data/ exists.

What it reads: nothing from data/ except for the self-test. What it writes: nothing in the
project (a temporary folder for the Edge profile, deleted at the end). The test page is served by a
small helper server inside this test, in front of the app, so that page and app share one origin.

Run (from the fake_news_detection folder):
    python tests/test_app.py            all tests (about 1-2 minutes; the real link needs internet)
    python tests/test_app.py -v         with the name of every test
The real-link test is SKIPPED, not failed, when there is no internet connection.
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # .../fake_news_detection
APP = os.path.join(ROOT, "whyfake_app", "app.py")
sys.path.insert(0, os.path.join(ROOT, "whyfake_app"))
import source_check  # noqa: E402  (link-text check only; downloads nothing)

# --- test inputs (the models are frozen, so their scores are fixed) -------------------------------
ENGLISH_TEXT = ("Bangladesh Bank kept its policy rate unchanged on Thursday, the central bank said in a "
                "statement, citing easing food inflation. Officials said the rate would be reviewed again "
                "in January after new inflation data is published.")
REUTERS_TEXT = ("WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a bill to fund the government "
                "through December, officials said, avoiding a shutdown days before the deadline.")
LOW_CONF_TEXT = "Senators debated the health care bill for hours on Wednesday without reaching an agreement."
BANGLA_TEXT = ("ঢাকায় আজ সকালে বৃষ্টিতে বিভিন্ন সড়কে পানি জমে যায়। আবহাওয়া অধিদপ্তর জানিয়েছে, আগামী দুই দিন "
               "দেশের বিভিন্ন অঞ্চলে হালকা থেকে মাঝারি বৃষ্টি হতে পারে। সিটি করপোরেশন বলেছে, পানি সরাতে "
               "কর্মীরা কাজ করছেন।")
HINDI_TEXT = "दिल्ली में आज भारी बारिश हुई और कई सड़कों पर पानी भर गया। मौसम विभाग ने अगले दो दिन बारिश की चेतावनी दी है।"
REAL_URL = "https://www.aljazeera.com/news/2026/11/18/israeli-court-extends-gaza-doctor-abu-safias-detention-without-charge"
LOOKALIKES = {   # link -> (outlet, trick). ".invalid" is reserved (RFC 2606): no such site can exist.
    "https://prothomalo.com.news-today.invalid/article/1": ("Prothom Alo", "subdomain"),
    "https://www.bbc-news-update.invalid/world/1": ("BBC", "extra_words"),
    "https://www.prothomalo.invalid/x": ("Prothom Alo", "other_tld"),
}
# Links for the Bangla source-check text (checked from the link text only, never opened).
SRC_EXAMPLES = ["https://www.aljazeera.com/news/1", "https://www.theonion.com/x", "https://example.org/a",
                "https://pr0thomalo.com/x", "not a link", *LOOKALIKES]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """The app as a separate process, the same way run_whyfake.bat starts it."""
    proc = None
    port = None
    base = None

    @classmethod
    def start(cls):
        cls.port = free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        env = dict(os.environ, PORT=str(cls.port), PYTHONIOENCODING="utf-8")
        cls.log = tempfile.TemporaryFile()
        cls.proc = subprocess.Popen([sys.executable, APP], cwd=ROOT, env=env, stdout=cls.log,
                                    stderr=subprocess.STDOUT)
        deadline = time.time() + 120
        while time.time() < deadline:
            if cls.proc.poll() is not None:
                cls.log.seek(0)
                raise RuntimeError("app.py stopped while starting:\n" + cls.log.read().decode("utf-8", "replace"))
            try:
                urllib.request.urlopen(cls.base + "/api/health", timeout=2).read()
                return
            except OSError:
                time.sleep(0.5)
        raise RuntimeError("app.py did not answer within 120 s")

    @classmethod
    def stop(cls):
        if cls.proc and cls.proc.poll() is None:
            cls.proc.terminate()
            cls.proc.wait(10)
        cls.log.close()


def setUpModule():
    Server.start()


def tearDownModule():
    Server.stop()


def call(path, payload=None, timeout=30):
    """GET (payload None) or POST JSON. Returns (HTTP status, parsed JSON)."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(Server.base + path, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read().decode("utf-8"))


def predict(**payload):
    return call("/api/predict", payload)


# ==================================================================================================
# 1. API tests
# ==================================================================================================
class ApiTests(unittest.TestCase):

    def check_scores(self, j):
        self.assertIn(j["verdict"], ("real", "fake"))
        self.assertAlmostEqual(j["real_conf"] + j["fake_conf"], 100.0, delta=0.15)
        p = j["real_conf"] / 100
        self.assertEqual(j["verdict"], "real" if p >= 0.50 else "fake", "verdict must follow the 0.50 rule")
        conf = "high" if p >= 0.80 or p <= 0.20 else "medium" if p >= 0.65 or p <= 0.35 else "low"
        self.assertEqual(j["confidence"], conf, "confidence must follow the 0.80 / 0.65 / 0.35 / 0.20 rule")

    def test_health_and_models_page(self):
        code, j = call("/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(j["default_model"], "v2")
        self.assertTrue({"v2", "original", "short_view", "bangla"} <= set(j["models"]))
        self.assertFalse(j["stores_text"])
        code, j = call("/api/models")
        self.assertEqual(code, 200)
        for key in ("app", "thesis_cv", "ood", "bangla"):
            self.assertTrue(j[key], f"/api/models: {key} is empty (results CSV missing?)")

    def test_english_text(self):
        code, j = predict(text=ENGLISH_TEXT)
        self.assertEqual(code, 200, j)
        self.assertEqual(j["language"], "en")
        self.assertEqual(j["model_version"], "v2")           # default model
        self.check_scores(j)
        self.assertTrue(j["explanation"])
        self.assertTrue(j["toward_real"] or j["toward_fake"])
        self.assertNotIn("source_check", j)                  # text input: no link to check
        self.assertNotIn("notice", j)

    def test_bangla_text(self):
        code, j = predict(text=BANGLA_TEXT)
        self.assertEqual(code, 200, j)
        self.assertEqual(j["language"], "bn")
        self.assertEqual(j["model_version"], "bangla")
        self.assertGreater(j["bangla_share"], 30)
        self.assertIn("2018-2020", j.get("notice", ""))
        self.check_scores(j)

    def test_bangla_compare_is_english_only(self):
        code, j = predict(text=BANGLA_TEXT, compare=True)
        self.assertEqual(code, 200, j)
        self.assertNotIn("compare", j)
        self.assertIn("not available for Bangla", j["compare_note"])

    def test_other_language(self):
        code, j = predict(text=HINDI_TEXT)
        self.assertEqual(code, 200, j)
        self.assertEqual(j["unsupported"], "language")
        self.assertIn("English and Bangla", j["message"])

    def test_compare_mode(self):
        code, j = predict(text=REUTERS_TEXT, compare=True)
        self.assertEqual(code, 200, j)
        c = j["compare"]
        self.assertEqual(c["original"]["model_version"], "original")
        self.assertEqual(c["v2"]["model_version"], "v2")
        self.assertTrue(c["reuters_cue"])
        self.assertEqual(c["v2"]["real_conf"], j["real_conf"])   # main result is the v2 model
        code, j = predict(text=ENGLISH_TEXT, compare=True)
        self.assertFalse(j["compare"]["reuters_cue"])

    def test_low_confidence_case(self):
        """P(real) near 0.50: still a decisive verdict, but with Low confidence (no "uncertain" any more)."""
        code, j = predict(text=LOW_CONF_TEXT)
        self.assertEqual(code, 200, j)
        self.assertTrue(35 < j["real_conf"] < 65, j["real_conf"])
        self.assertEqual(j["confidence"], "low")
        self.check_scores(j)
        self.assertFalse(j["low_coverage"])

    def test_very_short_text(self):
        code, j = predict(text="Hi")                          # under 10 characters
        self.assertEqual(code, 400)
        self.assertIn("at least 10 characters", j["error"])
        code, j = predict(text="Zorblat quixtar news")        # fewer than 2 known words -> no verdict
        self.assertEqual(code, 200, j)
        self.assertTrue(j["low_coverage"])
        self.assertLess(j["known_terms"], 2)
        self.assertEqual(j["verdict"], "not_enough_text")
        self.assertIsNone(j["confidence"])

    def test_short_text_gets_low_confidence_verdict(self):
        """2026-11-27: 2-3 known words -> a verdict, always Low confidence, marked short_text."""
        code, j = predict(text="Breaking news today")
        self.assertEqual(code, 200, j)
        self.assertIn(j["known_terms"], (2, 3), j)
        self.assertIn(j["verdict"], ("real", "fake"))
        self.assertEqual(j["confidence"], "low")
        self.assertTrue(j["short_text"])
        self.assertFalse(j["low_coverage"])

    def test_invalid_url(self):
        """Gate step 1: the link format is checked before anything else."""
        for bad, words in (("not a link", "not a valid web address"),
                           ("ftp://example.com/file.txt", "http:// or https://"),
                           ("https://bbc", "not a real website name"),
                           ("https://exa_mple.com/x", "not a real website name")):
            with self.subTest(url=bad):
                code, j = predict(url=bad)
                self.assertEqual(code, 422, j)
                self.assertEqual(j["stage"], "format")
                self.assertIn(words, j["error"])
                self.assertNotIn("verdict", j)

    def test_private_address_refused(self):
        code, j = predict(url=f"http://127.0.0.1:{Server.port}/api/health")
        self.assertEqual(code, 200, j)                        # an IP is not a known outlet -> amber gate
        self.assertEqual(j["gate"]["level"], "warning")
        code, j = predict(url=f"http://127.0.0.1:{Server.port}/api/health", force=True)
        self.assertEqual(code, 422, j)                        # "Analyze anyway": still never opened
        self.assertIn("private or local network", j["error"])

    def test_lookalike_urls(self):
        """Gate step 2: a lookalike stops BEFORE the download, with a red warning."""
        for url, (outlet, trick) in LOOKALIKES.items():
            with self.subTest(url=url):
                code, j = predict(url=url)
                self.assertEqual(code, 200, j)
                self.assertNotIn("verdict", j)
                self.assertNotIn("article", j)               # nothing was downloaded
                g = j["gate"]
                self.assertEqual(g["level"], "danger")
                self.assertEqual(g["message"], f"This link imitates {outlet}. It is not {outlet}'s official website.")
                s = j["source_check"]
                self.assertEqual(s["status"], "lookalike")
                self.assertEqual(s["outlet"], outlet)
                self.assertEqual(s["trick"], trick)
                code, j = predict(url=url, force=True)        # "Analyze the text anyway"
                self.assertEqual(code, 422, j)                # the site cannot exist, so the download fails
                self.assertIn("Could not find the website", j["error"])
                self.assertEqual(j["source_check"]["status"], "lookalike")

    def test_satire_and_unknown_gate(self):
        code, j = predict(url="https://www.theonion.com/some-story")
        self.assertEqual(code, 200, j)
        self.assertEqual(j["gate"]["level"], "danger")
        self.assertIn("The Onion", j["gate"]["message"])
        self.assertNotIn("verdict", j)
        code, j = predict(url="https://news.example.invalid/story/1")      # not on the list
        self.assertEqual(code, 200, j)
        self.assertEqual(j["gate"]["level"], "warning")
        self.assertEqual(j["gate"]["message"], "This site is not in our list of recognised news portals.")
        self.assertEqual(j["source_check"]["status"], "unknown")
        code, j = predict(url="https://news.example.invalid/story/1", force=True)   # "Analyze anyway"
        self.assertEqual(code, 422, j)
        self.assertEqual(j["stage"], "fetch")

    def test_real_url(self):
        code, j = predict(url=REAL_URL)
        if code == 422 and any(k in j.get("error", "") for k in
                               ("Could not find the website", "Could not connect", "did not answer")):
            self.skipTest("no internet connection: " + j["error"])
        self.assertEqual(code, 200, j)
        self.assertEqual(j["language"], "en")
        self.assertGreater(j["article"]["words"], 100)
        self.assertTrue(j["article"]["title"])
        self.assertEqual(j["source_check"]["status"], "known")
        self.assertEqual(j["source_check"]["outlet"], "Al Jazeera")
        self.assertNotIn("gate", j)                           # known outlet: analysed straight away
        self.check_scores(j)


class ArticleCheckTests(unittest.TestCase):
    """Gate step 3 (url_fetch.not_article_reason), on made-up page data: no download."""

    def test_rules(self):
        import url_fetch
        body = " ".join(["word"] * 150)
        ok = {"title": "Minister resigns", "text": body, "date": "2026-11-20", "pagetype": "article"}
        self.assertIsNone(url_fetch.not_article_reason(ok))
        self.assertIsNone(url_fetch.not_article_reason({**ok, "pagetype": ""}))           # no og:type: fine
        self.assertIsNone(url_fetch.not_article_reason({**ok, "pagetype": "website"}))    # has a date: fine
        self.assertIn("no headline", url_fetch.not_article_reason({**ok, "title": ""}))
        self.assertIn("only 119 words", url_fetch.not_article_reason({**ok, "text": " ".join(["w"] * 119)}))
        self.assertIn("website", url_fetch.not_article_reason({**ok, "pagetype": "website", "date": ""}))


# ==================================================================================================
# 2. Browser tests (headless Edge)
# ==================================================================================================
EDGE_PATHS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

# English UI phrases that must NOT be visible anywhere once the interface is Bangla.
ENGLISH_UI = ["Check a story", "Headline or article", "Check news", "Verdict", "Writing-style cues",
              "Source check", "Search this headline", "Your text", "Why this result", "Claims to verify",
              "Copy report", "Check another", "Likely real", "Likely fake", "Uncertain", "confidence",
              "Not enough text", "Not judged", "Total checks", "Last 7 days", "Recent checks", "Export CSV",
              "Clear all", "All results", "Low confidence", "Default model", "How the verdict is decided",
              "Checking a link", "System status", "Privacy", "Delete all my data", "How to spot fake news",
              "Tip of the day", "Lookalike of", "Known outlet", "Unknown source", "Could not find", "imitates",
              "not in our list", "Analyze anyway", "words of this text", "Source check list"]

# Every page and panel of the original interface. The browser test opens each page and records which of
# these are missing (not in the page, or not visible). "desktop" parts were already hidden on phones in the
# original design (side-menu logo, tip of the day, hero emoji), so they are checked at 1280 px only.
HARNESS = r"""<!doctype html><meta charset="utf-8"><title>running</title>
<iframe id="f" style="width:1280px;height:900px;border:0"></iframe>
<script>
const CFG = __CFG__, OUT = {}, sleep = ms => new Promise(r => setTimeout(r, ms));
const f = document.getElementById('f');
let w, d, $;
async function until(fn, what, ms = 40000) {
  const t = Date.now();
  while (Date.now() - t < ms) { try { const v = fn(); if (v) return v } catch (e) {} await sleep(100) }
  throw new Error('timeout waiting for ' + what);
}
async function load(width, height) {
  if (width) { f.style.width = width + 'px'; f.style.height = height + 'px' }
  const t = String(Date.now());
  f.src = CFG.base + '/?t=' + t;          // wait for THIS load, not the page that is being replaced
  await until(() => f.contentWindow.location.search === '?t=' + t
                    && f.contentWindow.document.readyState === 'complete' && f.contentWindow.lang
                    && f.contentWindow.document.querySelector('#go'), 'page load');
  w = f.contentWindow; d = w.document; $ = s => d.querySelector(s);
  w.addEventListener('error', e => (OUT.js_errors = OUT.js_errors || []).push(String(e.message)));
}
const done = () => !$('#go').disabled && ($('#res').classList.contains('show') || $('#uerr').textContent || !$('#gate').hidden);
function state() {
  return {stamp: $('#stampBox').textContent.trim(), pct: $('#pct').textContent, line: $('#vt').textContent,
          v: $('.verdict').dataset.v, res: $('#res').classList.contains('show'), lang: $('#langline').textContent,
          notice_hidden: $('#bnnote').hidden, notice: $('#bnnote').textContent, vsub: $('#vsub').textContent,
          uerr: $('#uerr').textContent, gate_hidden: $('#gate').hidden, gate: $('#gate').innerText,
          gate_danger: $('#gate').classList.contains('danger'), cmp_cols: d.querySelectorAll('#cmp .cmpcol').length,
          cmp_hidden: $('#cmpcard').hidden, cmp: $('#cmp').innerText, src: $('#srcbox').textContent,
          why_real: d.querySelectorAll('#both .toreal').length, why_fake: d.querySelectorAll('#both .tofake').length,
          radar: d.querySelectorAll('#radar polygon').length, claims: d.querySelectorAll('#claims .claim').length};
}
async function check(input, isUrl, compare) {
  $('#mode [data-m=' + (isUrl ? 'url' : 'text') + ']').click();
  if (isUrl) $('#url').value = input; else { $('#txt').value = input; $('#txt').dispatchEvent(new Event('input')) }
  $('#go').click();
  await sleep(50);
  await until(done, 'result');
  await sleep(300);
  if (compare) {                        // 2026-11-27: the comparison lives on the Models tab, not on Analyze
    $('#cmptxt').value = input; $('#cmpgo').click(); await sleep(50);
    await until(() => !$('#cmpgo').disabled && !$('#cmpcard').hidden, 'compare'); await sleep(200);
  }
  return state();
}
async function anyway() {               // press "Analyze anyway" / "Analyze the text anyway" on the gate
  $('#gatego').click(); await sleep(50); await until(done, 'result after Analyze anyway'); await sleep(200); return state();
}
const view = async v => { w.location.hash = v; await sleep(400); if (v === 'models' || v === 'admin') await sleep(1200) };
const visible = () => [...d.querySelectorAll('.view.on, aside, .top')].map(e => e.innerText).join('\n');
const vis = e => { if (!e) return false; const r = e.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(e).visibility !== 'hidden' };
const all = (s, n) => { const l = [...d.querySelectorAll(s)]; return (n == null ? l.length > 0 : l.length === n) && l.every(vis) };
const PARTS = {
  every: {'side/bottom menu with 7 pages': () => all('#nav button', 7), 'clock': () => vis($('#clock')) && /\d/.test($('#clock').textContent),
          'XP level, streak and bar': () => vis($('.xp')) && /\d/.test($('#lvl').textContent) && /\d/.test($('#strk').textContent),
          'EN/বাংলা button': () => vis($('#lang')),
          'Light/Dark toggle (44 px)': () => vis($('#thm')) && $('#thm').getBoundingClientRect().height >= 44 && /^(Light|Dark|লাইট|ডার্ক)$/.test($('#thm').innerText.trim())},
  desktop: {'brand logo in the side menu': () => vis($('aside .brand')), 'tip of the day': () => vis($('.tipc')) && $('#dtip').textContent.length > 10,
            'hero emoji': () => vis($('.hero .emo'))},
  analyze: {'hero banner': () => vis($('.hero')), 'News text | Article URL tabs': () => all('#mode button', 2), 'text box': () => vis($('#txt')),
            'model choice': () => vis($('#model')), 'no compare checkbox on Analyze': () => !$('#cmpchk'), 'Clear + Check news buttons': () => vis($('#clear')) && vis($('#go')),
            '3 example chips': () => all('[data-ex]', 3), 'verdict card with stamp': () => vis($('#stampBox .stamp')) && vis($('#pct')),
            'Real / Fake bars': () => vis($('#rb')) && vis($('#fb')), 'writing-style radar': () => vis($('#radar')) && d.querySelectorAll('#radar polygon').length >= 4,
            'source check card + Google News button': () => vis($('#srccard')) && vis($('#gnews')),
            'your text with highlights': () => vis($('#marked')), 'why this result: words toward real and fake': () => all('#both .chip'),
            'writing-style pills': () => all('#signals .pill'), 'claims to verify': () => all('#claims .claim'), 'copy report + check another': () => vis($('#copy')) && vis($('#again')),
            'model note': () => vis($('#demo'))},
  claims: {'claim explorer': () => all('#claims2 .claim')},
  dashboard: {'4 stat tiles': () => all('#stats .stat', 4), '7-day chart': () => all('#chart .col', 7), 'recent checks': () => all('#recent tr')},
  history: {'search box': () => vis($('#hq')), 'filter': () => vis($('#hf')), 'Export CSV': () => vis($('#csv')), 'Clear all': () => vis($('#hclear')), 'history items': () => all('#hlist .item')},
  models: {'M4 table': () => all('#oodtab tr') && !/Loading/.test($('#oodtab').textContent), 'compare box (text + Compare button)': () => vis($('#cmptxt')) && vis($('#cmpgo')), 'compare card, 2 columns': () => all('#cmp .cmpcol', 2), 'short-view table': () => all('#mtab tr') && !/Loading/.test($('#mtab').textContent),
           'bias audit table': () => all('#cvtab tr') && !/Loading/.test($('#cvtab').textContent), 'Bangla table': () => all('#bntab tr') && !/Loading/.test($('#bntab').textContent),
           'verdict rule card with confidence table': () => /80% or more/.test($('#v-models').innerText)},
  learn: {'5 habit cards': () => all('#learn .card', 5)},
  admin: {'system status rows': () => d.querySelectorAll('#sysrows tr').length >= 6 && vis($('#sysrows')), 'Export / Print / Delete buttons': () => vis($('#csv2')) && vis($('#wipe'))}
};
const PAGES = ['analyze', 'claims', 'dashboard', 'history', 'models', 'learn', 'admin'];
// Layout at one screen size: horizontal scrolling and elements sticking out (both sizes); on a phone also
// tap targets under 44 px tall and cards that sit side by side instead of in one column.
function layout(page) {
  const vw = d.documentElement.clientWidth, phone = vw <= 600, o = {page, scroll_x: d.documentElement.scrollWidth - vw, wide: [], small: [], side_by_side: []};
  for (const e of d.querySelectorAll('body *')) {
    const r = e.getBoundingClientRect(); if (!r.width || e.closest('[hidden]') || getComputedStyle(e).visibility === 'hidden') continue;
    if (r.right > vw + 1 || r.left < -1) o.wide.push(e.tagName + '#' + e.id + '.' + e.className + ' ' + Math.round(r.left) + '..' + Math.round(r.right));
    let t = e.matches('button, select, input, textarea, label.cmpchk') ? e : null;
    if (t && t.matches('input[type=checkbox]')) t = null;            // its label is the tap target
    if (phone && t && r.height < 44) o.small.push(e.tagName + '#' + e.id + '.' + e.className + ' "' + (e.textContent || '').trim().slice(0, 20) + '" ' + Math.round(r.width) + 'x' + Math.round(r.height));
  }
  if (phone) {
    const cards = [...d.querySelectorAll('.view.on .card:not(.stat), .view.on .stat')].filter(vis).filter(c => !c.parentElement.closest('.card'));
    for (const a of cards) for (const b of cards) { const p = a.getBoundingClientRect(), q = b.getBoundingClientRect();
      if (a !== b && p.left < q.left && p.right > q.left - 1 && !(p.bottom <= q.top || q.bottom <= p.top) && !(a.classList.contains('stat') && b.classList.contains('stat'))) o.side_by_side.push((a.id || a.className) + ' | ' + (b.id || b.className)) }
  }
  return o;
}
// One screen size: fill the page (checks + compare), then open every page, record missing panels and layout.
async function screen(width, height) {
  await load(width, height); w.localStorage.clear(); await load(width, height);
  const L = {width, pages: [], missing: {}, checked: {}};
  L.pages.push(layout('analyze (empty)'));
  $('#mode [data-m=url]').click(); L.pages.push(layout('analyze (link tab)')); $('#mode [data-m=text]').click();
  await check(CFG.lowconf, false, false);
  await check(CFG.reuters, false, true);                 // compare on: both columns shown
  await sleep(900);                                      // smooth scroll to the result
  const r = d.querySelector('.verdict').getBoundingClientRect();
  L.verdict = {top: Math.round(r.top), bottom: Math.round(r.bottom), viewport: w.innerHeight};
  for (const p of PAGES) {
    if (p !== 'analyze') await view(p);
    const groups = ['every', p].concat(width > 860 ? ['desktop'] : []).filter(g => g !== 'desktop' || p === 'analyze');
    L.missing[p] = []; L.checked[p] = [];
    for (const g of groups) for (const [name, fn] of Object.entries(PARTS[g])) { L.checked[p].push(name); let ok = false; try { ok = fn() } catch (e) {} if (!ok) L.missing[p].push(name) }
    L.pages.push(layout(p));
  }
  await view('analyze');
  await check(CFG.lookalike, true, false); L.pages.push(layout('analyze (red link warning)'));
  await check(CFG.unknown, true, false); L.pages.push(layout('analyze (amber link warning)'));
  L.gate_button = (() => { const b = $('#gatego').getBoundingClientRect(); return Math.round(b.height) })();
  return L;
}
async function run() {
  await load(1280, 900);
  w.localStorage.clear();                       // throw-away profile anyway; start with empty history
  await load();
  // Light/Dark toggle (2026-11-25): first visit follows the computer, a click is saved and survives a reload,
  // themes saved by older versions are converted (midnight/neon -> dark, day/ocean/sunset -> light).
  const T0 = {system: w.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light', first: d.documentElement.dataset.t,
              first_saved: w.localStorage.getItem('whyfake_theme'), first_label: $('#thm').innerText.trim()};
  $('#thm').click(); await sleep(100);
  T0.clicked = d.documentElement.dataset.t; T0.clicked_label = $('#thm').innerText.trim(); T0.saved = w.localStorage.getItem('whyfake_theme');
  T0.bg = getComputedStyle(d.body, '::before').backgroundImage;
  await load(); T0.after_reload = d.documentElement.dataset.t;
  $('#thm').click(); await sleep(100); await load(); T0.after_second_click = d.documentElement.dataset.t;
  T0.old = {};
  for (const old of ['midnight', 'neon', 'day', 'ocean', 'sunset', 'rubbish']) {
    w.localStorage.setItem('whyfake_theme', JSON.stringify(old)); await load();
    T0.old[old] = [d.documentElement.dataset.t, w.localStorage.getItem('whyfake_theme')];
  }
  OUT.theme = T0;
  w.localStorage.clear(); await load();
  OUT.english = await check(CFG.english, false, false);
  OUT.lowconf = await check(CFG.lowconf, false, false);
  OUT.compare = await check(CFG.reuters, false, true);
  OUT.bangla = await check(CFG.bangla, false, false);
  OUT.short = await check(CFG.short, false, false);
  OUT.lookalike = await check(CFG.lookalike, true, false);
  OUT.lookalike_forced = await anyway();
  OUT.unknown = await check(CFG.unknown, true, false);
  OUT.unknown_forced = await anyway();
  OUT.bad_link = await check('not a link', true, false);
  // history: the 5 text checks are saved, newest first; gate warnings and failed links are not
  const H = JSON.parse(w.localStorage.getItem('whyfake_history_v1') || '[]');
  OUT.history_store = H.map(h => ({v: h.v, c: h.c, lang: h.lang, text: h.text.slice(0, 30), cmp: !!h.cmp}));
  await view('history');
  const n = () => d.querySelectorAll('#hlist .item').length, setf = v => { $('#hf').value = v; $('#hf').dispatchEvent(new Event('change')); return n() };
  OUT.history_items = n();
  $('#hq').value = 'Senators'; $('#hq').dispatchEvent(new Event('input')); OUT.history_search = n();
  $('#hq').value = ''; OUT.history_filter = {real: setf('real'), fake: setf('fake'), low: setf('low'), none: setf('none')};
  OUT.history_options = [...d.querySelectorAll('#hf option')].map(o => o.textContent);
  setf('all');
  await view('dashboard');
  OUT.dashboard = [...d.querySelectorAll('#stats .stat span')].map(e => e.textContent);
  // old history entries with the retired "Uncertain" verdict are converted with the 0.50 rule
  w.localStorage.setItem('whyfake_history_v1', JSON.stringify([{id: 1, ts: Date.now(), text: 'old', v: 'unsure', conf: 55, real_conf: 55, fake_conf: 45, model: 'v2'},
                                                               {id: 2, ts: Date.now(), text: 'old2', v: 'unsure', conf: 58, real_conf: 42, fake_conf: 58, model: 'v2'}]));
  await load(); await view('history');
  OUT.migrated = [...d.querySelectorAll('#hlist .meta')].map(e => e.textContent.split(' · ').slice(0, 2).join(' · '));
  w.localStorage.clear(); await load();
  // switch the interface to Bangla
  await check(CFG.bangla, false, false);       // a result on screen, then switch: it must be redrawn
  $('#lang').click(); await sleep(300);
  OUT.bn_redrawn = state();
  OUT.bn_lookalike = await check(CFG.lookalike, true, false);
  OUT.bn_lookalike_forced = await anyway();
  OUT.bn_bangla = await check(CFG.bangla, false, false);
  OUT.bn_short = await check(CFG.short, false, false);
  OUT.bn_lowconf = await check(CFG.lowconf, false, true);
  OUT.bn_text = {analyze: visible()};
  OUT.bn_unknown = await check(CFG.unknown, true, false);
  OUT.bn_text.gate = visible();
  for (const v of ['dashboard', 'claims', 'history', 'models', 'learn', 'admin']) { await view(v); OUT.bn_text[v] = visible() }
  OUT.bn_src = CFG.src.map(x => w.srcT(x));
  const trS = w.eval('trS'); OUT.bn_trS = CFG.server_msgs.map(m => trS(m));
  $('#lang').click(); await sleep(200);
  $('#lang').click(); await sleep(200); OUT.theme.bn_label = $('#thm').innerText.trim(); $('#lang').click(); await sleep(200);
  OUT.back_to_english = $('#nav [data-v=analyze] b').textContent;
  // every page and panel, and the layout, at a phone width and a laptop width
  OUT.layout = [await screen(375, 812), await screen(1280, 900)];
}
run().catch(e => OUT.error = String(e && e.stack || e)).finally(() =>
  fetch('/__result__', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(OUT)}));
</script>"""


def start_proxy(harness_html, result):
    """A tiny local web server that serves the test page at /__test__ and passes every other
    request on to the app. Page and app then have the same origin, so the test page may read
    and click the app page in its frame (browsers block this between different origins)."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _forward(self, data=None):
            if self.path.startswith("/__test__"):
                return self._send(200, harness_html.encode("utf-8"), "text/html; charset=utf-8")
            req = urllib.request.Request(Server.base + self.path, data=data,
                                         headers={"Content-Type": self.headers.get("Content-Type", "")})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    self._send(r.status, r.read(), r.headers.get("Content-Type", ""))
            except urllib.error.HTTPError as e:
                with e:
                    self._send(e.code, e.read(), e.headers.get("Content-Type", ""))

        def do_GET(self):
            self._forward()

        def do_POST(self):
            if self.path == "/__result__":         # the test page sends what it recorded
                result["out"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
                result["done"].set()
                return self._send(200, b"{}", "application/json")
            self._forward(self.rfile.read(int(self.headers.get("Content-Length", 0))))

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@unittest.skipUnless(any(os.path.exists(p) for p in EDGE_PATHS), "Microsoft Edge not installed")
class BrowserTests(unittest.TestCase):
    """One run of the page in headless Edge; each test checks one part of what it recorded."""
    out = None

    @classmethod
    def setUpClass(cls):
        edge = next(p for p in EDGE_PATHS if os.path.exists(p))
        tmp = tempfile.mkdtemp(prefix="whyfake_test_")
        cfg = {"base": "", "english": ENGLISH_TEXT, "lowconf": LOW_CONF_TEXT, "reuters": REUTERS_TEXT,
               "bangla": BANGLA_TEXT, "short": "Zorblat quixtar news", "lookalike": next(iter(LOOKALIKES)),
               "unknown": "https://news.example.invalid/story/1",
               "src": [source_check.check_url(u) for u in SRC_EXAMPLES],
               "server_msgs": ["Could not find the website x.invalid. Check the link for typos.",
                               "The page was not found on bbc.com (HTTP 404). Check the link.",
                               "Please enter at least 10 characters, or paste a link.",
                               "Bangla model is trained on news from 2018-2020; results on recent news may be less reliable.",
                               "This is not a valid web address. A link looks like https://www.example.com/news/story",
                               "“bbc” is not a real website name (it should look like example.com). Check the link.",
                               "This page doesn't look like a news article: it has no headline. Paste the article text instead.",
                               "This page doesn't look like a news article: it has only 80 words of text (a news "
                               "article has at least 120). Paste the article text instead.",
                               "This page doesn't look like a news article: WhyFake found no article text on it (it may "
                               "be a homepage, a video, a paywall or a page built by JavaScript). Paste the article text instead."]}
        import threading
        result = {"done": threading.Event()}
        proxy = start_proxy(HARNESS.replace("__CFG__", json.dumps(cfg, ensure_ascii=False)), result)
        url = f"http://127.0.0.1:{proxy.server_address[1]}/__test__"
        # Throw-away profile in tmp; only our own local pages are opened.
        cmd = [edge, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               "--window-size=1400,1000", f"--user-data-dir={os.path.join(tmp, 'profile')}", url]
        edge_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            finished = result["done"].wait(400)
        finally:
            edge_proc.kill()
            edge_proc.wait(20)
            proxy.shutdown()
            proxy.server_close()
            time.sleep(1)                              # let Edge release the profile folder
            shutil.rmtree(tmp, ignore_errors=True)
        if not finished:
            raise RuntimeError("the test page did not finish in Edge within 400 s")
        cls.out = result["out"]
        if os.environ.get("WHYFAKE_TEST_DUMP"):        # for debugging: save everything the page recorded
            with open(os.environ["WHYFAKE_TEST_DUMP"], "w", encoding="utf-8") as fh:
                json.dump(cls.out, fh, ensure_ascii=False, indent=1)

    def test_page_ran_without_errors(self):
        self.assertNotIn("error", self.out, self.out.get("error"))
        self.assertFalse(self.out.get("js_errors"), self.out.get("js_errors"))

    def test_verdict_card(self):
        r = self.out["english"]
        self.assertIn(r["stamp"], ("LIKELY REAL", "LIKELY FAKE"))
        self.assertRegex(r["line"], r"^Likely (real|fake) · (High|Medium|Low) confidence \(\d+(\.\d)?% (real|fake)\)$")
        self.assertEqual(r["v"], "real" if r["stamp"] == "LIKELY REAL" else "fake")
        self.assertRegex(r["pct"], r"^\d+(\.\d)?%$")
        self.assertIn("English", r["lang"])
        self.assertTrue(r["notice_hidden"])
        self.assertGreater(r["why_real"] + r["why_fake"], 0)
        self.assertGreaterEqual(r["radar"], 4, "the writing-style radar is drawn")
        self.assertGreater(r["claims"], 0)
        self.assertTrue(r["cmp_hidden"], "compare result only after Compare on the Models tab")

    def test_low_confidence_has_a_verdict(self):
        r = self.out["lowconf"]
        self.assertIn(r["stamp"], ("LIKELY REAL", "LIKELY FAKE"))
        self.assertIn(" · Low confidence (", r["line"])
        for k, o in self.out.items():
            if isinstance(o, dict) and "stamp" in o:
                self.assertNotIn("UNCERTAIN", o["stamp"], k)
                self.assertNotIn("ncertain", o["line"] + o["vsub"] + o["cmp"], k)

    def test_not_enough_text(self):
        r = self.out["short"]
        self.assertEqual(r["stamp"], "NOT JUDGED")
        self.assertEqual(r["line"], "Not enough text to judge")
        self.assertEqual(r["v"], "none")
        self.assertEqual(r["pct"], "—")
        self.assertIn("Paste the full article", r["vsub"])

    def test_compare_columns(self):
        r = self.out["compare"]
        self.assertFalse(r["cmp_hidden"])
        self.assertEqual(r["cmp_cols"], 2)
        self.assertIn("confidence (", r["cmp"])
        self.assertIn("50% or more", r["cmp"])

    def test_bangla_notice_shown(self):
        r = self.out["bangla"]
        self.assertIn("Bangla", r["lang"])
        self.assertFalse(r["notice_hidden"])
        self.assertIn("2018-2020", r["notice"])

    def test_link_gate(self):
        o = self.out
        r = o["lookalike"]                               # red warning, nothing analysed or downloaded
        self.assertFalse(r["gate_hidden"])
        self.assertTrue(r["gate_danger"])
        self.assertIn("This link imitates Prothom Alo. It is not Prothom Alo's official website.", r["gate"])
        self.assertIn("Lookalike of Prothom Alo", r["gate"])
        self.assertIn("Analyze the text anyway", r["gate"])
        self.assertFalse(r["res"])
        self.assertIn("Could not find the website", o["lookalike_forced"]["uerr"])   # after "anyway"
        self.assertIn("Lookalike of Prothom Alo", o["lookalike_forced"]["uerr"])
        self.assertTrue(o["lookalike_forced"]["gate_hidden"])
        r = o["unknown"]                                 # amber warning
        self.assertFalse(r["gate_hidden"])
        self.assertFalse(r["gate_danger"])
        self.assertIn("This site is not in our list of recognised news portals.", r["gate"])
        self.assertIn("Analyze anyway", r["gate"])
        self.assertIn("Could not find the website", o["unknown_forced"]["uerr"])
        self.assertIn("not a valid web address", o["bad_link"]["uerr"])

    def test_history_dashboard_and_migration(self):
        o, store = self.out, self.out["history_store"]
        self.assertEqual(len(store), 5, store)             # 5 text checks; gates and failed links are not saved
        self.assertEqual(store[1]["lang"], "bn")           # newest first: [short, bangla, reuters, lowconf, english]
        self.assertEqual(store[0]["v"], "none")
        self.assertFalse(store[2].get("cmp"))           # Analyze no longer compares (moved to Models, 2026-11-27)
        self.assertTrue(all(h["v"] in ("real", "fake", "none") for h in store))
        self.assertEqual(o["history_items"], 5)
        self.assertEqual(o["history_search"], 1)           # search "Senators"
        f = o["history_filter"]
        self.assertEqual(f["real"], sum(h["v"] == "real" for h in store))
        self.assertEqual(f["fake"], sum(h["v"] == "fake" for h in store))
        self.assertEqual(f["low"], sum(h["c"] == "low" for h in store))
        self.assertGreaterEqual(f["low"], 1)
        self.assertEqual(f["none"], 1)
        self.assertNotIn("Uncertain", " ".join(o["history_options"]))
        self.assertEqual(o["dashboard"], ["Total checks", "Likely real", "Likely fake", "Low confidence"])
        self.assertEqual(o["migrated"], ["Likely real · Low confidence (55% real)",
                                         "Likely fake · Low confidence (58% fake)"])

    def test_theme_toggle(self):
        t = self.out["theme"]
        other = {"light": "dark", "dark": "light"}
        self.assertEqual(t["first"], t["system"], "first visit must follow the computer's setting")
        self.assertIsNone(t["first_saved"], "nothing is saved before the user chooses")
        self.assertEqual(t["first_label"], t["system"].capitalize())
        self.assertEqual(t["clicked"], other[t["system"]])
        self.assertEqual(t["clicked_label"], t["clicked"].capitalize())
        self.assertEqual(t["saved"], json.dumps(t["clicked"]))
        self.assertIn(f"news-{t['clicked']}.svg", t["bg"], "newspaper background of the theme")
        self.assertEqual(t["after_reload"], t["clicked"], "choice remembered after reload")
        self.assertEqual(t["after_second_click"], t["system"])
        for old, theme in {"midnight": "dark", "neon": "dark", "day": "light", "ocean": "light", "sunset": "light"}.items():
            self.assertEqual(t["old"][old], [theme, json.dumps(theme)], old)
        self.assertEqual(t["old"]["rubbish"], [t["system"], None])
        self.assertIn(t["bn_label"], ("লাইট", "ডার্ক"))

    def test_bangla_interface_everywhere(self):
        o = self.out
        bn_stamp = {"LIKELY REAL": "সম্ভবত আসল", "LIKELY FAKE": "সম্ভবত ভুয়া"}
        self.assertEqual(o["bn_redrawn"]["stamp"], bn_stamp[o["bangla"]["stamp"]])
        self.assertIn("আস্থা", o["bn_redrawn"]["line"])
        self.assertIn("বাংলা মডেলটি", o["bn_redrawn"]["notice"])
        self.assertIn("নকল", o["bn_lookalike"]["gate"])
        self.assertIn("খুঁজে পাওয়া যায়নি", o["bn_lookalike_forced"]["uerr"])
        self.assertEqual(o["bn_short"]["line"], "বিচার করার মতো যথেষ্ট লেখা নেই")
        self.assertIn("কম আস্থা", o["bn_lowconf"]["line"])
        self.assertIn("তালিকায় নেই", o["bn_unknown"]["gate"])
        for page, text in o["bn_text"].items():
            for phrase in ENGLISH_UI:
                with self.subTest(page=page, phrase=phrase):
                    self.assertNotIn(phrase, text)
        self.assertEqual(o["back_to_english"], "Analyze")

    def test_bangla_source_check_text(self):
        for x, t in zip([source_check.check_url(u) for u in SRC_EXAMPLES], self.out["bn_src"]):
            with self.subTest(url=x["host"] or x["label"]):
                self.assertNotEqual(t["reason"], x["reason"], "reason was not translated")
                self.assertNotEqual(t["label"], x["label"], "label was not translated")
                self.assertRegex(t["reason"], "[ঀ-৿]")
        for m in self.out["bn_trS"]:
            self.assertRegex(m, "[ঀ-৿]", m)

    def test_every_old_page_and_panel_present(self):
        """The original interface is kept: every page and panel is there and visible, on a phone and a laptop."""
        for L in self.out["layout"]:
            self.assertEqual(sorted(L["checked"]), sorted(["analyze", "claims", "dashboard", "history", "models",
                                                          "learn", "admin"]))
            for page, missing in L["missing"].items():
                with self.subTest(width=L["width"], page=page):
                    self.assertEqual(missing, [], f"missing at {L['width']} px on {page}")

    def test_layout_phone_and_laptop(self):
        for L in self.out["layout"]:
            for p in L["pages"]:
                with self.subTest(width=L["width"], page=p["page"]):
                    self.assertLessEqual(p["scroll_x"], 0, "horizontal scrolling")
                    self.assertEqual(p["wide"], [], "elements wider than the screen")
                    self.assertEqual(p["small"], [], "buttons less than 44 px tall (phone)")
                    self.assertEqual(p["side_by_side"], [], "panels must stack in one column (phone)")
        phone = self.out["layout"][0]
        self.assertGreaterEqual(phone["gate_button"], 44)

# ==================================================================================================
# 3. Preprocessing self-test (needs data/)
# ==================================================================================================
class SelfTest(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(os.path.join(ROOT, "data", "clean_v2.csv")), "data/ not available")
    def test_preprocessing_identical_to_training(self):
        r = subprocess.run([sys.executable, APP, "--selftest"], cwd=ROOT, capture_output=True, timeout=900,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        out = r.stdout.decode("utf-8", "replace")
        self.assertEqual(r.returncode, 0, out)
        self.assertIn("SELFTEST PASSED", out)


if __name__ == "__main__":
    unittest.main()
