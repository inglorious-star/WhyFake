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
       lookalike links (".invalid" endings: reserved names that can never exist, so no real
       site is contacted), compare mode, an Uncertain case (P(real) between 0.40 and 0.60),
       very short text, invalid links, a private address, a language WhyFake does not read.
  3. Browser tests (only if Microsoft Edge is installed): opens the page in headless Edge and
     clicks through it with JavaScript: an analysis is saved in the browser history and can be
     searched, the Uncertain stamp is shown, the Bangla notice is shown, compare mode draws two
     columns, and after switching the interface to Bangla every page and the Source check panel
     show Bangla text. Edge runs with a throw-away profile, so the user's own browser data is
     never touched.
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
UNCERTAIN_TEXT = "Senators debated the health care bill for hours on Wednesday without reaching an agreement."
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
        self.assertIn(j["verdict"], ("real", "fake", "uncertain"))
        self.assertAlmostEqual(j["real_conf"] + j["fake_conf"], 100.0, delta=0.15)
        p = j["real_conf"] / 100
        expected = "fake" if p <= 0.40 else "real" if p >= 0.60 else "uncertain"
        self.assertEqual(j["verdict"], expected, "verdict must follow the 0.40 / 0.60 rule")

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

    def test_uncertain_case(self):
        code, j = predict(text=UNCERTAIN_TEXT)
        self.assertEqual(code, 200, j)
        self.assertEqual(j["verdict"], "uncertain")
        self.assertTrue(40 < j["real_conf"] < 60, j["real_conf"])
        self.assertFalse(j["low_coverage"])

    def test_very_short_text(self):
        code, j = predict(text="Hi")                          # under 10 characters
        self.assertEqual(code, 400)
        self.assertIn("at least 10 characters", j["error"])
        code, j = predict(text="Breaking news today")         # too few known words -> Uncertain in the page
        self.assertEqual(code, 200, j)
        self.assertTrue(j["low_coverage"])
        self.assertLess(j["known_terms"], 4)

    def test_invalid_url(self):
        code, j = predict(url="not a link")
        self.assertEqual(code, 422, j)
        self.assertEqual(j["stage"], "fetch")
        self.assertIn("http:// or https://", j["error"])
        self.assertEqual(j["source_check"]["status"], "invalid")
        code, j = predict(url="ftp://example.com/file.txt")
        self.assertEqual(code, 422, j)
        self.assertIn("http:// or https://", j["error"])

    def test_private_address_refused(self):
        code, j = predict(url=f"http://127.0.0.1:{Server.port}/api/health")
        self.assertEqual(code, 422, j)
        self.assertIn("private or local network", j["error"])

    def test_lookalike_urls(self):
        for url, (outlet, trick) in LOOKALIKES.items():
            with self.subTest(url=url):
                code, j = predict(url=url)
                self.assertEqual(code, 422, j)                # the site cannot exist, download fails...
                self.assertIn("Could not find the website", j["error"])
                s = j["source_check"]                          # ...but the source check is still returned
                self.assertEqual(s["status"], "lookalike")
                self.assertEqual(s["outlet"], outlet)
                self.assertEqual(s["trick"], trick)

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
        self.check_scores(j)


# ==================================================================================================
# 2. Browser tests (headless Edge)
# ==================================================================================================
EDGE_PATHS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

# English UI phrases that must NOT be visible anywhere once the interface is Bangla.
ENGLISH_UI = ["Check a story", "Headline or article", "Check news", "Verdict", "Writing-style cues",
              "Source check", "Search this headline", "Your text", "Why this result", "Claims to verify",
              "Copy report", "Check another", "Likely real", "Likely fake", "Uncertain", "Total checks",
              "Last 7 days", "Recent checks", "Search history", "Export CSV", "Clear all",
              "Default model", "How the verdict is decided", "System status", "Privacy",
              "Delete all my data", "How to spot fake news", "Tip of the day", "Lookalike of",
              "Known outlet", "Unknown source", "Could not find", "words in this text"]

HARNESS = r"""<!doctype html><meta charset="utf-8"><title>running</title>
<iframe id="f" style="width:1200px;height:900px"></iframe>
<script>
const CFG = __CFG__, OUT = {steps: []}, sleep = ms => new Promise(r => setTimeout(r, ms));
const f = document.getElementById('f');
let w, d, $;
async function until(fn, what, ms = 40000) {
  const t = Date.now();
  while (Date.now() - t < ms) { try { const v = fn(); if (v) return v } catch (e) {} await sleep(100) }
  throw new Error('timeout waiting for ' + what);
}
async function load() {
  const t = String(Date.now());
  f.src = CFG.base + '/?t=' + t;          // wait for THIS load, not the page that is being replaced
  await until(() => f.contentWindow.location.search === '?t=' + t
                    && f.contentWindow.document.readyState === 'complete' && f.contentWindow.lang
                    && f.contentWindow.document.querySelector('#go'), 'page load');
  w = f.contentWindow; d = w.document; $ = s => d.querySelector(s);
  w.addEventListener('error', e => (OUT.js_errors = OUT.js_errors || []).push(String(e.message)));
}
async function check(input, isUrl, compare) {
  $('#mode [data-m=' + (isUrl ? 'url' : 'text') + ']').click();
  if (isUrl) $('#url').value = input; else { $('#txt').value = input; $('#txt').dispatchEvent(new Event('input')) }
  $('#cmpchk').checked = !!compare; $('#uerr').textContent = ''; $('#res').classList.remove('show');
  $('#go').click();
  await until(() => !$('#go').disabled && ($('#res').classList.contains('show') || $('#uerr').textContent), 'result');
  await sleep(300);
  return {stamp: ($('#stampBox').textContent || '').trim(), pct: $('#pct').textContent,
          lang: $('#langline').textContent, notice_hidden: $('#bnnote').hidden, notice: $('#bnnote').textContent,
          vsub: $('#vsub').textContent, uerr: $('#uerr').textContent, cmp_hidden: $('#cmpcard').hidden,
          cmp_cols: d.querySelectorAll('#cmp .cmpcol').length, src: $('#srcbox').textContent,
          tok: $('#tokhead').textContent};
}
const view = v => { w.location.hash = v; return sleep(400) };
const visible = () => [...d.querySelectorAll('.view.on, aside, .top')].map(e => e.innerText).join('\n');
async function run() {
  await load();
  w.localStorage.clear();                       // throw-away profile anyway; start with empty history
  await load();
  OUT.english = await check(CFG.english, false, false);
  OUT.uncertain = await check(CFG.uncertain, false, false);
  OUT.compare = await check(CFG.reuters, false, true);
  OUT.bangla = await check(CFG.bangla, false, false);
  OUT.lookalike_en = await check(CFG.lookalike, true, false);
  // history: everything above except the failed link is saved, newest first, and can be searched
  const H = JSON.parse(w.localStorage.getItem('whyfake_history_v1') || '[]');
  OUT.history_store = H.map(h => ({v: h.v, lang: h.lang, text: h.text.slice(0, 30), cmp: !!h.cmp}));
  await view('history');
  OUT.history_items = d.querySelectorAll('#hlist .item').length;
  $('#hq').value = 'Senators'; $('#hq').dispatchEvent(new Event('input'));
  OUT.history_search = d.querySelectorAll('#hlist .item').length;
  $('#hf').value = 'unsure'; $('#hf').dispatchEvent(new Event('change'));
  OUT.history_filter = d.querySelectorAll('#hlist .item').length;
  $('#hq').value = ''; $('#hf').value = 'all'; $('#hq').dispatchEvent(new Event('input'));
  // switch the interface to Bangla
  await view('analyze');
  await check(CFG.bangla, false, false);       // a result on screen, then switch: it must be redrawn
  $('#lang').click(); await sleep(300);
  OUT.bn_redrawn = {stamp: $('#stampBox').textContent, vsub: $('#vsub').textContent, notice: $('#bnnote').textContent};
  OUT.bn_lookalike = await check(CFG.lookalike, true, false);
  OUT.bn_bangla = await check(CFG.bangla, false, false);
  OUT.bn_uncertain = await check(CFG.uncertain, false, false);
  OUT.bn_text = {analyze: visible()};
  for (const v of ['dashboard', 'claims', 'history', 'models', 'learn', 'admin']) {
    await view(v); if (v === 'models' || v === 'admin') await sleep(1500); OUT.bn_text[v] = visible();
  }
  OUT.bn_src = CFG.src.map(x => w.srcT(x));
  const trS = w.eval('trS'); OUT.bn_trS = CFG.server_msgs.map(m => trS(m));
  $('#lang').click(); await sleep(200);
  OUT.back_to_english = $('#nav [data-v=analyze] b').textContent;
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
        cfg = {"base": "", "english": ENGLISH_TEXT, "uncertain": UNCERTAIN_TEXT, "reuters": REUTERS_TEXT,
               "bangla": BANGLA_TEXT, "lookalike": next(iter(LOOKALIKES)),
               "src": [source_check.check_url(u) for u in SRC_EXAMPLES],
               "server_msgs": ["Could not find the website x.invalid. Check the link for typos.",
                               "The page was not found on bbc.com (HTTP 404). Check the link.",
                               "Please enter at least 10 characters, or paste a link.",
                               "Bangla model is trained on news from 2018-2020; results on recent news may be less reliable."]}
        import threading
        result = {"done": threading.Event()}
        proxy = start_proxy(HARNESS.replace("__CFG__", json.dumps(cfg, ensure_ascii=False)), result)
        url = f"http://127.0.0.1:{proxy.server_address[1]}/__test__"
        # Throw-away profile in tmp; only our own local pages are opened.
        cmd = [edge, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               f"--user-data-dir={os.path.join(tmp, 'profile')}", url]
        edge_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            finished = result["done"].wait(300)
        finally:
            edge_proc.kill()
            edge_proc.wait(20)
            proxy.shutdown()
            proxy.server_close()
            time.sleep(1)                              # let Edge release the profile folder
            shutil.rmtree(tmp, ignore_errors=True)
        if not finished:
            raise RuntimeError("the test page did not finish in Edge within 300 s")
        cls.out = result["out"]

    def test_page_ran_without_errors(self):
        self.assertNotIn("error", self.out, self.out.get("error"))
        self.assertFalse(self.out.get("js_errors"), self.out.get("js_errors"))

    def test_english_result_shown(self):
        r = self.out["english"]
        self.assertIn(r["stamp"], ("LIKELY REAL", "LIKELY FAKE", "UNCERTAIN"))
        self.assertIn("Language: English", r["lang"])
        self.assertTrue(r["notice_hidden"])

    def test_uncertain_stamp(self):
        r = self.out["uncertain"]
        self.assertEqual(r["stamp"], "UNCERTAIN")
        self.assertIn("between 40% and 60%", r["vsub"])

    def test_compare_columns(self):
        r = self.out["compare"]
        self.assertFalse(r["cmp_hidden"])
        self.assertEqual(r["cmp_cols"], 2)

    def test_bangla_notice_shown(self):
        r = self.out["bangla"]
        self.assertIn("বাংলা", r["lang"])
        self.assertFalse(r["notice_hidden"])
        self.assertIn("2018-2020", r["notice"])

    def test_lookalike_link_message(self):
        r = self.out["lookalike_en"]
        self.assertIn("Could not find the website", r["uerr"])
        self.assertIn("Lookalike of Prothom Alo", r["uerr"])

    def test_history_saved_and_searchable(self):
        store = self.out["history_store"]
        self.assertEqual(len(store), 4, store)             # 4 text checks; the failed link is not saved
        self.assertEqual(store[0]["lang"], "bn")           # newest first
        self.assertTrue(store[1]["cmp"])                   # compare result kept
        self.assertEqual(self.out["history_items"], 4)
        self.assertEqual(self.out["history_search"], 1)    # search "Senators"
        self.assertEqual(self.out["history_filter"], 1)    # ... and filter "Uncertain"

    def test_bangla_interface_everywhere(self):
        o = self.out
        self.assertEqual(o["bn_redrawn"]["stamp"], "সম্ভবত আসল" if o["bangla"]["stamp"] == "LIKELY REAL"
                         else {"LIKELY FAKE": "সম্ভবত ভুয়া", "UNCERTAIN": "অনিশ্চিত"}[o["bangla"]["stamp"]])
        self.assertIn("বাংলা মডেলটি", o["bn_redrawn"]["notice"])
        self.assertIn("নকল", o["bn_lookalike"]["uerr"])
        self.assertIn("খুঁজে পাওয়া যায়নি", o["bn_lookalike"]["uerr"])
        self.assertEqual(o["bn_uncertain"]["stamp"], "অনিশ্চিত")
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
                self.assertRegex(t["reason"], "[\u0980-\u09FF]")
        for m in self.out["bn_trS"]:
            self.assertRegex(m, "[\u0980-\u09FF]", m)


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
