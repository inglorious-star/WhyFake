"""
tests/ui_screenshots.py  --  screenshots and colour-contrast check of the WhyFake page, Light and Dark theme
===========================================================================================================
Which experiment: none. This checks the look of the thesis web app (whyfake_app/) after the 2026-11-25 theme
change (Light and Dark only, newspaper background, "WhyFake?" wordmark).

What it does
  1. Starts the app (python whyfake_app/app.py) on a free port and opens it in headless Microsoft Edge
     with a throw-away profile. Edge is driven through its DevTools connection (a small WebSocket client
     written here with the Python standard library only).
  2. For each theme (light, dark) and each width (375 px phone, 1280 px laptop): runs two checks (one with
     compare mode on), adds a few history entries on earlier days so the 7-day chart has bars, then opens
     every page (Analyze, Claims, Dashboard, History, Models, Learn, System) and the red and amber link
     warnings, and saves screenshots of what a user sees on the screen (Analyze also scrolled down).
  3. Contrast check on every page: for every visible piece of text, the text colour against the colour
     behind it (the card, a tinted box, a gradient: every colour stop is tried). Where text sits directly on
     the newspaper background, the plain background AND the darkest (Light) / lightest (Dark) spot of the
     collage are tried (colours printed by make_background.py). WCAG rule: at least 4.5:1, or 3:1 for large
     text (24 px, or 18.7 px bold). Graphics: chart bars, radar shape and link-warning borders need 3:1.
  4. Theme behaviour: first visit follows the computer's setting (prefers-color-scheme, emulated light and
     dark), a click on the toggle is remembered after a reload, old saved themes (midnight, neon, day, ocean,
     sunset, rubbish) are converted without errors.

What it writes
  results/ui_screenshots/<theme>-<width>/NN-<page>.png    screenshots
  results/ui_screenshots/contrast_summary.csv            per theme, width and page: texts checked, lowest
                                                          ratio, which text, failures
  results/ui_screenshots/contrast_failures.csv           every text or graphic below the rule (header only
                                                          if there are none)
  results/ui_screenshots/theme_behaviour.csv             step 4, one row per case
It prints a short report and exits with code 1 if anything fails.

Run (from the fake_news_detection folder):  python tests/ui_screenshots.py      (about 1-2 minutes, offline)
"""
import base64
import csv
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_app import ROOT, Server, EDGE_PATHS, REUTERS_TEXT, ENGLISH_TEXT  # noqa: E402

OUT = os.path.join(ROOT, "results", "ui_screenshots")
# Darkest / lightest spot of each collage, from python whyfake_app/make_background.py (paper + most ink),
# plus the plain background colour. Text directly on the background must pass against all of them.
COLLAGE = {"light": ["#ece3cf", "#d6cbb3"], "dark": ["#1b2431", "#3a4557"]}
WIDTHS = [(375, 812), (1280, 900)]
PAGES = ["analyze", "claims", "dashboard", "history", "models", "learn", "admin"]


class CDP:
    """Minimal Chrome DevTools Protocol client over a WebSocket (RFC 6455), standard library only."""

    def __init__(self, ws_url):
        u = urllib.parse.urlparse(ws_url)
        self.sock = socket.create_connection((u.hostname, u.port), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}:{u.port}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        if b" 101 " not in head.split(b"\r\n")[0]:
            raise RuntimeError("WebSocket handshake failed: " + head.decode("latin-1"))
        self.n, self.events = 0, []

    def _read(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("DevTools connection closed")
            buf += chunk
        return bytes(buf)

    def _message(self):
        data = b""
        while True:
            b1, b2 = self._read(2)
            op, ln = b1 & 0x0F, b2 & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", self._read(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", self._read(8))[0]
            payload = self._read(ln)
            if op == 8:
                raise ConnectionError("DevTools connection closed")
            if op in (9, 10):           # ping / pong
                continue
            data += payload
            if b1 & 0x80:
                return json.loads(data.decode("utf-8"))

    def __call__(self, method, **params):
        self.n += 1
        msg = json.dumps({"id": self.n, "method": method, "params": params}).encode("utf-8")
        mask, n = os.urandom(4), len(msg)
        hdr = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n)
                               if n < 65536 else bytes([0x80 | 127]) + struct.pack(">Q", n))
        self.sock.sendall(hdr + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(msg)))
        while True:
            m = self._message()
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError(f"{method}: {m['error']}")
                return m["result"]
            self.events.append(m)

    def js(self, expr):
        """Run JavaScript in the page (promises are awaited) and return its value."""
        r = self("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError("page JavaScript failed: " + json.dumps(r["exceptionDetails"])[:800])
        return r["result"].get("value")


# Helpers that run inside the page. check() fills the text box (or link box), presses Check and waits.
PAGE_JS = r"""
window.__t = {
  sleep: ms => new Promise(r => setTimeout(r, ms)),
  async until(fn, what, ms = 40000) { const t = Date.now(); while (Date.now() - t < ms) { try { if (fn()) return } catch (e) {} await __t.sleep(100) } throw new Error('timeout: ' + what) },
  async check(input, isUrl, compare) {
    const $ = s => document.querySelector(s);
    $('#mode [data-m=' + (isUrl ? 'url' : 'text') + ']').click();
    if (isUrl) $('#url').value = input; else { $('#txt').value = input; $('#txt').dispatchEvent(new Event('input')) }
    $('#go').click(); await __t.sleep(60);
    await __t.until(() => !$('#go').disabled && ($('#res').classList.contains('show') || $('#uerr').textContent || !$('#gate').hidden), 'result');
    await __t.sleep(700);
    if (compare) { $('#cmptxt').value = input; $('#cmpgo').click(); await __t.sleep(60); await __t.until(() => !$('#cmpgo').disabled && !$('#cmpcard').hidden, 'compare'); }
  },
  async view(v) { location.hash = v; await __t.sleep(v === 'models' || v === 'admin' ? 1500 : 500) }
};
"""

# Contrast of every visible text on the current page. W = colours of the collage (text straight on it).
CONTRAST_JS = r"""
(W => {
  const P = s => { const o = []; const re = /rgba?\(([^)]+)\)|color\(srgb ([^)]+)\)/g; let m;
    while ((m = re.exec(s))) { const k = m[1] ? 1 : 255, v = (m[1] || m[2]).split(/[\s,\/]+/).filter(Boolean).map(Number);
      o.push([v[0] * k, v[1] * k, v[2] * k, v.length > 3 ? v[3] : 1]) } return o };
  const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)).concat(1);
  const over = (t, u, a = t[3]) => [0, 1, 2].map(i => t[i] * a + u[i] * (1 - a)).concat(1);
  const L = c => { const v = c.slice(0, 3).map(x => { x /= 255; return x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4 });
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2] };
  const R = (a, b) => { const x = L(a), y = L(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05) };
  const css = c => '#' + c.slice(0, 3).map(x => Math.round(x).toString(16).padStart(2, '0')).join('');
  // every colour that can be behind node e: its own and its ancestors' backgrounds, down to the collage
  function behind(e) {
    const layers = [];
    for (let n = e; n && n !== document.body && n !== document.documentElement; n = n.parentElement) {
      const cs = getComputedStyle(n), c = P(cs.backgroundColor)[0], g = /gradient/.test(cs.backgroundImage) ? P(cs.backgroundImage) : [];
      layers.push({c, g});
      if ((c && c[3] === 1) || (g.length && g.every(x => x[3] === 1))) break;
    }
    let base = null;
    const last = layers[layers.length - 1];
    if (!last || !((last.c && last.c[3] === 1) || (last.g.length && last.g.every(x => x[3] === 1)))) base = W.map(hex);
    let cand = base || [[255, 255, 255, 1]];
    for (const l of layers.reverse()) {
      if (l.c && l.c[3] > 0) cand = cand.map(u => over(l.c, u));
      if (l.g.length) cand = cand.flatMap(u => l.g.map(s => over(s, u)));
    }
    return cand;
  }
  const vis = e => { const r = e.getBoundingClientRect(); if (!r.width || !r.height || e.closest('[hidden]')) return false;
    const cs = getComputedStyle(e); return cs.visibility !== 'hidden' && cs.display !== 'none' };
  const rows = [];
  for (const e of document.querySelectorAll('body *')) {
    const svgText = e instanceof SVGTextElement, field = e.matches('input:not([type=checkbox]),select,textarea');
    const own = [...e.childNodes].filter(n => n.nodeType === 3).map(n => n.textContent).join('').trim();
    const text = field ? (e.value || (e.selectedOptions && e.selectedOptions[0] && e.selectedOptions[0].text) || '') : own;
    if (!/[\p{L}\p{N}?]/u.test(text) || !vis(e)) continue;
    if (e.closest('.view:not(.on)')) continue;
    const cs = getComputedStyle(e); let op = 1;
    for (let n = e; n; n = n.parentElement) op *= +getComputedStyle(n).opacity;
    const fg = P(svgText ? cs.fill : cs.color)[0]; if (!fg) continue;
    const size = parseFloat(cs.fontSize), bold = +cs.fontWeight >= 700, large = size >= 24 || (size >= 18.66 && bold);
    let worst = 99, wb = null;
    for (const b of behind(e)) { const r = R(over(fg, b, fg[3] * op), b); if (r < worst) { worst = r; wb = b } }
    rows.push({kind: 'text', sel: e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + (typeof e.className === 'string' && e.className ? '.' + e.className.trim().split(/\s+/).join('.') : ''),
               text: text.slice(0, 40), fg: css(fg), bg: wb ? css(wb) : '', ratio: Math.round(worst * 100) / 100, need: large ? 3 : 4.5});
  }
  // graphics (3:1): chart bars and radar shape on the card, link-warning borders on their box
  const probe = v => { const d = document.createElement('i'); d.style.color = 'var(' + v + ')'; document.body.appendChild(d);
    const c = P(getComputedStyle(d).color)[0]; d.remove(); return c };
  const pn = probe('--pn'), inn = probe('--in');
  for (const [name, v, bg] of [['chart bar real', '--ok', pn], ['chart bar fake', '--no', pn], ['chart bar not judged', '--mu', pn],
                               ['radar shape', '--sen', pn], ['amber link-warning border', '--un', inn], ['red link-warning border', '--no', inn],
                               ['WhyFake? red question mark', '--brand', pn]])
    rows.push({kind: 'graphic', sel: name, text: '', fg: css(probe(v)), bg: css(bg), ratio: Math.round(R(probe(v), bg) * 100) / 100, need: 3});
  return rows;
})
"""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def open_edge(tmp):
    edge = next(p for p in EDGE_PATHS if os.path.exists(p))
    port = free_port()
    proc = subprocess.Popen([edge, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                             f"--remote-debugging-port={port}", f"--user-data-dir={os.path.join(tmp, 'profile')}",
                             "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2).read())
            page = next(t for t in targets if t["type"] == "page")
            return proc, CDP(page["webSocketDebuggerUrl"])
        except (OSError, StopIteration, ValueError):
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("Edge did not open its DevTools port")


def load(cdp, base, reset=None):
    """Open the app; reset = None (keep storage) or a dict of localStorage values to start with."""
    cdp("Page.navigate", url=base + "/?t=" + str(time.time()))
    for _ in range(300):
        try:
            if cdp.js("document.readyState==='complete' && !!window.lang && !!document.querySelector('#go')"):
                break
        except RuntimeError:
            pass
        time.sleep(0.1)
    if reset is not None:
        cdp.js("localStorage.clear();" + "".join(f"localStorage.setItem({json.dumps(k)},{json.dumps(v)});" for k, v in reset.items()))
        return load(cdp, base)
    cdp.js(PAGE_JS)
    time.sleep(0.4)


def shot(cdp, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    time.sleep(0.25)
    with open(path, "wb") as fh:
        fh.write(base64.b64decode(cdp("Page.captureScreenshot", format="png")["data"]))


def theme_behaviour(cdp, base):
    """First visit follows the computer, the toggle is remembered, old saved themes are converted."""
    rows = []
    media = lambda v: cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": v}])
    cur = lambda: cdp.js("document.documentElement.dataset.t")
    saved = lambda: cdp.js("localStorage.getItem('whyfake_theme')")
    label = lambda: cdp.js("document.querySelector('#thm').innerText.trim()")
    for system in ("light", "dark"):
        media(system)
        load(cdp, base, reset={})
        rows.append({"case": f"first visit, computer set to {system}", "expected": system, "got": cur(),
                     "saved": saved(), "label": label()})
    media("dark")
    load(cdp, base, reset={})
    cdp.js("document.querySelector('#thm').click()")
    rows.append({"case": "click toggle (computer dark)", "expected": "light", "got": cur(), "saved": saved(), "label": label()})
    load(cdp, base)
    rows.append({"case": "reload after choosing light (computer dark)", "expected": "light", "got": cur(), "saved": saved(), "label": label()})
    cdp.js("document.querySelector('#thm').click()")
    load(cdp, base)
    rows.append({"case": "click again + reload", "expected": "dark", "got": cur(), "saved": saved(), "label": label()})
    cdp.js("document.querySelector('#lang').click()")
    rows.append({"case": "Bangla interface: toggle label", "expected": "dark", "got": cur(), "saved": saved(), "label": label()})
    cdp.js("document.querySelector('#lang').click()")
    media("light")
    for old, exp in [("midnight", "dark"), ("neon", "dark"), ("day", "light"), ("ocean", "light"), ("sunset", "light"),
                     ("rubbish", "light")]:
        load(cdp, base, reset={"whyfake_theme": json.dumps(old)})
        rows.append({"case": f"old saved theme '{old}' (computer light)", "expected": exp, "got": cur(), "saved": saved(), "label": label()})
    load(cdp, base, reset={"veritas_theme": json.dumps("neon")})
    rows.append({"case": "very old key veritas_theme 'neon'", "expected": "dark", "got": cur(), "saved": saved(), "label": label()})
    for r in rows:
        r["pass"] = r["got"] == r["expected"] and (r["saved"] in (None, json.dumps(r["expected"])) if "first" not in r["case"] and "rubbish" not in r["case"] else r["saved"] is None)
    return rows


def run_screen(cdp, base, theme, width, height, summary, failures):
    folder = os.path.join(OUT, f"{theme}-{width}")
    shutil.rmtree(folder, ignore_errors=True)
    cdp("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=2 if width <= 600 else 1,
        mobile=width <= 600)
    load(cdp, base, reset={"whyfake_theme": json.dumps(theme)})
    cdp.js("__t.check(" + json.dumps(ENGLISH_TEXT) + ", false, false)")
    cdp.js("(async () => { document.querySelector('[data-ex=fake]').click(); await __t.sleep(200); "
           "await __t.check(document.querySelector('#txt').value, false, true) })()")
    # a few history entries on earlier days (copies of today's), so the 7-day chart shows bars of each colour
    cdp.js("""(() => { const H = JSON.parse(localStorage.getItem('whyfake_history_v1') || '[]'); const vs = ['real', 'fake', 'none', 'real', 'fake'];
      for (let d = 1; d <= 6; d++) for (let k = 0; k < (d % 3) + 1; k++) { const h = Object.assign({}, H[k % H.length]);
        h.id = Date.now() + d * 10 + k; h.ts = Date.now() - d * 864e5; h.v = vs[(d + k) % 5]; if (h.v === 'none') h.c = null; H.push(h) }
      localStorage.setItem('whyfake_history_v1', JSON.stringify(H)); H.length && (window.H ? null : null) })()""")
    load(cdp, base)                                          # reload so the page reads the added history
    cdp.js("__t.check(document.querySelector('[data-ex=fake]') && (document.querySelector('[data-ex=fake]').click(), document.querySelector('#txt').value), false, true)")
    n = 0

    def record(page):
        rows = cdp.js(CONTRAST_JS + f"({json.dumps(COLLAGE[theme])})")
        texts = [r for r in rows if r["kind"] == "text"]
        bad = [r for r in rows if r["ratio"] < r["need"]]
        lo = min(texts, key=lambda r: r["ratio"] / r["need"]) if texts else None
        summary.append({"theme": theme, "width": width, "page": page, "texts_checked": len(texts),
                        "lowest_ratio": lo["ratio"] if lo else "", "lowest_needs": lo["need"] if lo else "",
                        "lowest_element": f'{lo["sel"]} "{lo["text"]}" {lo["fg"]} on {lo["bg"]}' if lo else "",
                        "failures": len(bad)})
        for r in bad:
            failures.append({"theme": theme, "width": width, "page": page, **r})
        if page == "analyze":                                # graphics rows once per screen size
            for r in rows:
                if r["kind"] == "graphic":
                    summary.append({"theme": theme, "width": width, "page": "graphic: " + r["sel"], "texts_checked": "",
                                    "lowest_ratio": r["ratio"], "lowest_needs": r["need"],
                                    "lowest_element": f'{r["fg"]} on {r["bg"]}', "failures": int(r["ratio"] < r["need"])})

    for page in PAGES:
        cdp.js(f"__t.view('{page}')")
        record(page)
        total = cdp.js("document.documentElement.scrollHeight")
        steps = 6 if page == "analyze" else (2 if page in ("models",) else 1)
        for k in range(steps):
            y = k * (height - 80)
            if k and y >= total - 40:
                break
            cdp.js(f"scrollTo(0,{y})")
            n += 1
            shot(cdp, os.path.join(folder, f"{n:02d}-{page}{'-' + str(k + 1) if steps > 1 else ''}.png"))
    cdp.js("__t.view('analyze')")
    for name, link in [("red-link-warning", "https://prothomalo.com.news-today.invalid/article/1"),
                       ("amber-link-warning", "https://news.example.invalid/story/1")]:
        cdp.js(f"__t.check({json.dumps(link)}, true, false)")
        cdp.js("document.querySelector('#gate').scrollIntoView({block:'center'})")
        record(name)
        n += 1
        shot(cdp, os.path.join(folder, f"{n:02d}-{name}.png"))
    errors = [e for e in cdp.events if e.get("method") == "Runtime.exceptionThrown"]
    cdp.events.clear()
    return errors


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Bangla labels on a Windows console
    if not any(os.path.exists(p) for p in EDGE_PATHS):
        sys.exit("Microsoft Edge is not installed")
    os.makedirs(OUT, exist_ok=True)
    Server.start()
    tmp = tempfile.mkdtemp(prefix="whyfake_shots_")
    proc, cdp = open_edge(tmp)
    summary, failures, js_errors = [], [], []
    try:
        cdp("Runtime.enable")
        cdp("Page.enable")
        behaviour = theme_behaviour(cdp, Server.base)
        js_errors += [e for e in cdp.events if e.get("method") == "Runtime.exceptionThrown"]
        cdp.events.clear()
        cdp("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
        for theme in ("light", "dark"):
            for width, height in WIDTHS:
                js_errors += run_screen(cdp, Server.base, theme, width, height, summary, failures)
                print(f"  {theme:5s} {width:4d} px: screenshots saved")
    finally:
        proc.kill()
        proc.wait(20)
        Server.stop()
        time.sleep(1)
        shutil.rmtree(tmp, ignore_errors=True)

    def write(name, rows, fields):
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    write("contrast_summary.csv", summary, ["theme", "width", "page", "texts_checked", "lowest_ratio", "lowest_needs",
                                            "lowest_element", "failures"])
    write("contrast_failures.csv", failures, ["theme", "width", "page", "kind", "sel", "text", "fg", "bg", "ratio", "need"])
    write("theme_behaviour.csv", behaviour, ["case", "expected", "got", "saved", "label", "pass"])

    print("\nTheme behaviour:")
    for r in behaviour:
        print(f"  {'ok  ' if r['pass'] else 'FAIL'} {r['case']}: {r['got']} (saved {r['saved']}, label {r['label']})")
    print(f"\nContrast: {sum(1 for s in summary if s['texts_checked'])} page views, "
          f"{sum(s['texts_checked'] or 0 for s in summary)} texts checked, {len(failures)} below the rule")
    for f in failures[:40]:
        print(f"  {f['theme']} {f['width']} {f['page']}: {f['sel']} \"{f['text']}\" {f['fg']} on {f['bg']} = {f['ratio']} (needs {f['need']})")
    for e in js_errors:
        print("  JavaScript error:", json.dumps(e.get("params", {}))[:300])
    ok = not failures and not js_errors and all(r["pass"] for r in behaviour)
    print("\nALL PASSED" if ok else "\nSOME CHECKS FAILED", "-> screenshots and CSVs in", OUT)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
