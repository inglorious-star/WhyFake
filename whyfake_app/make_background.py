"""
whyfake_app/make_background.py  --  draws the faded newspaper-collage background of the WhyFake page
=======================================================================================================
Which experiment: none. This only makes the look of the web app (2026-11-25 theme change: Light and
Dark only, newspaper background behind the whole page).

What it does
  It draws a "pile of newspapers": large sheets of paper, each slightly rotated, with a big headline,
  a thin rule, and columns of small print. The small print is drawn as thin grey bars (like a page
  seen from far away), so no real text is needed and the file stays small. The headlines are
  INVENTED and generic; there are no newspaper names or logos. Fonts are the computer's own serif
  fonts (Georgia / Times New Roman), so the page works offline.
  The random layout uses random_state 42 (as everywhere in the project), so running the script
  again gives exactly the same files.

What it writes (served by Flask from whyfake_app/static/bg/):
  news-light.svg, news-dark.svg                 full collage for screens wider than 600 px
  news-light-phone.svg, news-dark-phone.svg     simpler collage for phones: fewer, fainter sheets
                                                and almost no small print, so it never looks busy
  Light = cream paper, brown-black ink (like an old "Vintage" paper); Dark = blue-grey paper,
  pale ink (like "Slate"). The ink is very faint on purpose: text on top must stay readable.
  The script also prints the "worst" background colour of each file (the paper with the most ink
  on it), which the contrast check (tests/ui_screenshots.py) uses.

Run (from the fake_news_detection folder):  python whyfake_app/make_background.py
"""
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "static", "bg")

# Invented, generic headlines (no real newspapers, people or events).
HEADLINES = ["CITY COUNCIL APPROVES NEW BRIDGE", "RAIN EXPECTED THROUGH THE WEEKEND", "MARKET PRICES HOLD STEADY",
             "NEW LIBRARY OPENS ITS DOORS", "HARBOUR TRAFFIC RISES AGAIN", "FARMERS WELCOME EARLY RAINS",
             "TRAIN SERVICE TO RESUME", "SCHOOLS PLAN LONGER TERM", "RIVER LEVELS BACK TO NORMAL",
             "LOCAL TEAM WINS FINAL", "POWER CUTS TO END BY MAY", "MUSEUM SHOWS OLD MAPS",
             "NEW ROAD PLAN UNVEILED", "BUDGET TALKS CONTINUE", "FESTIVAL DRAWS BIG CROWDS",
             "HOSPITAL ADDS NEW WING", "PORT EXPANSION BEGINS", "PARK TO GET MORE TREES"]
SUBHEADS = ["Officials say work will start next month", "Residents asked to plan ahead",
            "Report finds little change since spring", "Morning edition", "Late edition",
            "Continued on page four", "Weather and markets inside", "Readers share their views"]

# paper colours, ink colour, ink strength (alpha) for headline / small print / photo box
PALETTES = {
    "light": {"bg": "#ece3cf", "paper": ["#f3ead7", "#efe5cf", "#f6efdf", "#ebe0c7", "#f1e7d3"],
              "ink": "#3b2f22", "edge": "#b7a685", "head": 0.12, "print": 0.075, "photo": 0.06},
    "dark": {"bg": "#1b2431", "paper": ["#222c3b", "#253042", "#1f2836", "#283346", "#232d3d"],
             "ink": "#c9d4e3", "edge": "#0f151f", "head": 0.11, "print": 0.065, "photo": 0.05},
}


def sheet(rnd, x, y, w, h, angle, fill, pal, small_print=True, scale=1.0):
    """One newspaper page: paper, rules, headline, subhead, columns of small print, maybe a photo box."""
    ink, out = pal["ink"], []
    out.append(f'<g transform="rotate({angle:.1f} {x + w / 2:.0f} {y + h / 2:.0f})">')
    out.append(f'<rect x="{x + 6}" y="{y + 8}" width="{w}" height="{h}" fill="{pal["edge"]}" opacity=".25"/>')  # soft shadow
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{pal["edge"]}" stroke-opacity=".45"/>')
    m = 26 * scale
    cy = y + m
    out.append(f'<g fill="{ink}" fill-opacity="{pal["head"]}" stroke="none">')
    out.append(f'<rect x="{x + m:.0f}" y="{cy:.0f}" width="{w - 2 * m:.0f}" height="3"/>'
               f'<rect x="{x + m:.0f}" y="{cy + 6:.0f}" width="{w - 2 * m:.0f}" height="1.2"/>')
    cy += 22 * scale
    size = rnd.randint(34, 50) * scale
    words, lines, cur = rnd.choice(HEADLINES).split(), [], ""
    for wd in words:                                        # wrap the headline to the sheet width
        if cur and len(cur + " " + wd) * size * 0.62 > w - 2 * m:
            lines.append(cur)
            cur = wd
        else:
            cur = (cur + " " + wd).strip()
    lines.append(cur)
    for ln in lines[:3]:
        cy += size
        out.append(f'<text x="{x + m:.0f}" y="{cy:.0f}" font-family="Georgia,&quot;Times New Roman&quot;,serif" '
                   f'font-weight="700" font-size="{size:.0f}" textLength="{min(w - 2 * m, len(ln) * size * 0.6):.0f}" '
                   f'lengthAdjust="spacingAndGlyphs">{ln}</text>')
        cy += size * 0.18
    cy += 10 * scale
    out.append(f'<text x="{x + m:.0f}" y="{cy + 16 * scale:.0f}" font-family="Georgia,serif" font-style="italic" '
               f'font-size="{17 * scale:.0f}">{rnd.choice(SUBHEADS)}</text>')
    cy += 32 * scale
    out.append(f'<rect x="{x + m:.0f}" y="{cy:.0f}" width="{w - 2 * m:.0f}" height="1"/></g>')
    cy += 14 * scale
    if not small_print:
        out.append("</g>")
        return "".join(out)
    cols = 3 if w > 480 else 2
    gap = 16 * scale
    cw = (w - 2 * m - gap * (cols - 1)) / cols
    photo_col = rnd.randrange(cols) if rnd.random() < 0.6 else None
    bars = []
    for c in range(cols):
        cx, yy = x + m + c * (cw + gap), cy
        if c == photo_col:                                   # a grey "photo" box at the top of one column
            ph = rnd.randint(90, 150) * scale
            out.append(f'<rect x="{cx:.0f}" y="{yy:.0f}" width="{cw:.0f}" height="{ph:.0f}" fill="{ink}" '
                       f'fill-opacity="{pal["photo"]}"/>')
            yy += ph + 12 * scale
        while yy < y + h - m:
            para = rnd.randint(4, 9)
            for i in range(para):
                if yy >= y + h - m:
                    break
                bw = cw if i < para - 1 else cw * rnd.uniform(0.3, 0.85)
                bars.append(f'<rect x="{cx:.0f}" y="{yy:.0f}" width="{bw:.0f}" height="{3.4 * scale:.1f}"/>')
                yy += 8.5 * scale
            yy += 6 * scale
    out.append(f'<g fill="{ink}" fill-opacity="{pal["print"]}">{"".join(bars)}</g>')
    for c in range(1, cols):                                 # thin column rules
        lx = x + m + c * (cw + gap) - gap / 2
        out.append(f'<rect x="{lx:.0f}" y="{cy:.0f}" width=".8" height="{y + h - m - cy:.0f}" fill="{ink}" '
                   f'fill-opacity="{pal["print"]}"/>')
    out.append("</g>")
    return "".join(out)


def collage(theme, phone=False):
    pal, rnd = PALETTES[theme], random.Random(42)
    if phone:   # portrait, 4 big sheets, headlines only plus very little print, fainter ink
        W, H = 800, 1500
        pal = dict(pal, head=pal["head"] * 0.75, print=pal["print"] * 0.6, photo=pal["photo"] * 0.6)
        spots = [(-60, -40, 560, 620), (330, 180, 560, 640), (-90, 700, 580, 620), (300, 980, 600, 640)]
    else:       # landscape, overlapping 3 x 3 grid with jitter so the whole area is covered
        W, H = 1600, 1000
        spots = []
        for r in range(3):
            for c in range(4):
                spots.append((c * 420 - 90 + rnd.randint(-40, 40), r * 330 - 120 + rnd.randint(-40, 40),
                              rnd.randint(440, 600), rnd.randint(480, 620)))
        rnd.shuffle(spots)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
             f'preserveAspectRatio="xMidYMid slice"><rect width="{W}" height="{H}" fill="{pal["bg"]}"/>']
    for (x, y, w, h) in spots:
        parts.append(sheet(rnd, x, y, w, h, rnd.uniform(-11, 11), rnd.choice(pal["paper"]), pal,
                           small_print=not phone or rnd.random() < 0.5, scale=1.15 if phone else 1.0))
    parts.append("</svg>")
    return "".join(parts), pal


def mix(c1, c2, a):
    """Colour c2 painted over c1 with strength a (0..1), as the browser does."""
    p = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    q = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(p[i] * (1 - a) + q[i] * a):02x}" for i in range(3))


def lum(c):
    v = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for theme in PALETTES:
        for phone in (False, True):
            svg, pal = collage(theme, phone)
            name = f"news-{theme}{'-phone' if phone else ''}.svg"
            with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
                fh.write(svg)
            # every colour that can appear behind text: plain background, each paper, paper + most ink
            colours = [pal["bg"]] + pal["paper"] + [mix(p, pal["ink"], pal["head"]) for p in pal["paper"]]
            worst = min(colours, key=lum) if theme == "light" else max(colours, key=lum)
            print(f"{name:26s} {len(svg) / 1024:6.1f} KB   worst background colour {worst}")
