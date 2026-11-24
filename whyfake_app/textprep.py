"""
Text preprocessing for the WhyFake short-view model.

Used by BOTH training (training/train_app_model.py) and serving (app.py), so the
model always sees text cleaned the same way. It needs no NLTK download.

Steps, in order:
  1. clean_raw(): remove the opening "CITY (Reuters) -" dateline, source boilerplate
     (embedded-tweet links, @handles, "featured image via ...", "image via", "photo by",
     "Getty Images", "screenshot", URLs) and every "reuters". These tell the model WHERE
     a page came from, not WHETHER it is true, so they are removed (bias audit, M1-M3).
  2. preprocess(): lowercase, keep letters only, drop English stop words and words of
     2 letters or fewer.
  3. lead(): the first n sentences, used to create short training samples.
"""
import re
# English stop words (NLTK's classic 179-word list), embedded so training and serving match exactly.
STOP_WORDS = set("""i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself yourselves
he him his himself she she's her hers herself it it's its itself they them their theirs themselves what which who whom
this that that'll these those am is are was were be been being have has had having do does did doing a an the and but
if or because as until while of at by for with about against between into through during before after above below to
from up down in out on off over under again further then once here there when where why how all any both each few more
most other some such no nor not only own same so than too very s t can will just don don't should should've now d ll
m o re ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't haven haven't isn isn't ma
mightn mightn't mustn mustn't needn needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn wouldn't""".split())
DATELINE_RE = re.compile(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", re.I)
REUTERS_RE = re.compile(r"reuters", re.I)
# Source boilerplate that says where a page came from, not whether it is true.
BOILER_RE = re.compile(r"pic\.twitter\.com/\S*|@\w+|featured image[^.\n]*|image via[^.\n]*|photo by[^.\n]*|"
                       r"getty images|screen ?(shot|capture)|\(via[^)]*\)|21st century wire|https?://\S+|www\.\S+", re.I)
def clean_raw(text):
    text = DATELINE_RE.sub("", str(text), count=1)
    text = BOILER_RE.sub(" ", text)
    return REUTERS_RE.sub(" ", text)
def preprocess(text):
    t = clean_raw(text).lower()
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOP_WORDS and len(w) > 2)
SENT_RE = re.compile(r"(?<=[.!?])\s+")
def lead(text, n):
    s = [x for x in SENT_RE.split(clean_raw(text).strip()) if len(x.split()) >= 4]
    return " ".join(s[:n])
