# Builds training/train_mix.csv for the transformer (run on the laptop; no internet needed).
# English: ISOT (debiased) + McIntire  |  Bangla: BanFakeNews-2.0 (conflicting texts removed)
import os, re, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = 42
def clean_en(t):
    t = str(t)
    t = re.sub(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", "", t, flags=re.I)
    t = re.sub(r"reuters", "", t, flags=re.I)
    t = re.sub(r"(featured image|image via|images via|photo by|getty images)[^\n.]*", " ", t, flags=re.I)
    t = re.sub(r"\(?\[?\b(VIDEO|WATCH|IMAGES?)\b\]?\)?:?", " ", t)
    t = re.sub(r"https?://\S+|pic\.twitter\.com/\S+|@\w+", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def clean_bn(t):
    t = str(t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"মতিবেদক|মতিকণ্ঠ", " ", t)
    return re.sub(r"\s+", " ", t).strip()
rows = []
tr = pd.read_csv("data/True.csv"); fk = pd.read_csv("data/Fake.csv")
for df, lab in ((tr, 1), (fk, 0)):
    df = df.sample(n=min(7000, len(df)), random_state=R)
    for _, r in df.iterrows():
        rows.append(("en", "isot", lab, clean_en(f"{r['title']}. {r['text']}")[:1500]))
mc = pd.read_csv("data/fake_or_real_news.csv")
for _, r in mc.iterrows():
    lab = 1 if str(r["label"]).upper().startswith("REAL") else 0
    rows.append(("en", "mcintire", lab, clean_en(f"{r['title']}. {r['text']}")[:1500]))
bn = pd.read_csv("data/banfakenews2/All60Kdataset.csv")
print("Bangla columns:", list(bn.columns))
tc = next(c for c in bn.columns if c.lower() in ("content", "text", "news", "article"))
lc = next(c for c in bn.columns if c.lower() in ("label", "labels", "class"))
hc = next((c for c in bn.columns if c.lower() in ("headline", "title")), None)
bn = bn.dropna(subset=[tc, lc])
bn["_t"] = bn[tc].astype(str)
conf = bn.groupby("_t")[lc].nunique(); bn = bn[~bn["_t"].isin(conf[conf > 1].index)].drop_duplicates("_t")
f = bn[bn[lc] == 0]; t = bn[bn[lc] == 1].sample(n=min(len(bn[bn[lc] == 0]), (bn[lc] == 1).sum()), random_state=R)
for df, lab in ((t, 1), (f, 0)):
    for _, r in df.iterrows():
        txt = (str(r[hc]) + "। " if hc else "") + r["_t"]
        rows.append(("bn", "banfakenews2", lab, clean_bn(txt)[:1500]))
out = pd.DataFrame(rows, columns=["lang", "source", "label", "text"])
out = out[out.text.str.len() > 40].drop_duplicates("text").sample(frac=1, random_state=R)
os.makedirs("training", exist_ok=True)
out.to_csv("training/train_mix.csv", index=False)
print(out.groupby(["lang", "source", "label"]).size())
print("saved training/train_mix.csv", round(os.path.getsize("training/train_mix.csv") / 1e6, 1), "MB")
