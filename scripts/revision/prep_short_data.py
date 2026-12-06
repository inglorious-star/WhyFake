# Builds training/train_short.csv: SHORT inputs (headline only; headline + first sentence) from the same
# articles as train_mix.csv, so the transformer trains on the kind of text users actually paste (claims, headlines).
# Each article gets an id (group) so both views of one article always land in the same split (no leakage).
import os, re, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
R = 42
def clean_en(t):
    t = str(t)
    t = re.sub(r"^\s*[^\n]{0,120}?\(\s*Reuters\s*\)\s*[-–—]\s*", "", t, flags=re.I)
    t = re.sub(r"reuters", "", t, flags=re.I)
    t = re.sub(r"(featured image|image via|images via|photo by|getty images)[^\n.]*", " ", t, flags=re.I)
    t = re.sub(r"\(?\[?\b(VIDEO|WATCH|IMAGES?|BREAKING|LOL|WOW)\b\]?\)?:?", " ", t, flags=re.I)
    t = re.sub(r"https?://\S+|pic\.twitter\.com/\S+|@\w+", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def clean_bn(t):
    t = re.sub(r"https?://\S+", " ", str(t)); t = re.sub(r"মতিবেদক|মতিকণ্ঠ", " ", t)
    return re.sub(r"\s+", " ", t).strip()
def first_sentence(body, bn=False):
    parts = re.split(r"(?<=[।!?])\s+" if bn else r"(?<=[.!?])\s+", body.strip(), maxsplit=1)
    return parts[0][:250] if parts and parts[0] else ""
rows = []; gid = 0
def add(lang, src, lab, title, body, bn=False):
    global gid
    gid += 1
    t = clean_bn(title) if bn else clean_en(title); b = clean_bn(body) if bn else clean_en(body)
    if len(t) >= 15: rows.append((lang, src, lab, gid, "headline", t))
    fs = first_sentence(b, bn)
    if len(fs) >= 20: rows.append((lang, src, lab, gid, "headline+lead", (t + ("। " if bn else ". ") + fs) if len(t) >= 15 else fs))
tr = pd.read_csv("data/True.csv"); fk = pd.read_csv("data/Fake.csv")
for df, lab in ((tr, 1), (fk, 0)):
    for _, r in df.sample(n=min(7000, len(df)), random_state=R).iterrows(): add("en", "isot", lab, r["title"], r["text"])
mc = pd.read_csv("data/fake_or_real_news.csv")
for _, r in mc.iterrows(): add("en", "mcintire", 1 if str(r["label"]).upper().startswith("REAL") else 0, r["title"], r["text"])
bn = pd.read_csv("data/banfakenews2/All60Kdataset.csv").dropna(subset=["Content", "Label"])
bn["_t"] = bn["Content"].astype(str)
conf = bn.groupby("_t")["Label"].nunique(); bn = bn[~bn["_t"].isin(conf[conf > 1].index)].drop_duplicates("_t")
f = bn[bn.Label == 0]; t = bn[bn.Label == 1].sample(n=min(len(f), (bn.Label == 1).sum()), random_state=R)
for df, lab in ((t, 1), (f, 0)):
    for _, r in df.iterrows(): add("bn", "banfakenews2", lab, str(r["Headline"]), r["_t"], bn=True)
out = pd.DataFrame(rows, columns=["lang", "source", "label", "group", "view", "text"]).drop_duplicates("text")
out = out.sample(frac=1, random_state=R)
out.to_csv("training/train_short.csv", index=False)
print(out.groupby(["lang", "source", "label"]).size()); print(out.groupby("view").size())
print("mean chars", out.assign(n=out.text.str.len()).groupby("view").n.mean().round(0).to_dict())
print("saved training/train_short.csv", round(os.path.getsize("training/train_short.csv") / 1e6, 1), "MB")
