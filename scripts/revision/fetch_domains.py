# Downloads the Lin et al. (2023, PNAS Nexus) aggregate news-domain quality ratings (whole repo as zip)
import io, os, zipfile, urllib.request
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("data/domain_ratings", exist_ok=True)
for br in ("main", "master"):
    try:
        url = f"https://codeload.github.com/hauselin/domain-quality-ratings/zip/refs/heads/{br}"
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "whyfake"}), timeout=120).read()))
        break
    except Exception as e:
        print("try", br, e)
for n in z.namelist():
    if n.lower().endswith((".csv", ".md")) and z.getinfo(n).file_size < 40_000_000:
        dst = os.path.join("data/domain_ratings", n.split("/", 1)[1].replace("/", "__"))
        open(dst, "wb").write(z.read(n)); print(dst, z.getinfo(n).file_size)
print("DONE")
