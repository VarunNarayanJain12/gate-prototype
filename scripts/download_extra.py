"""Download extra public face datasets (internal evaluation only). Streams to disk, checks size, extracts safely."""
import sys, zipfile, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXTRA, BENCH = ROOT / "data/eval/public/extra", ROOT / "data/eval/public/bench"
KAGGLE = {"pins": "hereisburak/pins-face-recognition", "imfdb": "ashishpatel26/indian-movie-face-database-imfdb",
          "bollywood": "havingfun/100-bollywood-celebrity-faces", "att": "kasikrit/att-database-of-faces",
          "celebs17": "vishesh1412/celebrity-face-image-dataset"}
HF = ["lfw", "cfp_fp", "agedb_30", "calfw", "cplfw"]
def fetch(url, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(out, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0); got = 0
        while chunk := r.read(1 << 20): f.write(chunk); got += len(chunk)
    if total and got != total: raise IOError(f"{out.name}: got {got} of {total} bytes")
    return got
for n in HF:
    out = BENCH / f"{n}.bin"
    if not out.exists():
        print("HF", n, fetch(f"https://huggingface.co/datasets/gaunernst/face-recognition-eval/resolve/main/{n}.bin", out), flush=True)
for n, ref in KAGGLE.items():
    d = EXTRA / n
    if d.exists() and any(d.rglob("*.*")): continue
    z = EXTRA / f"{n}.zip"
    try:
        size = fetch(f"https://www.kaggle.com/api/v1/datasets/download/{ref}", z)
        with zipfile.ZipFile(z) as zf: zf.extractall(d)
        z.unlink(); print("kaggle", n, size, flush=True)
    except Exception as e:
        print("FAILED", n, repr(e)[:120], flush=True)
print("done")
