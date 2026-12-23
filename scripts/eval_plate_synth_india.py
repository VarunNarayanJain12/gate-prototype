"""Synthetic Indian plates (file name = true plate). (1) do the format rules accept every real-looking plate?
(2) can the OCR read them (plate images are already tight crops, so the detector is not involved)."""
import sys, random, json, collections
from pathlib import Path
import cv2
sys.path.insert(0, "backend")
from app.core.plate.rules import classify, normalise
root = Path("data/eval/public/plates/synthetic-indian/generated")
files = sorted(root.rglob("*.png"))
rules_ok = collections.Counter(); tot = collections.Counter(); bad = []
for f in files:
    t = normalise(f.stem); typ = f.parent.name
    c = classify(t); tot[typ] += 1
    ok = c.country == "IN" and c.text == t
    rules_ok[typ] += ok
    if not ok and len(bad) < 12: bad.append((f.parent.parent.name, typ, t, c.country, c.text))
print("RULES (true text -> classify):", {k: f"{rules_ok[k]}/{tot[k]}" for k in tot}, "total", sum(rules_ok.values()), "/", len(files))
print("rule misses e.g.", bad)
from app.core.plate.reader import PlateReader
rd = PlateReader(); random.Random(5).shuffle(files); sample = files[:int(sys.argv[1]) if len(sys.argv) > 1 else 400]
raw = fixed = 0; wrong_in = 0; miss = []; per = collections.defaultdict(lambda: [0, 0])
for f in sample:
    t = normalise(f.stem); im = cv2.imread(str(f))
    txt, conf = rd.read_crop(im); c = classify(txt)
    raw += txt == t; ok = c.text == t; fixed += ok; per[f.parent.name][0] += ok; per[f.parent.name][1] += 1
    if not ok and len(miss) < 10: miss.append((t, txt))
print(f"OCR on {len(sample)} synthetic plates: raw exact {raw/len(sample):.1%}  after rules {fixed/len(sample):.1%}")
print({k: f"{v[0]}/{v[1]}" for k, v in per.items()}); print("misses e.g.", miss)
