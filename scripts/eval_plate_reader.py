"""Run the full reader on a folder of photos; report found / format-valid / confidence.
Usage: eval_plate_reader.py <image_dir> <out_json> [max_images]"""
import sys, json, time, glob
from pathlib import Path
import cv2
sys.path.insert(0, "backend")
from app.core.plate.reader import PlateReader
from app.core.plate.rules import classify

d, out = Path(sys.argv[1]), sys.argv[2]
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
files = sorted(p for p in d.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:mx]
rd = PlateReader(); rows = []; t0 = time.time()
for p in files:
    img = cv2.imread(str(p))
    if img is None: continue
    if max(img.shape[:2]) > 1600:  # phone photos: shrink for speed
        s = 1600 / max(img.shape[:2]); img = cv2.resize(img, None, fx=s, fy=s)
    reads = rd.read(img)
    best = max(reads, key=lambda r: r.confidence, default=None)
    c = classify(best.text) if best else None
    rows.append({"file": p.name, "n_plates": len(reads),
                 "text": best.text if best else None, "conf": round(best.confidence, 3) if best else None,
                 "box": [best.box.x1, best.box.y1, best.box.x2, best.box.y2] if best else None,
                 "country": c.country if c else None, "fmt": c.rule_id if c else None, "canon": c.text if c else None,
                 "corrected": len(c.corrections) if c else None})
n = len(rows); found = [r for r in rows if r["n_plates"]]
ind = [r for r in found if r["country"] == "IN"]
hi = [r for r in found if r["conf"] >= 0.8]
print(f"images {n}  plate found {len(found)} ({len(found)/n:.1%})  valid Indian format {len(ind)} ({len(ind)/n:.1%})  conf>=0.8 {len(hi)} ({len(hi)/n:.1%})  {(time.time()-t0)/n*1000:.0f} ms/img")
print("of conf>=0.8:", sum(r['country']=='IN' for r in hi), "valid Indian;", sum(r['country']!='IN' for r in hi), "not")
json.dump(rows, open(out, "w"), indent=1)
