"""Quick OCR accuracy test: cropped plates + text labels (CSV: images,labels)."""
import csv, sys, time, random
from pathlib import Path
import cv2
from fast_plate_ocr import LicensePlateRecognizer

root = Path(sys.argv[1]); n = int(sys.argv[2]); model = sys.argv[3]
rows = list(csv.DictReader(open(root / "lpr.csv", encoding="utf-8")))
random.Random(1).shuffle(rows); rows = rows[:n]
rec = LicensePlateRecognizer(model)
ok = chars = tot = 0; t0 = time.time(); bad = []
for r in rows:
    img = str(root / "cropped_lps" / "cropped_lps" / r["images"])
    if img is None: continue
    pred = rec.run(img)[0].plate.replace("_", "").strip()
    gt = r["labels"].strip().upper()
    tot += 1; ok += pred == gt
    chars += sum(a == b for a, b in zip(pred, gt)); 
    if pred != gt and len(bad) < 12: bad.append((gt, pred))
print(model, "plates", tot, "exact", round(ok / tot, 3), "ms/plate", round((time.time() - t0) / tot * 1000))
print(bad)
