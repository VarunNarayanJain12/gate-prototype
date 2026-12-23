import sys, json, random, re
import cv2
sys.path.insert(0, "backend")
from app.core.plate.reader import YoloV9Detector
from app.core.plate.rules import classify
from rapidocr import RapidOCR
truth = json.load(open("data/eval/own_plate_truth.json"))
D = "data/eval/public/plates/indian-number-plate-images/images/images/"
det = YoloV9Detector(); ocr = RapidOCR(); ok = fixed = 0
for f, t in truth.items():
    im = cv2.imread(D + f); b = det.detect(im)[0]
    p = int((b.x2 - b.x1) * .05)
    crop = im[max(0, b.y1 - p):b.y2 + p, max(0, b.x1 - p):b.x2 + p]
    r = ocr(crop)
    txt = ""
    if r.txts:
        # order boxes top-to-bottom then left-to-right
        items = sorted(zip(r.boxes, r.txts), key=lambda z: (round(z[0][:, 1].mean() / (crop.shape[0] / 3)), z[0][:, 0].mean()))
        txt = re.sub(r"[^A-Z0-9]", "", "".join(x[1] for x in items).upper())
    c = classify(txt); ok += txt == t; fixed += c.text == t
    print(t, txt, c.country, flush=True)
print("raw exact", ok, "after rules", fixed, "of", len(truth))
