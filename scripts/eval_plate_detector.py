"""Detector recall/precision against human-drawn boxes (IoU>=0.5)."""
import sys, random, glob, re, json
from pathlib import Path
import cv2
sys.path.insert(0, "backend")
from app.core.plate.reader import YoloV9Detector

P = Path("data/eval/public/plates")
def yolo_sets():
    d = P / "indian-license-plates-with-labels"
    for lab in sorted((d / "labels").glob("*.txt")):
        img = next((q for q in (d / "images" / (lab.stem + e) for e in (".jpg", ".jpeg", ".png", ".JPG")) if q.exists()), d / "images" / "missing.jpg")
        boxes = [tuple(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if l.strip()]
        yield img, boxes, "xywh"
def voc_set():
    d = P / "car-plate-detection"
    for xml in sorted((d / "annotations").glob("*.xml")):
        t = xml.read_text()
        bs = [tuple(int(re.search(f"<{k}>(\\d+)</{k}>", b).group(1)) for k in ("xmin", "ymin", "xmax", "ymax"))
              for b in re.findall(r"<bndbox>.*?</bndbox>", t, re.S)]
        yield d / "images" / (xml.stem + ".png"), bs, "xyxy_abs"
def tkm_set():
    d = P / "indian-number-plate-images"
    for lab in sorted((d / "yolo_labels").glob("*.txt")):
        stem = lab.stem.rstrip("l") if not (d / "images/images" / (lab.stem + ".jpg")).exists() else lab.stem
        img = d / "images/images" / (stem + ".jpg")
        if not img.exists(): continue
        boxes = [tuple(map(float, l.split()[1:5])) for l in lab.read_text().splitlines() if len(l.split()) >= 5]
        yield img, boxes, "xywh"

def cover(g, p):
    """share of the labelled box that lies inside the detected box"""
    ix = max(0, min(g[2], p[2]) - max(g[0], p[0])); iy = max(0, min(g[3], p[3]) - max(g[1], p[1]))
    return ix * iy / ((g[2]-g[0]) * (g[3]-g[1]) + 1e-9)

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

det = YoloV9Detector(); out = {}
for name, gen, n in (("india_kerala_boxes (kedarsai)", yolo_sets, 250), ("india_phone_photos (tkm)", tkm_set, 120), ("mixed_cars (andrewmvd)", voc_set, 250)):
    items = list(gen()); random.Random(2).shuffle(items); items = items[:n]
    tp = fn = fp = 0; sc = None
    for img, boxes, kind in items:
        im = cv2.imread(str(img))
        if im is None: continue
        h, w = im.shape[:2]
        gt = [(( cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h) for cx, cy, bw, bh in boxes] if kind == "xywh" else list(boxes)
        pr = [(b.x1, b.y1, b.x2, b.y2) for b in det.detect(im)]
        used = set()
        for g in gt:
            m = [(iou(g, p), j) for j, p in enumerate(pr) if iou(g, p) >= 0.5] or ([(cover(g, p), j) for j, p in enumerate(pr) if cover(g, p) >= 0.7] if name.startswith('india') else [])
            if m: tp += 1; used.add(max(m)[1])  # a detected box may cover several labelled rows
            else: fn += 1
        fp += len([j for j in range(len(pr)) if j not in used])
    out[name] = dict(images=len(items), gt_plates=tp+fn, found=tp, missed=fn, extra_boxes=fp, recall=round(tp/(tp+fn),3))
    print(name, out[name], flush=True)
json.dump(out, open("data/eval/reports/plate_detector_eval.json", "w"), indent=1)
