"""Score the reader on hand-labelled plates (data/eval/own_plate_truth.json)."""
import sys, json
import cv2
sys.path.insert(0, "backend")
from app.core.plate.reader import PlateReader
from app.core.plate.rules import classify
truth = json.load(open("data/eval/own_plate_truth.json"))
D = "data/eval/public/plates/indian-number-plate-images/images/images/"
rd = PlateReader(); ok = fix = found = 0
for f, t in truth.items():
    im = cv2.imread(D + f)
    if max(im.shape[:2]) > 1600:
        s = 1600 / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s)
    reads = rd.read(im); found += bool(reads)
    texts = [(r.text, classify(r.text).text, r.confidence) for r in reads]
    hit_raw = any(x[0] == t for x in texts); hit = any(x[1] == t for x in texts)
    ok += hit_raw; fix += hit
    print(f"{t:11} {'OK' if hit else 'XX'} plates={len(reads)} reads={[x[1] for x in texts]}")
print(f"found {found}/{len(truth)}  any-plate raw exact {ok}  after rules {fix}")
