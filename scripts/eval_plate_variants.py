"""Compare crop padding / OCR models on hand-labelled Indian phone photos."""
import sys, json, random
import cv2
sys.path.insert(0, "backend")
from app.core.plate.reader import PlateReader
from app.core.plate.rules import classify
rows = json.load(open("data/eval/reports/plate_in_phone.json"))
D = "data/eval/public/plates/indian-number-plate-images/images/images/"
random.seed(3)
sel = random.sample([r for r in rows if r["n_plates"]], 20)
# hand-read from the photos (index in sample -> true plate); unclear ones left out
truth = {0:"KL16N6797",2:"KL25K736",3:"KL07BT3980",4:"KL02BT6708",5:"KL02BJ1043",8:"KL02BD9510",
         9:"KL22N2931",10:"KL01BB6697",11:"KL01CR1247",12:"KL25C7615",13:"KL22P1907",14:"KL25P5516",
         15:"KL21B3784",17:"KL02AY6907",18:"KL24U7337"}
json.dump({sel[i]["file"]: t for i, t in truth.items()}, open("data/eval/own_plate_truth.json", "w"), indent=1)
for model in ("cct-s-v2-global-model",):
    for pad in (0.03, 0.08):
        rd = PlateReader(ocr_model=model, pad=pad); ok = fixed = 0; bad = []
        for i, t in truth.items():
            reads = rd.read(cv2.imread(D + sel[i]["file"]))
            txt = max(reads, key=lambda r: r.box.confidence).text if reads else ""
            c = classify(txt); ok += txt == t; fixed += c.text == t
            if c.text != t: bad.append((t, txt))
        print(model, "pad", pad, f"raw exact {ok}/{len(truth)}  after rules {fixed}/{len(truth)}", bad[:5], flush=True)
