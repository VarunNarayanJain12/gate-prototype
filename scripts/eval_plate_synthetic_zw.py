"""Synthetic Zimbabwe plates (ABC 1234), OCR + format test on the plate region, at several 'camera distances'.
Real Zimbabwe photos are not available; this only tests format + reading, not real-world look."""
import sys, random, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "backend")
from app.core.plate.reader import PlateReader
from app.core.plate.rules import classify

LET = "ABCDEFGHJKLMNPRSTUVWXYZ"
def make_plate(text, bg, fg, rng):
    W, H = 520, 112
    im = Image.new("RGB", (W, H), bg); d = ImageDraw.Draw(im)
    d.rounded_rectangle((3, 3, W - 4, H - 4), 10, outline=fg, width=4)
    f = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 82)
    d.text((W // 2, H // 2 + 2), text[:3] + " " + text[3:], font=f, fill=fg, anchor="mm")
    return np.array(im)[:, :, ::-1]

def scene(plate, width, rng, angle, blur, noise):
    h, w = plate.shape[:2]; s = width / w
    p = cv2.resize(plate, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    M = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), angle, 1)
    p = cv2.warpAffine(p, M, (p.shape[1], p.shape[0]), borderValue=(90, 90, 90))
    bg = np.full((720, 1280, 3), rng.randint(60, 140), np.uint8)
    bg = cv2.add(bg, rng.randint(0, 30) * np.ones_like(bg))
    # dark "bumper" block behind plate so it looks like it sits on a vehicle
    x, y = rng.randint(300, 800), rng.randint(250, 450)
    cv2.rectangle(bg, (x - 40, y - 30), (x + p.shape[1] + 40, y + p.shape[0] + 30), (35, 35, 40), -1)
    bg[y:y + p.shape[0], x:x + p.shape[1]] = p
    if blur: bg = cv2.GaussianBlur(bg, (0, 0), blur)
    if noise: bg = np.clip(bg + np.random.default_rng(rng.randint(0, 9999)).normal(0, noise, bg.shape), 0, 255).astype(np.uint8)
    return bg

rng = random.Random(7); rd = PlateReader()
levels = {"near (plate 330px wide)": (330, 3, 0.6, 3), "medium (220px)": (220, 5, 1.0, 5), "far (140px)": (140, 5, 1.3, 6)}
styles = [("white", (245, 245, 245), (20, 20, 20)), ("yellow", (255, 215, 0), (20, 20, 20))]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
summary = {}
for name, (w, ang, blur, noise) in levels.items():
    found = exact = zw = zw_right = wrong_zw = 0; bad = []
    for i in range(N):
        text = "".join(rng.choice(LET) for _ in range(3)) + "".join(rng.choice("0123456789") for _ in range(4))
        _, bg, fg = styles[i % 2]
        img = scene(make_plate(text, bg, fg, rng), w, rng, rng.uniform(-ang, ang), blur, noise)
        # plate region only (detector needs real photos): crop around the plate with a small margin
        ys, xs = np.where(np.abs(img.astype(int) - img[0, 0].astype(int)).sum(2) > 150)
        crop = img[max(0, ys.min() - 8):ys.max() + 8, max(0, xs.min() - 8):xs.max() + 8]
        t_, c_ = rd.read_crop(crop)
        from app.core.plate.reader import PlateRead, PlateBox
        best = PlateRead(PlateBox(0, 0, 1, 1, 1.0), t_, c_); found += bool(t_)
        if not t_: bad.append((text, "-")); continue
        c = classify(best.text); exact += best.text == text
        if c.country == "ZW":
            zw += 1; zw_right += c.text == text; wrong_zw += c.text != text
        elif len(bad) < 6: bad.append((text, best.text))
    summary[name] = dict(n=N, found=found, exact_raw=exact, classified_ZW=zw, ZW_and_correct=zw_right, ZW_but_wrong=wrong_zw)
    print(name, summary[name], "e.g. misses:", bad[:5], flush=True)
json.dump(summary, open("data/eval/reports/plate_synthetic_zw.json", "w"), indent=1)
