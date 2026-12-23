"""Pick typical + one failing example pairs from the test DB and save small images for the report."""
import json, sqlite3
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
con = sqlite3.connect(ROOT / "data/test_eval.db")
pers = {r[0]: r[1:] for r in con.execute("select id,source,name from person")}
ok = defaultdict(list); ref = {}
for p, i, r in con.execute("select person_id,id,ref from photo where status='ok' order by id"):
    ok[p].append(i); ref[i] = r
vec = {m: {i: np.frombuffer(b, np.float32) for i, mm, b in con.execute("select photo_id,model,vec from embedding") if mm == m}
       for m in ("auraface_glintr100", "sface")}
def sc(m, a, b): return float(vec[m][a] @ vec[m][b])
def save(i, name):
    r = ref[i]; img = cv2.imdecode(np.fromfile(str(ROOT / r), np.uint8), cv2.IMREAD_COLOR)
    h = 220; img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(str(ROOT / "data/report_assets" / name)); return name
out = {}
for src in ("lfw", "fage"):
    ws = [p for p, f in ok.items() if pers[p][0] == src and len(f) >= 2]
    rows = sorted(((sc("auraface_glintr100", ok[p][0], ok[p][1]), p) for p in ws))
    n = len(rows)
    for tag, q in (("typical", 0.5), ("hard", 0.08)):
        s, p = rows[int(n * q)]
        a, b = ok[p][0], ok[p][1]
        out[f"{src}_{tag}"] = {"person_source": src, "enrolled": save(a, f"{src}_{tag}_enrolled.jpg"), "scan": save(b, f"{src}_{tag}_scan.jpg"),
            "aura": round(s, 2), "sface": round(sc("sface", a, b), 2), "name": pers[p][1] if src == "lfw" else "(FAGE participant)"}
    # a stranger: pair first photo of a person with first photo of another person with a plain low score
    p1, p2 = ws[len(ws) // 3], ws[len(ws) // 2]
    a, b = ok[p1][0], ok[p2][0]
    out[f"{src}_stranger"] = {"enrolled": save(a, f"{src}_stranger_enrolled.jpg"), "scan": save(b, f"{src}_stranger_scan.jpg"),
        "aura": round(sc("auraface_glintr100", a, b), 2), "sface": round(sc("sface", a, b), 2)}
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT / "data/report_assets/examples.json", "w"))
