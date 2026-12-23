"""Build the TEST database: face fingerprints for every evaluation photo we have.

Not the app database. This is data/test_eval.db, a throwaway file used only for experiments.
Each photo goes through the real pipeline (detect -> align -> quality gate -> both embedders).
Photos that fail the quality gate are still recorded (with the reason) so rates stay honest.
Resumable: run it again and it skips photos already stored.

    $env:PYTHONPATH="backend"; .venv\\Scripts\\python scripts\\build_test_db.py
"""
from __future__ import annotations

import io
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app.core.face.pipeline import FacePipeline
from app.settings import load_face_policy

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "data" / "eval" / "public"
DB = ROOT / "data" / "test_eval.db"
RACES = {0: "East Asian", 1: "Indian", 2: "Black", 3: "White", 4: "Middle Eastern",
         5: "Latino_Hispanic", 6: "Southeast Asian"}
FAIRFACE_PER_GROUP = 400
IMG = (".jpg", ".jpeg", ".png")

SCHEMA = """
create table if not exists person(id integer primary key, source text, name text, grp text, unique(source,name));
create table if not exists photo(id integer primary key, person_id integer references person(id), ref text unique,
  status text, reason text, n_faces integer);
create table if not exists embedding(photo_id integer references photo(id), model text, dim integer, vec blob,
  primary key(photo_id, model));
"""


def sources():
    """Yield (source, person, group, ref, loader) for every photo."""
    own = ROOT / "data" / "eval" / "own"
    for d in sorted(p for p in own.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")):
            yield "own", d.name, "Own", str(f.relative_to(ROOT)), f
    ax = PUB / "axon_black"
    for d in sorted(p for p in ax.rglob("*") if p.is_dir() and any(q.suffix.lower() in IMG for q in p.iterdir())):
        for f in sorted(q for q in d.iterdir() if q.suffix.lower() in IMG):
            yield "axon", d.name, "Black", str(f.relative_to(ROOT)), f
    fage = PUB / "fage_dl" / "x" / "FAGE"
    people: dict[str, list[Path]] = {}
    for split in ("Training", "Test"):
        for d in (fage / split).iterdir():
            if d.is_dir():
                people.setdefault(d.name, []).extend(q for q in d.iterdir() if q.suffix.lower() in IMG)
    for n, fs in sorted(people.items()):
        for f in sorted(fs):
            yield "fage", n, "Black", str(f.relative_to(ROOT)), f
    lfw = PUB / "lfw" / "lfw"
    for d in sorted(p for p in lfw.iterdir() if p.is_dir()):
        for f in sorted(d.glob("*.jpg")):
            yield "lfw", d.name, "LFW", str(f.relative_to(ROOT)), f
    import pandas as pd
    df = pd.read_parquet(PUB / "fairface_dl" / "validation.parquet")
    for code, g in RACES.items():
        sub = df[df.race == code].sample(min(FAIRFACE_PER_GROUP, int((df.race == code).sum())), random_state=0)
        for r in sub.itertuples():
            yield "fairface", f"ff{r.Index}", g, f"fairface:{r.Index}", r.image["bytes"]


def main() -> None:
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    done = {r[0] for r in con.execute("select ref from photo")}
    cfg = load_face_policy(ROOT / "config")
    pipe = FacePipeline.default()
    pipe.quality = cfg.quality_config()
    items = [x for x in sources()]
    todo = [x for x in items if x[3] not in done]
    print(f"{len(items)} photos total, {len(todo)} to embed", flush=True)
    t0 = time.time()
    for i, (src, person, grp, ref, loc) in enumerate(todo, 1):
        con.execute("insert or ignore into person(source,name,grp) values(?,?,?)", (src, person, grp))
        pid = con.execute("select id from person where source=? and name=?", (src, person)).fetchone()[0]
        try:
            buf = np.frombuffer(loc, np.uint8) if isinstance(loc, bytes) else np.fromfile(str(loc), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        res = pipe.process(img, all_models=True) if img is not None else None
        if res is None or res.reason != "ok":
            reason = res.reason if res else "unreadable"
            cur = con.execute("insert into photo(person_id,ref,status,reason,n_faces) values(?,?,?,?,?)",
                              (pid, ref, "rejected", reason, getattr(res, "n_faces", 0) if res else 0))
        else:
            cur = con.execute("insert into photo(person_id,ref,status,reason,n_faces) values(?,?,?,?,?)",
                              (pid, ref, "ok", None, res.n_faces))
            for e in res.embeddings:
                v = np.asarray(e.vector, np.float32)
                con.execute("insert into embedding values(?,?,?,?)", (cur.lastrowid, e.model_name, len(v), v.tobytes()))
        if i % 200 == 0:
            con.commit()
            rate = i / (time.time() - t0)
            print(f"{i}/{len(todo)}  {rate:.1f} img/s  eta {(len(todo) - i) / rate / 60:.0f} min", flush=True)
    con.commit()
    print("done", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
