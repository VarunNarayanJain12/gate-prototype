"""Evaluate the real decision rules on everything stored in data/test_eval.db.

Rules of the experiment (as asked):
  * a person with 2+ usable photos is a WORKER: their first usable photo is enrolled (1 photo),
    every other photo is a genuine scan;
  * a person with only 1 usable photo, and every FairFace face, is a STRANGER (never enrolled);
  * all workers from all sources sit in ONE gallery, so strangers/impostors compete with everyone.
Results are printed, saved to data/eval/reports/testdb_<stamp>.json and kept in the test DB (eval_run).
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.core.face.matcher import GalleryMatcher
from app.core.face.policy import Thresholds
from app.settings import load_face_policy

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "test_eval.db"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - h) / d, (c + h) / d)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_face_policy(ROOT / "config")
    con = sqlite3.connect(DB)
    persons = {r[0]: r[1:] for r in con.execute("select id, source, name, grp from person")}
    ok = defaultdict(list)  # person_id -> [photo_id]
    for pid, ph in con.execute("select person_id, id from photo where status='ok' order by id"):
        ok[pid].append(ph)
    total_photos = con.execute("select count(*) from photo").fetchone()[0]
    rejected = dict(con.execute("select reason, count(*) from photo where status!='ok' group by reason"))

    workers = [p for p, ph in ok.items() if len(ph) >= 2 and persons[p][0] != "fairface"]
    stranger_photos = []
    for p, ph in ok.items():
        if persons[p][0] == "fairface" or len(ph) == 1:
            stranger_photos += [(p, x) for x in ph]
    enroll = {p: ok[p][0] for p in workers}
    probes = [(p, x) for p in workers for x in ok[p][1:]]

    report = {"people_in_db": len(persons), "photos_in_db": total_photos, "rejected_by_quality_gate": rejected,
              "workers_enrolled": len(workers), "enroll_photos_per_worker": 1,
              "genuine_scans": len(probes), "stranger_photos": len(stranger_photos),
              "workers_by_source": {}, "strangers_by_group": {}, "models": {}}
    for p in workers:
        s = persons[p][0]; report["workers_by_source"][s] = report["workers_by_source"].get(s, 0) + 1
    for p, _ in stranger_photos:
        g = persons[p][2] if persons[p][0] == "fairface" else "LFW single-photo people"
        report["strangers_by_group"][g] = report["strangers_by_group"].get(g, 0) + 1

    for model in ("auraface_glintr100", "sface"):
        vec = {pid: np.frombuffer(b, np.float32) for pid, b in
               con.execute("select photo_id, vec from embedding where model=?", (model,))}
        wlist = [p for p in workers if enroll[p] in vec]
        idx = {p: i for i, p in enumerate(wlist)}
        m = GalleryMatcher(cfg.aggregation.mode, cfg.aggregation.k)
        m.load(np.array([idx[p] for p in wlist]), np.stack([vec[enroll[p]] for p in wlist]))
        # one matrix product: all probes x all workers (single photo per worker, so score = cosine)
        G = np.stack([vec[enroll[p]] for p in wlist])

        def top2(photo_ids):
            Q = np.stack([vec[x] for x in photo_ids])
            S = Q @ G.T
            o = np.argsort(-S, axis=1)[:, :2]
            r = np.arange(len(Q))
            return o[:, 0], S[r, o[:, 0]], S[r, o[:, 1]]

        gp = [(p, x) for p, x in probes if x in vec and p in idx]
        sp = [(p, x) for p, x in stranger_photos if x in vec]
        g_best, g_s1, g_s2 = top2([x for _, x in gp])
        s_best, s_s1, s_s2 = top2([x for _, x in sp])
        g_true = np.array([idx[p] for p, _ in gp])
        g_margin, s_margin = g_s1 - g_s2, s_s1 - s_s2
        g_correct = g_best == g_true
        src_g = np.array([persons[p][0] for p, _ in gp])
        grp_s = np.array([persons[p][2] if persons[p][0] == "fairface" else "LFW single-photo people" for p, _ in sp])

        def outcome(th, s1, mg):
            acc = (s1 >= th.accept) & (mg >= th.min_margin)
            rev = ((s1 >= th.accept) & (mg < th.min_margin)) | ((s1 >= th.review) & (s1 < th.accept))
            return acc, rev

        c = cfg.thresholds[model]
        th = Thresholds(c.accept, c.review, c.min_margin)
        ga, gr = outcome(th, g_s1, g_margin)
        sa, sr = outcome(th, s_s1, s_margin)
        e = {"thresholds": c.model_dump(), "workers_in_gallery": len(wlist),
             "genuine": {"n": len(gp), "pass_correct": int((ga & g_correct).sum()),
                         "pass_wrong_worker": int((ga & ~g_correct).sum()), "review": int(gr.sum()),
                         "deny": int((~ga & ~gr).sum())},
             "strangers": {"n": len(sp), "false_accept": int(sa.sum()), "review": int(sr.sum()),
                           "deny": int((~sa & ~sr).sum())},
             "false_accept_ci95": wilson(int(sa.sum()), len(sp)),
             "by_source_genuine": {}, "by_group_strangers": {}, "sweep": []}
        for s in sorted(set(src_g)):
            k = src_g == s
            e["by_source_genuine"][s] = {"n": int(k.sum()), "pass_correct": int((ga & g_correct & k).sum()),
                                         "pass_wrong": int((ga & ~g_correct & k).sum()),
                                         "review": int((gr & k).sum()), "deny": int((~ga & ~gr & k).sum())}
        for g in sorted(set(grp_s)):
            k = grp_s == g
            e["by_group_strangers"][g] = {"n": int(k.sum()), "false_accept": int((sa & k).sum()),
                                          "review": int((sr & k).sum()),
                                          "max_score": round(float(s_s1[k].max()), 3)}
        for t in np.round(np.arange(0.30, 0.76, 0.05), 2):
            tt = Thresholds(float(t), min(c.review, float(t)), c.min_margin)
            a1, r1 = outcome(tt, g_s1, g_margin); a2, r2 = outcome(tt, s_s1, s_margin)
            e["sweep"].append({"accept": float(t), "genuine_pass": round(float((a1 & g_correct).sum() / len(gp)), 4),
                               "genuine_review": round(float(r1.sum() / len(gp)), 4),
                               "wrong_worker_pass": round(float((a1 & ~g_correct).sum() / len(gp)), 4),
                               "stranger_false_accept": round(float(a2.sum() / len(sp)), 4),
                               "stranger_false_accept_n": int(a2.sum())})
        report["models"][model] = e

    out = ROOT / "data" / "eval" / "reports" / f"testdb_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    con.execute("create table if not exists eval_run(stamp text, report text)")
    con.execute("insert into eval_run values(?,?)", (time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(report, default=float)))
    con.commit()
    print(json.dumps(report, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
