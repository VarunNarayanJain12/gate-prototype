"""Gallery-level evaluation: how the REAL decision rules behave with many enrolled workers.

Why this exists: with N workers enrolled, a stranger gets N chances to look similar, so the
per-pair numbers from evaluate_lfw.py / evaluate_fairface.py are too optimistic. This script
simulates the actual gate:

  1. Workers = identities that have several photos (LFW people, or your own folder layout).
     Their first `--enroll` photos form the gallery; the remaining photos are genuine probes.
  2. Strangers = photos of people who are NOT enrolled (other LFW people, optionally FairFace).
  3. Every probe goes through matcher + decision policy. We count outcomes and sweep thresholds.

Outputs a JSON report and an HTML report in data/eval/reports/.

Usage:
    $env:PYTHONPATH="backend"
    .venv\\Scripts\\python scripts\\evaluate_faces.py --workers 150 --strangers 400
    # your own photos: data/eval/own/<person>/*.jpg are added as extra workers with --include-own
"""
from __future__ import annotations

import argparse
import html
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from app.core.face.matcher import GalleryMatcher
from app.core.face.pipeline import FacePipeline
from app.core.face.policy import DecisionPolicy, Thresholds
from app.settings import load_face_policy

ROOT = Path(__file__).resolve().parents[1]
LFW = ROOT / "data" / "eval" / "public" / "lfw" / "lfw"
OWN = ROOT / "data" / "eval" / "own"
FAGE = ROOT / "data" / "eval" / "public" / "fage_dl" / "x" / "FAGE"
FAIRFACE = ROOT / "data" / "eval" / "public" / "fairface_dl" / "validation.parquet"
RACES = {0: "East Asian", 1: "Indian", 2: "Black", 3: "White", 4: "Middle Eastern",
         5: "Latino_Hispanic", 6: "Southeast Asian"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def embed_files(pipe: FacePipeline, items: list[tuple[str, bytes | Path]]):
    """items: (label, path-or-bytes). Returns {label: [ {model: vec} ]} plus a rejection count."""
    out: dict[str, list[dict]] = defaultdict(list)
    rejected = Counter()
    for label, src in items:
        data = np.frombuffer(src, np.uint8) if isinstance(src, bytes) else None
        img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None else cv2.imread(str(src))
        res = pipe.process(img, all_models=True) if img is not None else None
        if res is None or res.reason != "ok":
            rejected[res.reason if res else "unreadable"] += 1
            continue
        out[label].append({e.model_name: e.vector for e in res.embeddings})
    return out, rejected


def build_matcher(gallery: dict[str, list[dict]], model: str, aggregation: str, k: int):
    ids, vecs, names = [], [], []
    for i, (name, embs) in enumerate(gallery.items()):
        names.append(name)
        for e in embs:
            if model in e:
                ids.append(i)
                vecs.append(e[model])
    m = GalleryMatcher(aggregation, k)
    m.load(np.array(ids), np.stack(vecs))
    return m, names


def top_two(matcher: GalleryMatcher, vec: np.ndarray):
    r = matcher.match(vec, top_n=2)
    best = r[0]
    second = r[1].score if len(r) > 1 else None
    return best.worker_id, best.score, second


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=100, help="enrolled identities taken from LFW")
    ap.add_argument("--enroll", type=int, default=3, help="photos per worker used for enrollment")
    ap.add_argument("--strangers", type=int, default=300, help="LFW photos of people NOT enrolled")
    ap.add_argument("--fairface-strangers", type=int, default=0, help="extra strangers per race group")
    ap.add_argument("--include-own", action="store_true", help="add data/eval/own/<person> as workers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", choices=["lfw", "fage"], default="lfw",
                    help="fage = African faces (Kaggle FAGE_v2): workers AND strangers are all African")
    args = ap.parse_args()

    random.seed(args.seed)
    policy_cfg = load_face_policy(ROOT / "config")
    pipe = FacePipeline.default()
    pipe.quality = policy_cfg.quality_config()

    # ---- choose identities -----------------------------------------------------------
    if args.source == "fage":
        people = defaultdict(list)
        for split in ("Training", "Test"):
            for d in (FAGE / split).iterdir():
                if d.is_dir():
                    people[d.name] += sorted(q for q in d.iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png"))
        people = {n: sorted(f) for n, f in people.items()}
    else:
        people = {d.name: sorted(d.glob("*.jpg")) for d in LFW.iterdir() if d.is_dir()}
    eligible = [n for n, f in people.items() if len(f) >= args.enroll + 1]   # needs probe photos
    random.shuffle(eligible)
    worker_names = eligible[: args.workers]
    others = [n for n in people if n not in set(worker_names)]
    random.shuffle(others)

    enroll_items, probe_items, stranger_items = [], [], []
    for n in worker_names:
        files = people[n]
        enroll_items += [(n, p) for p in files[: args.enroll]]
        probe_items += [(n, p) for p in files[args.enroll: args.enroll + 3]]
    for n in others:
        if len(stranger_items) >= args.strangers:
            break
        stranger_items.append((n, people[n][0]))

    own_workers = []
    if args.include_own and OWN.exists():
        for d in sorted(OWN.iterdir()):
            files = sorted(d.glob("*.jpg"))
            if d.is_dir() and len(files) > args.enroll:
                own_workers.append(d.name)
                enroll_items += [(f"own:{d.name}", p) for p in files[: args.enroll + 3]]
                probe_items += [(f"own:{d.name}", p) for p in files[args.enroll + 3:]]

    ff_groups: dict[str, list] = {}
    if args.fairface_strangers:
        import pandas as pd
        df = pd.read_parquet(FAIRFACE)
        for code, g in RACES.items():
            if g in ("Black", "White", "East Asian", "Indian"):
                sub = df[df.race == code].sample(args.fairface_strangers, random_state=args.seed)
                ff_groups[g] = [(f"ff:{g}", r.image["bytes"]) for r in sub.itertuples()]

    t0 = time.time()
    print(f"embedding: {len(enroll_items)} enrollment, {len(probe_items)} probe, "
          f"{len(stranger_items)} LFW strangers ...", flush=True)
    gallery, rej_enroll = embed_files(pipe, enroll_items)
    probes, rej_probe = embed_files(pipe, probe_items)
    strangers, rej_strangers = embed_files(pipe, stranger_items)
    ff_emb = {g: embed_files(pipe, items) for g, items in ff_groups.items()}
    print(f"embedding done in {time.time() - t0:.0f}s", flush=True)

    gallery = {k: v for k, v in gallery.items() if v}
    n_workers = len(gallery)
    report: dict = {
        "workers_enrolled": n_workers, "enroll_photos_per_worker": args.enroll,
        "genuine_probes": sum(len(v) for v in probes.values()),
        "lfw_strangers": sum(len(v) for v in strangers.values()),
        "quality_gate_rejections": {"enrollment": dict(rej_enroll), "genuine": dict(rej_probe),
                                    "strangers": dict(rej_strangers)},
        "aggregation": policy_cfg.aggregation.model_dump(), "models": {},
    }

    for model in ("auraface_glintr100", "sface"):
        if not any(model in e for embs in gallery.values() for e in embs):
            continue
        matcher, names = build_matcher(gallery, model, policy_cfg.aggregation.mode, policy_cfg.aggregation.k)

        def scores_for(group: dict[str, list[dict]]):
            rows = []
            for label, embs in group.items():
                for e in embs:
                    if model in e:
                        wid, s1, s2 = top_two(matcher, e[model])
                        rows.append((label, names[wid], s1, s2))
            return rows

        genuine = scores_for(probes)
        impostor = scores_for(strangers)
        ff_rows = {g: scores_for(emb) for g, (emb, _) in ff_emb.items()}

        g_s1 = np.array([r[2] for r in genuine])
        g_margin = np.array([r[2] - (r[3] if r[3] is not None else 0.0) for r in genuine])
        g_correct = np.array([r[0] == r[1] for r in genuine])
        i_s1 = np.array([r[2] for r in impostor])
        i_margin = np.array([r[2] - (r[3] if r[3] is not None else 0.0) for r in impostor])

        def outcomes(th: Thresholds, s1, margin):
            accept = (s1 >= th.accept) & (margin >= th.min_margin)
            review = ((s1 >= th.accept) & (margin < th.min_margin)) | ((s1 >= th.review) & (s1 < th.accept))
            return accept, review

        # ---- the configured thresholds --------------------------------------------------
        cfg = policy_cfg.thresholds[model]
        th = Thresholds(cfg.accept, cfg.review, cfg.min_margin)
        g_acc, g_rev = outcomes(th, g_s1, g_margin)
        i_acc, i_rev = outcomes(th, i_s1, i_margin)
        g_wrong_pass = g_acc & ~g_correct  # accepted, but as the WRONG worker
        entry = {
            "thresholds": cfg.model_dump(),
            "genuine": {"n": len(genuine),
                        "pass_correct": int((g_acc & g_correct).sum()),
                        "pass_wrong_worker": int(g_wrong_pass.sum()),
                        "review": int(g_rev.sum()),
                        "deny": int((~g_acc & ~g_rev).sum())},
            "strangers": {"n": len(impostor), "false_accept": int(i_acc.sum()), "review": int(i_rev.sum()),
                          "deny": int((~i_acc & ~i_rev).sum())},
            "false_accept_rate_ci95": wilson(int(i_acc.sum()) + int(g_wrong_pass.sum()),
                                             len(impostor) + len(genuine)),
            "stranger_score_p99": float(np.percentile(i_s1, 99)) if len(i_s1) else None,
            "stranger_score_max": float(i_s1.max()) if len(i_s1) else None,
            "genuine_score_p05": float(np.percentile(g_s1, 5)) if len(g_s1) else None,
            "by_group": {},
        }
        for g, rows in ff_rows.items():
            s1 = np.array([r[2] for r in rows]); mg = np.array([r[2] - (r[3] or 0.0) for r in rows])
            acc, rev = outcomes(th, s1, mg)
            entry["by_group"][g] = {"n": len(rows), "false_accept": int(acc.sum()), "review": int(rev.sum()),
                                    "stranger_score_max": float(s1.max()) if len(s1) else None}

        # ---- threshold sweep (margin fixed at the configured value) ----------------------
        sweep = []
        for t in np.round(np.arange(0.25, 0.81, 0.05), 2):
            th_t = Thresholds(float(t), min(cfg.review, float(t)), cfg.min_margin)
            ga, gr = outcomes(th_t, g_s1, g_margin)
            ia, ir = outcomes(th_t, i_s1, i_margin)
            n_g, n_i = max(len(genuine), 1), max(len(impostor), 1)
            sweep.append({"accept": float(t),
                          "genuine_pass_correct_rate": float((ga & g_correct).sum() / n_g),
                          "genuine_review_rate": float(gr.sum() / n_g),
                          "genuine_deny_rate": float((~ga & ~gr).sum() / n_g),
                          "wrong_worker_pass_rate": float((ga & ~g_correct).sum() / n_g),
                          "stranger_false_accept_rate": float(ia.sum() / n_i),
                          "stranger_review_rate": float(ir.sum() / n_i)})
        entry["sweep"] = sweep
        report["models"][model] = entry

    out_dir = ROOT / "data" / "eval" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = args.source + "_" + time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"faces_{stamp}.json").write_text(json.dumps(report, indent=2, default=float))
    (out_dir / f"faces_{stamp}.html").write_text(render_html(report), encoding="utf-8")
    print(json.dumps(report["models"], indent=1, default=float)[:3500])
    print("wrote", out_dir / f"faces_{stamp}.html")


def render_html(r: dict) -> str:
    e = html.escape
    parts = ["<!doctype html><meta charset=utf-8><title>Face evaluation</title>"
             "<style>body{font:14px system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}"
             "table{border-collapse:collapse;margin:.5rem 0 1.5rem}td,th{border:1px solid #ccc;padding:4px 10px;"
             "text-align:right}th{background:#f3f3f3}.warn{background:#fff4d6;padding:.6rem 1rem;border-left:4px solid #e0a800}"
             "</style><h1>Face evaluation report</h1>",
             f"<p>{r['workers_enrolled']} workers enrolled with {r['enroll_photos_per_worker']} photos each; "
             f"{r['genuine_probes']} genuine probes; {r['lfw_strangers']} strangers. Aggregation: "
             f"{e(json.dumps(r['aggregation']))}.</p>",
             "<p class=warn><b>Read with care.</b> LFW is mostly Western celebrity photos, so this shows the "
             "mechanics and how the numbers move with the number of workers. It says nothing about accuracy "
             "on Zimbabwean workers. Rates come with small samples; see the confidence interval.</p>"]
    for model, m in r["models"].items():
        g, s = m["genuine"], m["strangers"]
        lo, hi = m["false_accept_rate_ci95"]
        parts.append(f"<h2>{e(model)}</h2><p>Thresholds: {e(json.dumps(m['thresholds']))}</p>"
                     f"<table><tr><th></th><th>n</th><th>pass (right worker)</th><th>pass (WRONG worker)</th>"
                     f"<th>review</th><th>deny</th></tr>"
                     f"<tr><td>Genuine photos</td><td>{g['n']}</td><td>{g['pass_correct']}</td>"
                     f"<td>{g['pass_wrong_worker']}</td><td>{g['review']}</td><td>{g['deny']}</td></tr>"
                     f"<tr><td>Strangers</td><td>{s['n']}</td><td>{s['false_accept']} (false accept)</td>"
                     f"<td>-</td><td>{s['review']}</td><td>{s['deny']}</td></tr></table>"
                     f"<p>Combined false-accept rate 95% interval: {lo:.2%} to {hi:.2%}. "
                     f"Highest stranger score: {m['stranger_score_max']}</p>")
        parts.append("<table><tr><th>accept thr.</th><th>genuine pass</th><th>genuine review</th>"
                     "<th>genuine deny</th><th>wrong-worker pass</th><th>stranger false accept</th>"
                     "<th>stranger review</th></tr>")
        for row in m["sweep"]:
            parts.append("<tr>" + f"<td>{row['accept']:.2f}</td>" + "".join(
                f"<td>{row[k]:.1%}</td>" for k in ("genuine_pass_correct_rate", "genuine_review_rate",
                                                   "genuine_deny_rate", "wrong_worker_pass_rate",
                                                   "stranger_false_accept_rate", "stranger_review_rate")) + "</tr>")
        parts.append("</table>")
        if m["by_group"]:
            parts.append("<h3>Strangers by group (FairFace)</h3><table><tr><th>group</th><th>n</th>"
                         "<th>false accepts</th><th>review</th><th>max score</th></tr>")
            for gname, v in m["by_group"].items():
                parts.append(f"<tr><td>{e(gname)}</td><td>{v['n']}</td><td>{v['false_accept']}</td>"
                             f"<td>{v['review']}</td><td>{v['stranger_score_max']:.3f}</td></tr>")
            parts.append("</table>")
    return "\n".join(parts)


if __name__ == "__main__":
    main()
