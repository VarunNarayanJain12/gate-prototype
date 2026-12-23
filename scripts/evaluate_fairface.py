"""Check detection rate and false-match rate by demographic group on FairFace (CC BY 4.0).

FairFace has one photo per person, so it cannot test same-person matching. We treat
every pair of different images as a DIFFERENT person and measure how often two
strangers would be accepted at a given threshold, per group. Differences between
groups are a warning sign for bias; this is a screening test, not proof.

Usage:
    $env:PYTHONPATH="backend"
    .venv\\Scripts\\python scripts\\evaluate_fairface.py --per-group 120 --thresholds 0.24 0.30 0.40
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from app.core.face.pipeline import FacePipeline

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data" / "eval" / "public" / "fairface_dl" / "validation.parquet"
RACES = {0: "East Asian", 1: "Indian", 2: "Black", 3: "White", 4: "Middle Eastern",
         5: "Latino_Hispanic", 6: "Southeast Asian"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=120)
    ap.add_argument("--groups", nargs="*", default=["Black", "White", "East Asian", "Indian"])
    ap.add_argument("--thresholds", nargs="*", type=float, default=[0.24, 0.30, 0.40])
    args = ap.parse_args()

    df = pd.read_parquet(PARQUET)
    pipe = FacePipeline.default()
    report: dict = {"per_group": args.per_group, "thresholds": args.thresholds, "groups": {}}
    t0 = time.time()
    for g in args.groups:
        code = next(k for k, v in RACES.items() if v == g)
        sub = df[df["race"] == code].sample(n=min(args.per_group, int((df["race"] == code).sum())),
                                            random_state=0)
        vecs: dict[str, list[np.ndarray]] = {}
        reasons: dict[str, int] = {}
        for row in sub.itertuples():
            img = cv2.imdecode(np.frombuffer(row.image["bytes"], np.uint8), cv2.IMREAD_COLOR)
            res = pipe.process(img, all_models=True)
            if res.reason != "ok":
                key = res.reason + (":" + ",".join(res.quality.reasons) if res.quality else "")
                reasons[key] = reasons.get(key, 0) + 1
                continue
            for e in res.embeddings:
                vecs.setdefault(e.model_name, []).append(e.vector)
        entry = {"images": len(sub), "usable": len(next(iter(vecs.values()), [])),
                 "rejected_reasons": reasons, "models": {}}
        for model, vs in vecs.items():
            m = np.stack(vs)
            sims = (m @ m.T)[np.triu_indices(len(m), k=1)]  # all stranger pairs
            entry["models"][model] = {
                "stranger_pairs": int(len(sims)), "mean_score": float(sims.mean()),
                "p99_score": float(np.percentile(sims, 99)),
                "false_accept_rate": {str(t): float((sims >= t).mean()) for t in args.thresholds},
            }
        report["groups"][g] = entry
        print(g, "done", f"{time.time() - t0:.0f}s", flush=True)

    out_dir = ROOT / "data" / "eval" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"fairface_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
