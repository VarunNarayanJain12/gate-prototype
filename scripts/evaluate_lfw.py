"""Evaluate face models on the official LFW verification pairs.

Usage (from the project root):
    $env:PYTHONPATH="backend"
    .venv\\Scripts\\python scripts\\evaluate_lfw.py --folds 1

LFW is mostly Western celebrity photos, so this is a sanity baseline for the
code and the models. It says nothing about accuracy on Zimbabwean workers.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from app.core.face.pipeline import FacePipeline

ROOT = Path(__file__).resolve().parents[1]
LFW = ROOT / "data" / "eval" / "public" / "lfw"


def read_pairs(folds: int):
    lines = (LFW / "pairs.txt").read_text().splitlines()
    n_folds, per = (int(x) for x in lines[0].split())
    pairs, i = [], 1
    for fold in range(n_folds):
        for _ in range(per):  # same person
            name, a, b = lines[i].split(); i += 1
            pairs.append((fold, True, _img(name, a), _img(name, b)))
        for _ in range(per):  # different people
            n1, a, n2, b = lines[i].split(); i += 1
            pairs.append((fold, False, _img(n1, a), _img(n2, b)))
    return [p for p in pairs if p[0] < folds]


def _img(name: str, idx: str) -> Path:
    return LFW / "lfw" / name / f"{name}_{int(idx):04d}.jpg"


def roc_summary(same: np.ndarray, diff: np.ndarray) -> dict:
    thresholds = np.linspace(-0.2, 1.0, 1201)
    tar = np.array([(same >= t).mean() for t in thresholds])   # genuine accepted
    far = np.array([(diff >= t).mean() for t in thresholds])   # impostor accepted
    frr = 1 - tar
    eer_i = int(np.argmin(np.abs(far - frr)))
    out = {"eer": float((far[eer_i] + frr[eer_i]) / 2), "eer_threshold": float(thresholds[eer_i]),
           "n_same": len(same), "n_diff": len(diff)}
    acc = [((same >= t).sum() + (diff < t).sum()) / (len(same) + len(diff)) for t in thresholds]
    out["best_accuracy"] = float(max(acc))
    out["best_accuracy_threshold"] = float(thresholds[int(np.argmax(acc))])
    for target in (0.01, 0.001):
        ok = np.where(far <= target)[0]
        if len(ok):
            j = ok[0]  # lowest threshold that keeps FAR at or under the target
            out[f"tar_at_far_{target}"] = {"threshold": float(thresholds[j]), "tar": float(tar[j]),
                                           "far": float(far[j])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=1, help="how many of the 10 LFW folds to run")
    args = ap.parse_args()

    pipe = FacePipeline.default()
    cache: dict[Path, dict | None] = {}
    rejected: dict[str, int] = {}

    def embed(path: Path):
        if path not in cache:
            img = cv2.imread(str(path))
            res = pipe.process(img, all_models=True) if img is not None else None
            if res is None or res.reason != "ok":
                key = "unreadable" if res is None else (res.reason + ":" + ",".join(
                    res.quality.reasons if res.quality else []))
                rejected[key] = rejected.get(key, 0) + 1
                cache[path] = None
            else:
                cache[path] = {e.model_name: e.vector for e in res.embeddings}
        return cache[path]

    pairs = read_pairs(args.folds)
    t0 = time.time()
    scores: dict[str, dict[bool, list[float]]] = {}
    skipped = {True: 0, False: 0}
    for k, (_, same, pa, pb) in enumerate(pairs, 1):
        ea, eb = embed(pa), embed(pb)
        if ea is None or eb is None:
            skipped[same] += 1
        else:
            for model in ea:
                if model in eb:
                    scores.setdefault(model, {True: [], False: []})[same].append(float(ea[model] @ eb[model]))
        if k % 100 == 0:
            print(f"{k}/{len(pairs)} pairs, {time.time() - t0:.0f}s", flush=True)

    report = {"folds": args.folds, "pairs": len(pairs), "images_embedded": len(cache),
              "pairs_skipped_by_quality_gate": {"same": skipped[True], "different": skipped[False]},
              "rejection_reasons": rejected, "models": {}}
    for model, d in scores.items():
        report["models"][model] = roc_summary(np.array(d[True]), np.array(d[False]))
    out_dir = ROOT / "data" / "eval" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lfw_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
