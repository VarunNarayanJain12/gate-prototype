"""Standard face-verification benchmarks (LFW, CFP-FP, AgeDB-30, CALFW, CPLFW) on our two embedders.

Each benchmark is a list of pairs (same person / different person) of already-aligned 112x112 faces. We feed the
crops straight to the embedders (no detection step), so this measures the recognition models alone and lets us
compare with published numbers. Files are insightface-style .bin pickles; we read them with a RESTRICTED unpickler
that only allows plain data, because opening an arbitrary pickle can run code.
"""
import argparse, io, json, pickle, time
from pathlib import Path
import cv2, numpy as np
from app.core.face.pipeline import FacePipeline

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data/eval/public/bench"
OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
      ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("builtins", "bytearray")}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in OK: return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_bin(path):
    with open(path, "rb") as f:
        bins, same = Safe(f, encoding="bytes").load()
    return [bytes(b) if not isinstance(b, bytes) else b for b in bins], [bool(x) for x in same]


def eer_and_acc(scores, same):
    s, y = np.asarray(scores), np.asarray(same)
    ths = np.unique(np.round(s, 3))
    best = (0, 0)
    far = np.array([(s[~y] >= t).mean() for t in ths]); frr = np.array([(s[y] < t).mean() for t in ths])
    i = int(np.argmin(np.abs(far - frr))); eer = float((far[i] + frr[i]) / 2)
    accs = [((s[y] >= t).sum() + (s[~y] < t).sum()) / len(s) for t in ths]
    j = int(np.argmax(accs))
    def thr_at(target):   # lowest threshold whose false-accept rate is <= target
        ok = [t for t, f in zip(ths, far) if f <= target]; return float(ok[0]) if ok else None
    def tar_at(target):
        t = thr_at(target); return None if t is None else float((s[y] >= t).mean())
    return {"eer": round(eer, 4), "best_acc": round(float(accs[j]), 4), "best_thr": float(ths[j]),
            "thr_at_far_1e-2": thr_at(0.01), "tar_at_far_1e-2": tar_at(0.01),
            "thr_at_far_1e-3": thr_at(0.001), "tar_at_far_1e-3": tar_at(0.001)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", type=int, default=1000); ap.add_argument("--sets", default="lfw,cfp_fp,agedb_30,calfw,cplfw")
    a = ap.parse_args()
    pipe = FacePipeline.default(); embs = {e.name: e for e in pipe.embedders}
    report = {}
    for name in a.sets.split(","):
        p = BENCH / f"{name}.bin"
        if not p.exists(): continue
        bins, same = load_bin(p); n_pairs = len(same); step = max(1, n_pairs // a.pairs); idx = list(range(0, n_pairs, step))[:a.pairs]
        t0 = time.time(); res = {}
        crops = {}
        for i in idx:
            for k in (2 * i, 2 * i + 1):
                img = cv2.imdecode(np.frombuffer(bins[k], np.uint8), cv2.IMREAD_COLOR)
                crops[k] = cv2.resize(img, (112, 112)) if img.shape[:2] != (112, 112) else img
        for mname, e in embs.items():
            V = {k: e.embed(c) for k, c in crops.items()}
            sc = [float(V[2 * i] @ V[2 * i + 1]) for i in idx]; sm = [same[i] for i in idx]
            res[mname] = eer_and_acc(sc, sm)
        report[name] = {"pairs": len(idx), "positives": int(sum(same[i] for i in idx)), "models": res}
        print(name, json.dumps(report[name]["models"], default=float), f"{time.time()-t0:.0f}s", flush=True)
    out = ROOT / "data/eval/reports" / f"benchmarks_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=float)); print("wrote", out)


if __name__ == "__main__":
    main()
