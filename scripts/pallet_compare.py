"""Compare models on a few pallets through Cheaper Inference, with a hard spending stop.
python scripts/pallet_compare.py            run what is still missing
python scripts/pallet_compare.py --dry-run  show the plan and worst-case cost, send nothing
python scripts/pallet_compare.py gemini-helium VIDEO_ID   only this model and video"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.core.pallet import counter  # noqa: E402
from app.services.pallet_service import PalletService, write_json  # noqa: E402
from app.settings import Settings  # noqa: E402

svc = PalletService(Settings().data_dir)

LIMIT = 0.90   # US dollars across all runs; leaves room under the agreed $1
VIDEOS = ["IMG_3532", "IMG_3537", "IMG_3528"]
# list price per 1M tokens (in, out), cheapest first. List price, not the discount, so the guard errs high.
MODELS = {"qwen4-35b-a3b": (0.06, 0.40), "gpt-6-luna": (0.10, 0.50), "muse-ember-1.1": (0.07, 0.35),
          "claude-haiku-5.5": (0.10, 0.50), "gpt-6.1-terra": (1.0, 5.0), "qwen4-max": (1.5, 4.5),
          "gemini-helium": (1.5, 7.5), "gemini-4-hydrogen": (1.5, 7.5), "gpt-6.2-sol": (2.0, 10.0), "gemini-4-neon": (3.0, 15.0)}
MAX_IN, MAX_OUT = 45_000, 16_000   # most one call could use
STORE = svc.root / "compare.json"


def cost(model, tokens_in, tokens_out):
    i, o = MODELS[model]
    return (tokens_in * i + tokens_out * o) / 1e6


def main(dry: bool, models=tuple(MODELS), videos=tuple(VIDEOS)) -> None:
    log = svc.compare_log()
    truth = svc.truth()
    for model in models:
        for vid in videos:
            key, worst = f"{model}/{vid}", cost(model, MAX_IN, MAX_OUT)
            if key in log["runs"]:
                continue
            if dry:
                print(f"{key:32} worst case ${worst:.4f}")
                continue
            if log["spent"] + worst > LIMIT:
                print(f"{key}: skipped, could pass the ${LIMIT} stop (spent ${log['spent']:.3f})", flush=True)
                continue
            # Count the worst case first, so a crash or an unanswered call can never hide spending.
            log["spent"] += worst
            write_json(STORE, log)
            photos = [svc.photo(vid, i + 1) for i in range(len(svc.frames(vid)))]
            cfg = counter.PalletConfig(ai_provider="cheaper", pallet_model=model, pallet_backups="")   # no backup: test this model only
            try:
                res, meta = counter.analyse(photos, cfg)
            except counter.CountError as e:
                print(f"{key}: {e}", flush=True)
                if "error 4" in str(e) or "error 5" in str(e):   # refused before any work was done
                    log["spent"] -= worst
                    write_json(STORE, log)
                if "error 401" in str(e) or "error 402" in str(e):
                    return
                continue
            u = meta["usage"]
            real = cost(model, u.get("prompt_tokens", MAX_IN), u.get("completion_tokens", MAX_OUT))
            total = sum(p.estimated_total for p in res.pallets)
            log["spent"] += real - worst
            log["runs"][key] = {"total": total, "layers": [[x.count for x in p.layers] for p in res.pallets],
                                "cost": round(real, 5), "seconds": meta["seconds"], "usage": u,
                                "result": res.model_dump()}
            write_json(STORE, log)
            print(f"{key:32} total {total:4} real {truth.get(vid, '?'):>4} {log['runs'][key]['layers']} "
                  f"${real:.4f} {meta['seconds']}s  spent ${log['spent']:.3f}", flush=True)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    main("--dry-run" in sys.argv, names[:1] or MODELS, names[1:] or VIDEOS)
