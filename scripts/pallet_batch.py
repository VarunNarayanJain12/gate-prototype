"""Count videos ahead of a demo. Each count uses paid credits.
python scripts/pallet_batch.py [video_id ...] [--redo] [--frames-only]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.services.pallet_service import PalletError, PalletService  # noqa: E402
from app.settings import Settings  # noqa: E402

svc = PalletService(Settings().data_dir)
ids = [a for a in sys.argv[1:] if not a.startswith("--")] or list(svc.videos())
for v in ids:   # one at a time: decoding several videos at once freezes a small PC
    svc.frames(v)
print("frames ready:", len(ids), flush=True)
if "--frames-only" not in sys.argv:
    for v in ids:
        if (svc.root / "results" / f"{v}.json").exists() and "--redo" not in sys.argv:
            print(v, "already done", flush=True)
            continue
        try:
            r = svc.count(v)
        except PalletError as e:
            print(v, "FAILED:", e, flush=True)
            continue
        for p in r["result"]["pallets"]:
            print(v, p["item_type"], p["brand"], p["pack_size"], [x["count"] for x in p["layers"]], "total",
                  p["estimated_total"], p["confidence"], r["model"], f"{r['seconds']}s", r["checks"], flush=True)
