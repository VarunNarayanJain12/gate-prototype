"""Pallet videos: which ones there are, counting one, and the saved answers. Everything is files under data/pallets."""
from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from app.core.pallet import counter
from app.core.pallet.frames import pick_frames
from app.core.pallet.schema import Analysis, checks

TYPES = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".3gp"}
MAX_UPLOAD_MB = 300


class PalletError(RuntimeError):
    """Carries what the API should answer; the message is safe to show on the page."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _total(result: dict) -> int:
    return sum(p["estimated_total"] for p in result["pallets"])


class PalletService:
    def __init__(self, data_dir: Path):
        self.root = Path(data_dir) / "pallets"
        self._lock = threading.Lock()   # one count at a time: decoding video is heavy, and each count costs money

    # ---- videos ----
    def videos(self) -> dict[str, Path]:
        """id -> file. Every request is looked up here, so it can never name another path."""
        return {re.sub(r"[^A-Za-z0-9_-]", "_", p.stem): p for folder in ("source", "uploads")
                for p in sorted((self.root / folder).rglob("*")) if p.suffix.lower() in TYPES}

    def video(self, vid: str) -> Path:
        try:
            return self.videos()[vid]
        except KeyError:
            raise PalletError(404, "video_not_found", "Unknown video") from None

    def photo(self, vid: str, n: int) -> Path:
        self.video(vid)
        path = self.root / "frames" / vid / f"{n:02d}.jpg"
        if not path.exists():
            raise PalletError(404, "photo_not_found", "No such photo")
        return path

    def save_upload(self, name: str, src: BinaryIO) -> str:
        ext = Path(name).suffix.lower()
        if ext not in TYPES:
            raise PalletError(415, "not_a_video", "Please choose a video file (mp4, mov, avi, webm, mkv or 3gp).")
        dest = self.root / "uploads" / f"{re.sub(r'[^A-Za-z0-9_-]', '_', Path(name).stem)[:60]}_{uuid.uuid4().hex[:6]}{ext}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        size = 0
        with dest.open("wb") as f:
            while (chunk := src.read(1 << 20)) and size <= MAX_UPLOAD_MB << 20:
                size += len(chunk)
                f.write(chunk)
        if size > MAX_UPLOAD_MB << 20:
            dest.unlink()
            raise PalletError(413, "video_too_large", f"The video is larger than {MAX_UPLOAD_MB} MB.")
        return dest.stem

    def delete(self, vid: str) -> None:
        """Removes the video and everything made from it: photos, answers and the real count."""
        path = self.video(vid)
        if not self._lock.acquire(blocking=False):
            raise PalletError(409, "busy", "A video is being counted. Try again in a moment.")
        try:
            try:
                path.unlink()
            except PermissionError:   # Windows only: the file is still being played
                raise PalletError(409, "in_use", "The video is still open. Close it and try again.") from None
            shutil.rmtree(self.root / "frames" / vid, ignore_errors=True)
            (self.root / "results" / f"{vid}.json").unlink(missing_ok=True)
            log, truth = self.compare_log(), self.truth()
            runs = {k: r for k, r in log["runs"].items() if k.rsplit("/", 1)[1] != vid}
            if len(runs) != len(log["runs"]):
                write_json(self.root / "compare.json", {**log, "runs": runs})
            if truth.pop(vid, None) is not None:
                write_json(self.root / "truth.json", truth)
        finally:
            self._lock.release()

    # ---- counting ----
    def frames(self, vid: str) -> list[dict]:
        """The chosen photos, picked once and kept."""
        folder = self.root / "frames" / vid
        chosen = read_json(folder / "frames.json", None)
        if not chosen:
            chosen = pick_frames(self.video(vid), folder)
            write_json(folder / "frames.json", chosen)
        return chosen

    def count(self, vid: str) -> dict:
        self.video(vid)
        if not self._lock.acquire(blocking=False):
            raise PalletError(409, "busy", "Another video is being counted. Try again in a moment.")
        try:
            chosen = self.frames(vid)
            result, meta = counter.analyse([self.root / "frames" / vid / f["file"] for f in chosen])
        except (counter.CountError, ValueError) as e:
            raise PalletError(502, "count_failed", str(e)) from None
        finally:
            self._lock.release()
        notes = ["The main AI model did not answer, so the backup was used."] if meta["backup_used"] else []
        record = {"video_id": vid, "analysed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **meta, "frames": chosen,
                  "checks": notes + checks(result), "result": result.model_dump()}
        write_json(self.root / "results" / f"{vid}.json", record)
        return record

    # ---- saved answers ----
    def compare_log(self) -> dict:
        return read_json(self.root / "compare.json", {"spent": 0.0, "runs": {}})

    def truth(self) -> dict[str, int]:
        return read_json(self.root / "truth.json", {})

    def confirm(self, vid: str, count: int | None) -> None:
        self.video(vid)
        truth = self.truth()
        truth.pop(vid, None)
        if count is not None:
            truth[vid] = count
        write_json(self.root / "truth.json", truth)

    def records(self, vid: str) -> list[dict]:
        """Every saved answer for a video: the normal count, then the comparison runs with the main model's first."""
        self.video(vid)
        main = read_json(self.root / "results" / f"{vid}.json", None)
        runs = []
        for key, r in self.compare_log()["runs"].items():
            model, v = key.rsplit("/", 1)
            if v == vid:
                runs.append({"video_id": vid, "model": model, "provider": "cheaper", "seconds": r["seconds"], "cost": r["cost"],
                            "usage": r["usage"], "frames": read_json(self.root / "frames" / vid / "frames.json", []),
                            "checks": checks(Analysis.model_validate(r["result"])), "result": r["result"]})
        best = counter.PalletConfig().pallet_model
        return ([main] if main else []) + sorted(runs, key=lambda r: r["model"] != best)

    def overview(self) -> list[dict]:
        truth, out = self.truth(), []
        for vid, p in self.videos().items():
            rec = next(iter(self.records(vid)), None)
            pallets = rec["result"]["pallets"] if rec else []
            out.append({"id": vid, "name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1), "done": bool(rec),
                        "total": _total(rec["result"]) if rec else None,
                        "item_type": pallets[0]["item_type"] if pallets else None,
                        "brand": pallets[0]["brand"] if pallets else None, "confirmed": truth.get(vid)})
        return out

    def comparison(self) -> dict:
        log, rows = self.compare_log(), {}
        for key, r in log["runs"].items():
            model, vid = key.rsplit("/", 1)
            rows.setdefault(model, {})[vid] = {k: r[k] for k in ("total", "layers", "cost", "seconds")}
        for vid in {v for r in rows.values() for v in r}:   # a normal paid count is that model's answer too
            rec = read_json(self.root / "results" / f"{vid}.json", None)
            if rec and rec.get("cost") is not None:
                rows.setdefault(rec["model"], {}).setdefault(vid, {
                    "total": _total(rec["result"]), "cost": rec["cost"], "seconds": rec["seconds"],
                    "layers": [[x["count"] for x in p["layers"]] for p in rec["result"]["pallets"]]})
        return {"spent": log["spent"], "models": rows, "confirmed": self.truth()}
