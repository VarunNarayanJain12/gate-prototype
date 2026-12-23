"""Plate scan service: read the plate in a photo, decide against today's approved list, log the event."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Callable

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.plate.policy import PlateDecision, PlatePolicy, Reading, decide
from app.core.plate.reader import PlateRead
from app.db.models import ApprovedPlate, Gate, PlateEvent, new_id, utcnow
from app.services.attendance_service import ScanError
from app.services.plate_list_service import active_index

MAX_UPLOAD_MB = 15
MAX_SIDE = 1600           # photos are shrunk to this before reading (speed)
SNAPSHOT_SIDE = 1280


@dataclass
class PlateScanResult:
    event_id: str | None
    outcome: str
    reason: str
    plate: str | None                 # text as read
    normalised: str | None            # text after format fixes
    country: str
    read_confidence: float | None
    corrections: list[dict]
    matched: dict | None              # the approved-list plate it matched (or probably matched)
    candidates: list[dict]
    other_plates: list[dict] = field(default_factory=list)
    snapshot_url: str | None = None
    crop_url: str | None = None
    timestamp: datetime | None = None
    duplicate: bool = False           # same plate+outcome just seen: not logged again
    dry_run: bool = False


class PlateScanService:
    def __init__(self, reader_factory: Callable[[], object], data_dir: Path,
                 policy: PlatePolicy | None = None, debounce_seconds: int = 30):
        self._factory, self._reader, self._lock = reader_factory, None, Lock()
        self.data_dir, self.policy, self.debounce = Path(data_dir), policy or PlatePolicy(), debounce_seconds

    @property
    def reader(self):
        with self._lock:                      # models load once, on first scan
            if self._reader is None:
                self._reader = self._factory()
            return self._reader

    @property
    def loaded(self) -> bool:
        return self._reader is not None

    def warm(self) -> None:
        """Load the plate models now (server start) instead of on the first scan."""
        _ = self.reader

    # ---- scan -----------------------------------------------------------------------------
    def scan(self, s: Session, image_bytes: bytes, gate_code: str | None = None,
             dry_run: bool = False) -> PlateScanResult:
        if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
            raise ScanError(413, "file_too_large", "image is too large")
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ScanError(400, "not_an_image", "the upload is not a readable image")
        gate = None
        if gate_code:
            gate = s.scalar(select(Gate).where(Gate.code == gate_code))
            if gate is None or gate.kind != "plate":
                raise ScanError(404, "gate_not_found", f"no plate gate with code {gate_code!r}")
        h, w = image.shape[:2]
        if max(h, w) > MAX_SIDE:
            k = MAX_SIDE / max(h, w)
            image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

        reads = [r for r in self.reader.read(image) if r.text]
        reads.sort(key=lambda r: -_area(r))   # biggest plate = nearest vehicle
        main = reads[0] if reads else None
        today = date.today()
        d = decide(Reading(main.text, main.confidence, main.box.confidence) if main else None,
                   active_index(s, today), self.policy)
        now = utcnow()
        result = self._result(s, d, main, reads[1:], now, dry_run)
        if dry_run:
            return result

        dup = self._recent_duplicate(s, d, now)
        if dup is not None:
            result.event_id, result.duplicate, result.timestamp = dup.id, True, dup.occurred_at
            result.snapshot_url = f"/files/{dup.snapshot_path}" if dup.snapshot_path else None
            result.crop_url = f"/files/{dup.crop_path}" if dup.crop_path else None
            return result

        event_id = new_id()
        snap, crop = self._save_images(image, main, event_id, now)
        s.add(PlateEvent(
            id=event_id, occurred_at=now, gate_id=gate.id if gate else None, snapshot_path=snap, crop_path=crop,
            raw_text=main.text if main else None, normalised_text=d.normalised,
            read_confidence=main.confidence if main else None, det_confidence=main.box.confidence if main else None,
            country=d.country, country_rule_id=d.rule_id, outcome=d.outcome, reason_code=d.reason, matched_plate_id=d.matched_plate_id,
            match_cost=d.match_cost, candidates=d.candidates or None,
            detector_name="yolo-v9-t-640", reader_name=getattr(self.reader, "engine", "reader"),
            policy_version=d.policy_version, review_status="pending" if d.outcome == "REVIEW" else "none"))
        s.flush()
        result.event_id, result.snapshot_url = event_id, f"/files/{snap}"
        result.crop_url = f"/files/{crop}" if crop else None
        return result

    # ---- review ---------------------------------------------------------------------------
    def review(self, s: Session, event_id: str, action: str, plate_id: int | None,
               reviewer: str | None) -> PlateEvent:
        ev = s.get(PlateEvent, event_id)
        if ev is None:
            raise ScanError(404, "event_not_found", f"no event {event_id}")
        if ev.review_status != "pending":
            raise ScanError(409, "not_pending", "this event is not waiting for review")
        if action == "confirm":
            target = plate_id or ev.matched_plate_id
            if target is None or s.get(ApprovedPlate, target) is None:
                raise ScanError(422, "plate_required", "confirm needs the approved plate this vehicle is (plate_id)")
            ev.review_status, ev.matched_plate_id = "confirmed", target
        elif action == "reject":
            ev.review_status = "rejected"
        else:
            raise ScanError(422, "bad_action", "action must be 'confirm' or 'reject'")
        ev.reviewed_by, ev.reviewed_at = reviewer, utcnow()
        s.flush()
        return ev

    # ---- helpers --------------------------------------------------------------------------
    def _result(self, s: Session, d: PlateDecision, main: PlateRead | None, others: list[PlateRead],
                now: datetime, dry_run: bool) -> PlateScanResult:
        matched = None
        if d.matched_plate_id is not None:
            p = s.get(ApprovedPlate, d.matched_plate_id)
            if p is not None:
                matched = {"id": p.id, "plate": p.plate_raw, "owner_label": p.owner_label}
        cands = []
        for c in d.candidates:
            p = s.get(ApprovedPlate, c["plate_id"])
            cands.append({**c, "owner_label": p.owner_label if p else None})
        return PlateScanResult(
            None, d.outcome, d.reason, main.text if main else None, d.normalised, d.country,
            round(main.confidence, 3) if main else None,
            [{"position": i, "read": a, "fixed_to": b} for i, a, b in d.corrections if a != "" or b != ""],
            matched, cands,
            [{"text": o.text, "confidence": round(o.confidence, 3)} for o in others[:4]],
            timestamp=now, dry_run=dry_run)

    def _recent_duplicate(self, s: Session, d: PlateDecision, now: datetime) -> PlateEvent | None:
        if not d.normalised or self.debounce <= 0:
            return None
        return s.scalar(select(PlateEvent).where(
            PlateEvent.normalised_text == d.normalised, PlateEvent.outcome == d.outcome,
            PlateEvent.occurred_at >= now - timedelta(seconds=self.debounce))
            .order_by(PlateEvent.occurred_at.desc()))

    def _save_images(self, image: np.ndarray, main: PlateRead | None, event_id: str, when: datetime):
        base = Path("snapshots") / "plates" / f"{when:%Y}" / f"{when:%m}" / f"{when:%d}"
        (self.data_dir / base).mkdir(parents=True, exist_ok=True)
        shot, crop_rel = image.copy(), None
        if main is not None:
            b = main.box
            cv2.rectangle(shot, (b.x1, b.y1), (b.x2, b.y2), (0, 200, 255), max(2, image.shape[1] // 400))
            crop = image[max(0, b.y1):b.y2, max(0, b.x1):b.x2]
            if crop.size:
                crop_rel = (base / f"{event_id}_plate.jpg").as_posix()
                cv2.imwrite(str(self.data_dir / crop_rel), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        k = min(1.0, SNAPSHOT_SIDE / max(shot.shape[:2]))
        if k < 1.0:
            shot = cv2.resize(shot, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        rel = (base / f"{event_id}.jpg").as_posix()
        cv2.imwrite(str(self.data_dir / rel), shot, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return rel, crop_rel


def _area(r: PlateRead) -> int:
    return (r.box.x2 - r.box.x1) * (r.box.y2 - r.box.y1)
