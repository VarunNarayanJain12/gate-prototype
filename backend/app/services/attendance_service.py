"""Face scan service: match a photo, decide, log the event, and mark attendance."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.face.pipeline import FacePipeline
from app.db.models import AttendanceDay, FaceEvent, Gate, Worker, new_id, utcnow
from app.services.gallery import GalleryCache
from app.settings import FacePolicy


class ScanError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class ScanResult:
    event_id: str | None
    outcome: str
    worker: dict | None
    score: float | None
    second_score: float | None
    margin: float | None
    reason_code: str
    quality: dict
    candidates: list[dict] = field(default_factory=list)
    snapshot_url: str | None = None
    timestamp: datetime | None = None
    embedder: str | None = None
    dry_run: bool = False


class AttendanceService:
    def __init__(self, pipeline: FacePipeline, gallery: GalleryCache, policy: FacePolicy, data_dir: Path):
        self.pipeline, self.gallery, self.policy = pipeline, gallery, policy
        self.decision_policy = policy.decision_policy()
        self.data_dir = Path(data_dir)
        self.tz = ZoneInfo(policy.timezone)

    # ---- scan -----------------------------------------------------------------------------

    def scan(self, s: Session, image_bytes: bytes, gate_code: str | None = None,
             dry_run: bool = False) -> ScanResult:
        if len(image_bytes) > self.policy.scan.max_upload_mb * 1024 * 1024:
            raise ScanError(413, "file_too_large", "image is too large")
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ScanError(400, "not_an_image", "the upload is not a readable image")
        gate = None
        if gate_code:
            gate = s.scalar(select(Gate).where(Gate.code == gate_code))
            if gate is None:
                raise ScanError(404, "gate_not_found", f"no gate with code {gate_code}")

        res = self.pipeline.process(image)  # scan mode: primary embedder, fallback if it fails
        quality = dict(res.quality.metrics) if res.quality else {}
        quality["n_faces"] = res.n_faces
        if res.quality:
            quality["passed"] = res.quality.passed
            quality["reasons"] = res.quality.reasons

        candidates = []
        embedder = None
        if res.reason == "no_face":
            outcome, decision_fields, reason = "NO_FACE", (None, None, None, None), "NO_FACE"
        elif res.reason == "low_quality":
            outcome, decision_fields = "LOW_QUALITY", (None, None, None, None)
            reason = ",".join(res.quality.reasons)
        elif res.reason != "ok":
            raise ScanError(503, "embedding_failed", "no face model could process this image")
        else:
            emb = res.embedding
            embedder = (emb.model_name, emb.model_version)
            ranked = self.gallery.match(s, emb.model_name, emb.model_version, emb.vector)
            decision = self.decision_policy.decide(ranked, emb.model_name)
            outcome, reason = decision.outcome, decision.reason_code
            decision_fields = (decision.worker_id, decision.score, decision.second_score, decision.margin)
            names = {w.id: w for w in s.scalars(select(Worker).where(Worker.id.in_([c.worker_id for c in ranked])))}
            candidates = [{"worker_id": c.worker_id, "name": names[c.worker_id].full_name,
                           "employee_code": names[c.worker_id].employee_code,
                           "score": round(c.score, 4)} for c in ranked[:3]]

        worker_id, score, second, margin = decision_fields
        now = utcnow()
        worker_out = None
        if outcome == "PASS" and worker_id is not None:
            w = s.get(Worker, worker_id)
            worker_out = {"id": w.id, "name": w.full_name, "employee_code": w.employee_code}
        elif outcome == "REVIEW" and worker_id is not None:
            w = s.get(Worker, worker_id)  # the likely worker, to be confirmed by a person
            worker_out = {"id": w.id, "name": w.full_name, "employee_code": w.employee_code,
                          "unconfirmed": True}

        result = ScanResult(None, outcome, worker_out, score, second, margin, reason, quality,
                            candidates, None, now, embedder[0] if embedder else None, dry_run)
        if dry_run:
            return result

        event_id = new_id()
        snapshot_rel = self._save_snapshot(image, event_id, now)
        s.add(FaceEvent(
            id=event_id, occurred_at=now, gate_id=gate.id if gate else None, snapshot_path=snapshot_rel,
            outcome=outcome, worker_id=worker_id if outcome in ("PASS", "REVIEW") else None,
            score=score, second_score=second, margin=margin, reason_code=reason,
            candidates=candidates, quality=quality, policy_version=self.policy.version_label,
            embedder_name=embedder[0] if embedder else None,
            embedder_version=embedder[1] if embedder else None,
            review_status="pending" if outcome == "REVIEW" else "none",
        ))
        s.flush()
        if outcome == "PASS" and worker_id is not None:
            self._mark_present(s, worker_id, now, event_id)
        result.event_id = event_id
        result.snapshot_url = f"/files/{snapshot_rel}"
        return result

    # ---- review ---------------------------------------------------------------------------

    def review(self, s: Session, event_id: str, action: str, worker_id: int | None,
               reviewer: str | None) -> FaceEvent:
        ev = s.get(FaceEvent, event_id)
        if ev is None:
            raise ScanError(404, "event_not_found", f"no event {event_id}")
        if ev.review_status != "pending":
            raise ScanError(409, "not_pending", "this event is not waiting for review")
        if action == "confirm":
            target = worker_id or ev.worker_id
            if target is None or s.get(Worker, target) is None:
                raise ScanError(422, "worker_required", "confirm needs a valid worker_id")
            ev.review_status, ev.reviewed_worker_id = "confirmed", target
            self._mark_present(s, target, ev.occurred_at, ev.id)
        elif action == "reject":
            ev.review_status = "rejected"
        else:
            raise ScanError(422, "bad_action", "action must be 'confirm' or 'reject'")
        ev.reviewed_by, ev.reviewed_at = reviewer, utcnow()
        s.flush()
        return ev

    # ---- helpers --------------------------------------------------------------------------

    def _mark_present(self, s: Session, worker_id: int, when: datetime, event_id: str) -> None:
        aware = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
        day = aware.astimezone(self.tz).date()
        row = s.scalar(select(AttendanceDay).where(AttendanceDay.worker_id == worker_id,
                                                   AttendanceDay.work_date == day))
        if row is None:
            s.add(AttendanceDay(worker_id=worker_id, work_date=day, first_in=aware, last_seen=aware,
                                first_event_id=event_id))
        else:
            first = row.first_in if row.first_in.tzinfo else row.first_in.replace(tzinfo=timezone.utc)
            if aware < first:
                row.first_in, row.first_event_id = aware, event_id
            last = row.last_seen if row.last_seen.tzinfo else row.last_seen.replace(tzinfo=timezone.utc)
            if aware > last:
                row.last_seen = aware

    def _save_snapshot(self, image: np.ndarray, event_id: str, when: datetime) -> str:
        side = self.policy.scan.snapshot_max_side
        h, w = image.shape[:2]
        scale = min(1.0, side / max(h, w))
        if scale < 1.0:
            image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        rel = Path("snapshots") / f"{when:%Y}" / f"{when:%m}" / f"{when:%d}" / f"{event_id}.jpg"
        path = self.data_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return rel.as_posix()
