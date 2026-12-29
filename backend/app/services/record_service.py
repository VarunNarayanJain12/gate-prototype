"""Cleaning up records: possible duplicate workers, merging two into one, and deleting entries for good.
Each delete or merge leaves one line in the server log (ids only)."""
from __future__ import annotations

import logging
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
from sqlalchemy import delete, or_, select, update
from sqlalchemy.orm import Session

from app.db.models import AttendanceDay, FaceEmbedding, FaceEvent, FacePhoto, PlateEvent, Worker, utcnow
from app.services.storage import Storage

log = logging.getLogger("uvicorn.error")


def _utc(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def possible_duplicates(s: Session, model_name: str, threshold: float) -> list[dict]:
    """Pairs of workers whose photos look like the same person, unless somebody confirmed they are different."""
    rows = s.execute(select(FaceEmbedding.worker_id, FaceEmbedding.model_version, FaceEmbedding.vector)
                     .where(FaceEmbedding.model_name == model_name, FaceEmbedding.is_active.is_(True))).all()
    different = set()
    for wid, tags in s.execute(select(FacePhoto.worker_id, FacePhoto.tags).where(FacePhoto.tags.is_not(None))):
        for other in (tags or {}).get("confirmed_different_from", []):
            different.add(frozenset((wid, other)))
    pairs = []
    for version in {r.model_version for r in rows}:
        part = [r for r in rows if r.model_version == version]
        ids, vectors = np.array([r.worker_id for r in part]), np.stack([np.frombuffer(r.vector, dtype="<f4") for r in part])
        workers = sorted(set(ids.tolist()))
        for i, a in enumerate(workers):
            scores = vectors[ids == a] @ vectors.T   # photos of a x every photo
            for b in workers[i + 1:]:
                best = scores[:, ids == b].max(axis=1)   # how well each photo of a matches b
                if (best >= threshold).sum() >= min(2, len(best)) and frozenset((a, b)) not in different:
                    pairs.append((float(best.max()), a, b))
    names = {w.id: w for w in s.scalars(select(Worker))}
    return [{"similarity": round(score, 2), "workers": [
        {"id": w, "employee_code": names[w].employee_code, "full_name": names[w].full_name} for w in (a, b)]}
        for score, a, b in sorted(pairs, reverse=True)]


def merge(s: Session, keep: Worker, gone: Worker) -> None:
    """Everything of `gone` (photos, scans, attendance) becomes `keep`'s, then `gone` is removed."""
    keep_id, gone_id = keep.id, gone.id
    days = {a.work_date: a for a in s.scalars(select(AttendanceDay).where(AttendanceDay.worker_id == keep_id))}
    for a in s.scalars(select(AttendanceDay).where(AttendanceDay.worker_id == gone_id)).all():
        mine = days.get(a.work_date)
        if mine is None:
            a.worker_id = keep_id
            continue
        if _utc(a.first_in) < _utc(mine.first_in):
            mine.first_in, mine.first_event_id = a.first_in, a.first_event_id
        if _utc(a.last_seen) > _utc(mine.last_seen):
            mine.last_seen = a.last_seen
        s.delete(a)
    s.flush()
    for column in (FacePhoto.worker_id, FaceEmbedding.worker_id, FaceEvent.worker_id, FaceEvent.reviewed_worker_id):
        s.execute(update(column.class_).where(column == gone_id).values({column.key: keep_id})
                  .execution_options(synchronize_session=False))
    if gone.status == "active":
        keep.status = "active"
    keep.updated_at = utcnow()   # tells the face matcher to reload
    s.flush()
    s.execute(delete(Worker).where(Worker.id == gone_id).execution_options(synchronize_session=False))
    s.expire_all()
    log.info("records: worker %s merged into %s", gone_id, keep_id)


def _refresh_day(s: Session, worker_id: int, when: datetime, tz: ZoneInfo, without: str) -> None:
    """Work out the day's first in and last seen again, leaving out one scan. No scan left: no longer present."""
    day = _utc(when).astimezone(tz).date()
    row = s.scalar(select(AttendanceDay).where(AttendanceDay.worker_id == worker_id, AttendanceDay.work_date == day))
    if row is None:
        return
    start = datetime.combine(day, time(), tz).astimezone(timezone.utc)
    counted = s.scalars(select(FaceEvent).where(
        FaceEvent.id != without, FaceEvent.occurred_at >= start, FaceEvent.occurred_at < start + timedelta(days=1),
        or_((FaceEvent.outcome == "PASS") & (FaceEvent.worker_id == worker_id),
            (FaceEvent.review_status == "confirmed") & (FaceEvent.reviewed_worker_id == worker_id)))
        .order_by(FaceEvent.occurred_at)).all()
    if counted:
        row.first_in, row.first_event_id, row.last_seen = counted[0].occurred_at, counted[0].id, counted[-1].occurred_at
    else:
        s.delete(row)
    s.flush()


def delete_face_event(s: Session, ev: FaceEvent, storage: Storage, tz: ZoneInfo) -> None:
    present = ev.reviewed_worker_id if ev.review_status == "confirmed" else ev.worker_id if ev.outcome == "PASS" else None
    if present is not None:
        _refresh_day(s, present, ev.occurred_at, tz, without=ev.id)
    # a row may still point here if the day was changed by hand
    s.execute(update(AttendanceDay).where(AttendanceDay.first_event_id == ev.id).values(first_event_id=None))
    event_id, path = ev.id, ev.snapshot_path
    s.delete(ev)
    s.flush()
    if path:
        storage.delete(path)
    log.info("records: face event %s deleted", event_id)


def delete_attendance(s: Session, worker_id: int, day: date) -> bool:
    row = s.scalar(select(AttendanceDay).where(AttendanceDay.worker_id == worker_id, AttendanceDay.work_date == day))
    if row is None:
        return False
    s.delete(row)
    s.flush()
    log.info("records: attendance of worker %s on %s deleted", worker_id, day)
    return True


def delete_worker(s: Session, w: Worker, storage: Storage) -> None:
    """The worker, their photos, attendance and scans, and the image files."""
    wid = w.id
    mine = or_(FaceEvent.worker_id == wid, FaceEvent.reviewed_worker_id == wid)
    files = [*s.scalars(select(FacePhoto.file_path).where(FacePhoto.worker_id == wid)),
             *s.scalars(select(FaceEvent.snapshot_path).where(mine))]
    events = select(FaceEvent.id).where(mine)
    s.execute(delete(AttendanceDay).where(AttendanceDay.worker_id == wid).execution_options(synchronize_session=False))
    s.execute(update(AttendanceDay).where(AttendanceDay.first_event_id.in_(events)).values(first_event_id=None)
              .execution_options(synchronize_session=False))
    s.execute(delete(FaceEvent).where(mine).execution_options(synchronize_session=False))
    s.delete(w)   # photos and fingerprints go with it
    s.flush()
    for path in files:
        if path:
            storage.delete(path)
    log.info("records: worker %s deleted", wid)


def delete_plate_event(s: Session, ev: PlateEvent, storage: Storage) -> None:
    event_id, paths = ev.id, (ev.snapshot_path, ev.crop_path)
    s.delete(ev)
    s.flush()
    for path in paths:
        if path:
            storage.delete(path)
    log.info("records: plate event %s deleted", event_id)
