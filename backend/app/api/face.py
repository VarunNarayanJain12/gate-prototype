"""Face scan, event history, review queue and attendance endpoints."""
from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import AttendanceDay, FaceEvent, Worker
from app.deps import get_session
from app.schemas.face import AttendanceOut, AttendanceRow, EventList, EventOut, ReviewIn, ScanOut
from app.services import record_service
from app.services.attendance_service import AttendanceService, ScanError
from app.services.storage import Storage

router = APIRouter(prefix="/api/v1", tags=["face"])


def _service(request: Request) -> AttendanceService:
    return request.app.state.attendance_service


def _raise(e: ScanError):
    raise HTTPException(e.status, detail={"error": {"code": e.code, "message": e.message}})


@router.post("/face/scan", response_model=ScanOut)
async def scan_face(request: Request, image: UploadFile = File(...), gate_code: str | None = Form(None),
                    dry_run: bool = Form(False), s: Session = Depends(get_session)):
    """Scan one photo. With dry_run=true nothing is logged or marked present."""
    try:
        r = _service(request).scan(s, await image.read(), gate_code, dry_run)
    except ScanError as e:
        _raise(e)
    return ScanOut(**vars(r))


def _event_out(ev: FaceEvent, name: str | None) -> EventOut:
    return EventOut(
        id=ev.id, occurred_at=ev.occurred_at, outcome=ev.outcome, worker_id=ev.worker_id,
        worker_name=name, score=ev.score, second_score=ev.second_score, margin=ev.margin,
        reason_code=ev.reason_code, candidates=ev.candidates, quality=ev.quality,
        snapshot_url=f"/files/{ev.snapshot_path}" if ev.snapshot_path else None,
        review_status=ev.review_status, reviewed_worker_id=ev.reviewed_worker_id,
        reviewed_by=ev.reviewed_by, embedder_name=ev.embedder_name, policy_version=ev.policy_version)


@router.get("/face/events", response_model=EventList)
def list_events(outcome: str | None = None, review_status: str | None = None, worker_id: int | None = None,
                since: datetime | None = None, until: datetime | None = None,
                page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=200),
                s: Session = Depends(get_session)):
    stmt = select(FaceEvent)
    if outcome:
        stmt = stmt.where(FaceEvent.outcome == outcome)
    if review_status:
        stmt = stmt.where(FaceEvent.review_status == review_status)
    if worker_id:
        stmt = stmt.where(FaceEvent.worker_id == worker_id)
    if since:
        stmt = stmt.where(FaceEvent.occurred_at >= since)
    if until:
        stmt = stmt.where(FaceEvent.occurred_at <= until)
    total = s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    events = s.scalars(stmt.order_by(FaceEvent.occurred_at.desc()).offset((page - 1) * size).limit(size)).all()
    names = {w.id: w.full_name for w in s.scalars(
        select(Worker).where(Worker.id.in_({e.worker_id for e in events if e.worker_id})))}
    return EventList(items=[_event_out(e, names.get(e.worker_id)) for e in events], total=total)


@router.get("/face/events/{event_id}", response_model=EventOut)
def get_event(event_id: str, s: Session = Depends(get_session)):
    ev = s.get(FaceEvent, event_id)
    if ev is None:
        raise HTTPException(404, detail={"error": {"code": "event_not_found", "message": event_id}})
    w = s.get(Worker, ev.worker_id) if ev.worker_id else None
    return _event_out(ev, w.full_name if w else None)


@router.delete("/face/events/{event_id}", status_code=204)
def delete_event(request: Request, event_id: str, s: Session = Depends(get_session)):
    """Removes the scan and its photo, and works that day's attendance out again without it."""
    ev = s.get(FaceEvent, event_id)
    if ev is None:
        raise HTTPException(404, detail={"error": {"code": "event_not_found", "message": event_id}})
    record_service.delete_face_event(s, ev, Storage(_service(request).data_dir), _service(request).tz)


@router.delete("/attendance/{worker_id}/{day}", status_code=204)
def delete_attendance(worker_id: int, day: date, s: Session = Depends(get_session)):
    """Takes the worker off that day's list. The scans stay; a new scan that day marks them present again."""
    if not record_service.delete_attendance(s, worker_id, day):
        raise HTTPException(404, detail={"error": {"code": "attendance_not_found", "message": "Not on this day's list."}})


@router.post("/face/events/{event_id}/review", response_model=EventOut)
def review_event(request: Request, event_id: str, body: ReviewIn, s: Session = Depends(get_session)):
    try:
        ev = _service(request).review(s, event_id, body.action, body.worker_id, body.reviewer)
    except ScanError as e:
        _raise(e)
    w = s.get(Worker, ev.reviewed_worker_id or ev.worker_id) if (ev.reviewed_worker_id or ev.worker_id) else None
    return _event_out(ev, w.full_name if w else None)


@router.get("/attendance", response_model=AttendanceOut)
def attendance(request: Request, day: date | None = Query(None, alias="date"),
               s: Session = Depends(get_session)):
    """Who was marked present on a day (local time of the configured timezone)."""
    if day is None:
        day = datetime.now(_service(request).tz).date()
    rows = s.execute(
        select(AttendanceDay, Worker).join(Worker, Worker.id == AttendanceDay.worker_id)
        .where(AttendanceDay.work_date == day).order_by(AttendanceDay.first_in)
    ).all()
    items = [AttendanceRow(worker_id=w.id, employee_code=w.employee_code, full_name=w.full_name,
                           work_date=a.work_date, first_in=a.first_in, last_seen=a.last_seen)
             for a, w in rows]
    return AttendanceOut(date=day, items=items, total=len(items))
