"""Approved plate list and plate-rule checks."""
from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.plate.policy import Reading, decide
from app.core.plate.rules import classify
from app.db.models import ApprovedPlate, PlateEvent
from app.deps import get_session
from app.schemas.plates import (AddResult, AddRowResult, CheckIn, PlateBulkIn, PlateEventList, PlateEventOut, PlateList,
                                PlateOut, PlateReviewIn, PlateScanOut, PlateUpdate)
from app.services import plate_list_service as svc
from app.services import record_service
from app.services.attendance_service import ScanError
from app.services.plate_scan_service import PlateScanService
from app.services.storage import Storage

router = APIRouter(prefix="/api/v1/plates", tags=["plates"])


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": {"code": code, "message": message}})


def _out(p, day: date) -> PlateOut:
    return PlateOut(id=p.id, plate=p.plate_raw, plate_norm=p.plate_norm, country=classify(p.plate_norm).country,
                    owner_label=p.owner_label, vehicle_note=p.vehicle_note, valid_from=p.valid_from, valid_to=p.valid_to,
                    is_active=p.is_active, active_today=svc.is_active_on(p, day))


@router.get("/approved", response_model=PlateList)
def list_approved(query: str | None = None, active_only: bool = True, page: int = Query(1, ge=1),
                  size: int = Query(100, ge=1, le=500), s: Session = Depends(get_session)):
    today = date.today()
    rows, total = svc.list_plates(s, query, active_only, today, page, size)
    return PlateList(items=[_out(p, today) for p in rows], total=total)


@router.post("/approved", response_model=AddResult, status_code=201)
def add_approved(body: PlateBulkIn, s: Session = Depends(get_session)):
    res = svc.add_plates(s, [p.model_dump() for p in body.plates], actor="ui")
    return AddResult(results=[AddRowResult(**r) for r in res],
                     added=sum(r["status"] in ("added", "reactivated") for r in res),
                     skipped=sum(r["status"] in ("already_approved", "invalid") for r in res))


@router.patch("/approved/{plate_id}", response_model=PlateOut)
def update_approved(plate_id: int, body: PlateUpdate, s: Session = Depends(get_session)):
    p = svc.update_plate(s, plate_id, body.model_dump(exclude_unset=True), actor="ui")
    if p is None:
        raise _error(404, "plate_not_found", f"no approved plate with id {plate_id}")
    return _out(p, date.today())


@router.delete("/approved/{plate_id}", response_model=PlateOut)
def deactivate_approved(plate_id: int, s: Session = Depends(get_session)):
    """Takes the plate off the list. Its history stays; adding it again brings it back."""
    p = svc.deactivate(s, plate_id, actor="ui")
    if p is None:
        raise _error(404, "plate_not_found", f"no approved plate with id {plate_id}")
    return _out(p, date.today())


@router.post("/check")
def check_text(body: CheckIn, s: Session = Depends(get_session)):
    """What the system would decide for this plate text, as if the reader had read it with this confidence."""
    d = decide(Reading(body.text, body.confidence), svc.active_index(s, date.today()))
    out = asdict(d)
    out["corrections"] = [{"position": i, "read": a, "fixed_to": b} for i, a, b in d.corrections]
    return out


# ---- scan, events, review ----------------------------------------------------------------------

def _scanner(request: Request) -> PlateScanService:
    return request.app.state.plate_scan_service


def _raise(e: ScanError):
    raise HTTPException(e.status, detail={"error": {"code": e.code, "message": e.message}})


@router.post("/scan", response_model=PlateScanOut)
async def scan_plate(request: Request, image: UploadFile = File(...), gate_code: str | None = Form(None),
                     dry_run: bool = Form(False), s: Session = Depends(get_session)):
    """Read the plate in one photo and decide. With dry_run=true nothing is logged."""
    data = await image.read()
    try:
        r = _scanner(request).scan(s, data, gate_code, dry_run)
    except ScanError as e:
        _raise(e)
    return PlateScanOut(**vars(r))


def _event_out(ev: PlateEvent, plate: ApprovedPlate | None) -> PlateEventOut:
    return PlateEventOut(
        id=ev.id, occurred_at=ev.occurred_at, outcome=ev.outcome, country=ev.country, reason_code=ev.reason_code, raw_text=ev.raw_text,
        normalised_text=ev.normalised_text, read_confidence=ev.read_confidence, matched_plate_id=ev.matched_plate_id,
        matched_plate=plate.plate_raw if plate else None, owner_label=plate.owner_label if plate else None,
        candidates=ev.candidates, snapshot_url=f"/files/{ev.snapshot_path}" if ev.snapshot_path else None,
        crop_url=f"/files/{ev.crop_path}" if ev.crop_path else None, review_status=ev.review_status,
        reviewed_by=ev.reviewed_by, policy_version=ev.policy_version)


@router.get("/events", response_model=PlateEventList)
def list_events(outcome: str | None = None, review_status: str | None = None, country: str | None = None,
                since: datetime | None = None, until: datetime | None = None,
                page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=200), s: Session = Depends(get_session)):
    stmt = select(PlateEvent)
    for col, val in ((PlateEvent.outcome, outcome), (PlateEvent.review_status, review_status),
                     (PlateEvent.country, country)):
        if val:
            stmt = stmt.where(col == val)
    if since:
        stmt = stmt.where(PlateEvent.occurred_at >= since)
    if until:
        stmt = stmt.where(PlateEvent.occurred_at <= until)
    total = s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    evs = s.scalars(stmt.order_by(PlateEvent.occurred_at.desc()).offset((page - 1) * size).limit(size)).all()
    plates = {p.id: p for p in s.scalars(select(ApprovedPlate).where(
        ApprovedPlate.id.in_({e.matched_plate_id for e in evs if e.matched_plate_id})))}
    return PlateEventList(items=[_event_out(e, plates.get(e.matched_plate_id)) for e in evs], total=total)


@router.get("/events/{event_id}", response_model=PlateEventOut)
def get_event(event_id: str, s: Session = Depends(get_session)):
    ev = s.get(PlateEvent, event_id)
    if ev is None:
        raise _error(404, "event_not_found", event_id)
    return _event_out(ev, s.get(ApprovedPlate, ev.matched_plate_id) if ev.matched_plate_id else None)


@router.delete("/events/{event_id}", status_code=204)
def delete_event(request: Request, event_id: str, s: Session = Depends(get_session)):
    """Removes the scan and its photos."""
    ev = s.get(PlateEvent, event_id)
    if ev is None:
        raise _error(404, "event_not_found", event_id)
    record_service.delete_plate_event(s, ev, Storage(_scanner(request).data_dir))


@router.post("/events/{event_id}/review", response_model=PlateEventOut)
def review_event(request: Request, event_id: str, body: PlateReviewIn, s: Session = Depends(get_session)):
    try:
        ev = _scanner(request).review(s, event_id, body.action, body.plate_id, body.reviewer)
    except ScanError as e:
        _raise(e)
    return _event_out(ev, s.get(ApprovedPlate, ev.matched_plate_id) if ev.matched_plate_id else None)
