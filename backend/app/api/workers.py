"""Workers and enrollment endpoints."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.repositories import faces as faces_repo
from app.db.repositories import workers as workers_repo
from app.deps import get_enrollment_service, get_session
from app.schemas.workers import (
    EnrollmentOut,
    PhotoOut,
    PhotoResultOut,
    WorkerCreate,
    WorkerList,
    WorkerOut,
    WorkerUpdate,
)
from app.services import record_service
from app.services.enrollment_service import EnrollmentResult, EnrollmentService

router = APIRouter(prefix="/api/v1/workers", tags=["workers"])


def _out(w, photo_count: int = 0, accepted_count: int = 0) -> WorkerOut:
    return WorkerOut(id=w.id, employee_code=w.employee_code, full_name=w.full_name,
                     department=w.department, status=w.status,
                     photo_count=photo_count, accepted_count=accepted_count)


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error": {"code": code, "message": message}})


def _get_or_404(s: Session, worker_id: int):
    w = workers_repo.get(s, worker_id)
    if w is None:
        raise _error(404, "worker_not_found", f"no worker with id {worker_id}")
    return w


@router.post("", response_model=WorkerOut, status_code=201)
def create_worker(body: WorkerCreate, s: Session = Depends(get_session)):
    if workers_repo.get_by_code(s, body.employee_code):
        raise _error(409, "employee_code_exists", f"employee code {body.employee_code} is taken")
    try:
        w = workers_repo.create(s, body.employee_code, body.full_name, body.department)
    except IntegrityError:
        raise _error(409, "employee_code_exists", f"employee code {body.employee_code} is taken")
    return _out(w)


@router.get("", response_model=WorkerList)
def list_workers(query: str | None = None, status: str | None = None,
                 page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=200),
                 s: Session = Depends(get_session)):
    rows, total = workers_repo.list_workers(s, query, status, page, size)
    return WorkerList(items=[_out(w, n, a) for w, n, a in rows], total=total)


def _enrolled(worker_id: int, result: EnrollmentResult) -> EnrollmentOut:
    return EnrollmentOut(worker_id=worker_id, results=[PhotoResultOut(**vars(r)) for r in result.results],
                         warnings=result.warnings)


@router.post("/enroll", response_model=EnrollmentOut)
async def enroll(employee_code: str = Form(min_length=1, max_length=50), full_name: str = Form(min_length=1, max_length=200),
                 files: list[UploadFile] = File(...), different_person: bool = Form(False),
                 s: Session = Depends(get_session), service: EnrollmentService = Depends(get_enrollment_service)):
    """New worker and photos in one step. If the face is already enrolled the answer is 409 `same_person` and
    nothing is saved. A code that exists already gets the photos added."""
    payload = [(f.filename or "upload", await f.read()) for f in files]
    w = workers_repo.get_by_code(s, employee_code) or workers_repo.create(s, employee_code, full_name, None)
    return _enrolled(w.id, service.add_photos(s, w.id, payload, None, different_person))


@router.get("/duplicates")
def duplicates(s: Session = Depends(get_session), service: EnrollmentService = Depends(get_enrollment_service)):
    """Pairs of workers that look like the same person."""
    if not service.pipeline.embedders:
        return {"items": []}
    return {"items": record_service.possible_duplicates(s, service.pipeline.embedders[0].name,
                                                        service.policy.enrollment.duplicate_identity_threshold)}


class MergeIn(BaseModel):
    from_worker_id: int


@router.post("/{worker_id}/merge", response_model=WorkerOut)
def merge_worker(worker_id: int, body: MergeIn, s: Session = Depends(get_session)):
    """Move everything of `from_worker_id` to this worker and remove the other record. Cannot be undone."""
    if worker_id == body.from_worker_id:
        raise _error(422, "same_worker", "Choose two different workers.")
    record_service.merge(s, _get_or_404(s, worker_id), _get_or_404(s, body.from_worker_id))
    w = _get_or_404(s, worker_id)
    return _out(w, len(w.photos), faces_repo.accepted_count(s, w.id))


@router.get("/{worker_id}", response_model=WorkerOut)
def get_worker(worker_id: int, s: Session = Depends(get_session)):
    w = _get_or_404(s, worker_id)
    return _out(w, len(w.photos), faces_repo.accepted_count(s, w.id))


@router.patch("/{worker_id}", response_model=WorkerOut)
def update_worker(worker_id: int, body: WorkerUpdate, s: Session = Depends(get_session)):
    w = _get_or_404(s, worker_id)
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(w, key, value)
    s.flush()
    return _out(w, len(w.photos), faces_repo.accepted_count(s, w.id))


@router.delete("/{worker_id}", response_model=WorkerOut)
def delete_worker(worker_id: int, permanent: bool = False, s: Session = Depends(get_session),
                  service: EnrollmentService = Depends(get_enrollment_service)):
    """Marks the worker inactive and keeps their history. permanent=true removes the worker, photos, scans
    and attendance for good."""
    w = _get_or_404(s, worker_id)
    if permanent:
        out = _out(w)
        record_service.delete_worker(s, w, service.storage)
        return out
    w.status = "inactive"
    s.flush()
    return _out(w, len(w.photos), faces_repo.accepted_count(s, w.id))


@router.get("/{worker_id}/photos", response_model=list[PhotoOut])
def list_photos(worker_id: int, s: Session = Depends(get_session)):
    _get_or_404(s, worker_id)
    return [PhotoOut(id=p.id, status=p.status, reject_reason=p.reject_reason, tags=p.tags,
                     quality=p.quality_json, url=f"/files/{p.file_path}" if p.file_path else None)
            for p in faces_repo.photos_for_worker(s, worker_id)]


@router.post("/{worker_id}/photos", response_model=EnrollmentOut)
async def upload_photos(worker_id: int, files: list[UploadFile] = File(...),
                        tags: str | None = Form(default=None), different_person: bool = Form(False),
                        s: Session = Depends(get_session),
                        service: EnrollmentService = Depends(get_enrollment_service)):
    """Upload several photos. `tags` is an optional JSON object (angle, ppe, lighting)
    applied to every file in this request."""
    _get_or_404(s, worker_id)
    parsed = None
    if tags:
        try:
            parsed = json.loads(tags)
        except json.JSONDecodeError:
            raise _error(422, "bad_tags", "tags must be a JSON object")
        if not isinstance(parsed, dict):
            raise _error(422, "bad_tags", "tags must be a JSON object")
    payload = [(f.filename or "upload", await f.read()) for f in files]
    return _enrolled(worker_id, service.add_photos(s, worker_id, payload, parsed, different_person))


@router.delete("/{worker_id}/photos/{photo_id}", status_code=204)
def delete_photo(worker_id: int, photo_id: int, s: Session = Depends(get_session),
                 service: EnrollmentService = Depends(get_enrollment_service)):
    _get_or_404(s, worker_id)
    photo = next((p for p in faces_repo.photos_for_worker(s, worker_id) if p.id == photo_id), None)
    if photo is None:
        raise _error(404, "photo_not_found", f"no photo {photo_id} for worker {worker_id}")
    if photo.file_path:
        service.storage.delete(photo.file_path)
    s.delete(photo)
