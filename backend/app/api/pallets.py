"""Pallet counting from video. Only added to the app when PALLETS_ENABLED is on: each count uses paid AI credits
and sends photos to an AI provider, and this prototype has no login."""
from __future__ import annotations

from fastapi import APIRouter, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.core.pallet.counter import PalletConfig
from app.services.pallet_service import PalletService

router = APIRouter(prefix="/api/v1/pallets", tags=["pallets"])


class ConfirmIn(BaseModel):
    count: int | None = Field(ge=0, le=100_000)


def _svc(request: Request) -> PalletService:
    return request.app.state.pallet_service


@router.get("/videos")
def list_videos(request: Request):
    cfg = PalletConfig()
    return {"videos": _svc(request).overview(), "model": cfg.pallet_model, "backup": cfg.backups[0] if cfg.backups else None,
            "key_ready": bool(cfg.key)}


@router.post("/videos", status_code=201)
def upload_video(request: Request, file: UploadFile):
    return {"id": _svc(request).save_upload(file.filename or "", file.file)}


@router.get("/videos/{vid}/results")
def results(request: Request, vid: str):
    return _svc(request).records(vid)


@router.post("/videos/{vid}/count")
def count(request: Request, vid: str):
    return _svc(request).count(vid)


@router.put("/videos/{vid}/confirmed")
def confirm(request: Request, vid: str, body: ConfirmIn):
    _svc(request).confirm(vid, body.count)
    return {"confirmed": body.count}


@router.get("/videos/{vid}/file")
def video_file(request: Request, vid: str):
    p = _svc(request).video(vid)
    return FileResponse(p, media_type="video/quicktime" if p.suffix.lower() == ".mov" else None)


@router.get("/videos/{vid}/photos/{n}")
def photo_file(request: Request, vid: str, n: int):
    return FileResponse(_svc(request).photo(vid, n))


@router.get("/compare")
def compare(request: Request):
    return _svc(request).comparison()
