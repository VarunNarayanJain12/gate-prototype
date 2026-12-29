"""Pallet counting from video. Only added to the app when PALLETS_ENABLED is on: each count uses paid AI credits
and sends photos to an AI provider, and this prototype has no login."""
from __future__ import annotations

from fastapi import APIRouter, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.core.pallet.counter import PalletConfig
from app.services.pallet_service import PalletError, PalletService

router = APIRouter(prefix="/api/v1/pallets", tags=["pallets"])


class ConfirmIn(BaseModel):
    count: int | None = Field(ge=0, le=100_000)


VIEWER_FIELDS = ("video_id", "analysed_at", "seconds", "frames", "checks", "result")


def _visible(record: dict) -> dict:
    """What a viewer may see: the answer, without the model, provider, cost or usage."""
    return record if PalletConfig().pallets_show_models else {k: record[k] for k in VIEWER_FIELDS if k in record}


def _svc(request: Request) -> PalletService:
    return request.app.state.pallet_service


@router.get("/videos")
def list_videos(request: Request):
    cfg = PalletConfig()
    out = {"videos": _svc(request).overview(), "key_ready": bool(cfg.key), "show_models": cfg.pallets_show_models}
    if cfg.pallets_show_models:
        out |= {"model": cfg.pallet_model, "backup": cfg.backups[0] if cfg.backups else None}
    return out


@router.post("/videos", status_code=201)
def upload_video(request: Request, file: UploadFile):
    return {"id": _svc(request).save_upload(file.filename or "", file.file)}


@router.delete("/videos/{vid}", status_code=204)
def delete_video(request: Request, vid: str):
    _svc(request).delete(vid)


@router.get("/videos/{vid}/results")
def results(request: Request, vid: str):
    records = _svc(request).records(vid)
    return records if PalletConfig().pallets_show_models else [_visible(r) for r in records[:1]]


@router.post("/videos/{vid}/count")
def count(request: Request, vid: str):
    return _visible(_svc(request).count(vid))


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
    if not PalletConfig().pallets_show_models:
        raise PalletError(404, "not_found", "Not found")
    return _svc(request).comparison()
