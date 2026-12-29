"""Request and response shapes for the plate API."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from app.schemas.common import UtcTime


class PlateIn(BaseModel):
    plate: str = Field(min_length=1, max_length=30)
    owner_label: str | None = Field(default=None, max_length=200)
    vehicle_note: str | None = Field(default=None, max_length=200)
    valid_from: date | None = None
    valid_to: date | None = None


class PlateBulkIn(BaseModel):
    plates: list[PlateIn] = Field(min_length=1, max_length=500)


class PlateUpdate(BaseModel):
    owner_label: str | None = None
    vehicle_note: str | None = None
    valid_from: date | None = None
    valid_to: date | None = None


class PlateOut(BaseModel):
    id: int
    plate: str
    plate_norm: str
    country: str
    owner_label: str | None
    vehicle_note: str | None
    valid_from: date | None
    valid_to: date | None
    is_active: bool
    active_today: bool


class PlateList(BaseModel):
    items: list[PlateOut]
    total: int


class AddRowResult(BaseModel):
    plate: str
    status: str            # added | reactivated | already_approved | invalid
    reason: str | None = None
    id: int | None = None
    country: str | None = None


class AddResult(BaseModel):
    results: list[AddRowResult]
    added: int
    skipped: int


class CheckIn(BaseModel):
    text: str = Field(min_length=1, max_length=40)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class PlateScanOut(BaseModel):
    event_id: str | None
    outcome: str
    reason: str
    plate: str | None
    normalised: str | None
    country: str
    read_confidence: float | None
    corrections: list[dict]
    matched: dict | None
    candidates: list[dict]
    other_plates: list[dict]
    snapshot_url: str | None
    crop_url: str | None
    timestamp: UtcTime | None
    duplicate: bool
    dry_run: bool


class PlateEventOut(BaseModel):
    id: str
    occurred_at: UtcTime
    outcome: str
    country: str
    reason_code: str | None
    raw_text: str | None
    normalised_text: str | None
    read_confidence: float | None
    matched_plate_id: int | None
    matched_plate: str | None
    owner_label: str | None
    candidates: list | None
    snapshot_url: str | None
    crop_url: str | None
    review_status: str
    reviewed_by: str | None
    policy_version: str | None


class PlateEventList(BaseModel):
    items: list[PlateEventOut]
    total: int


class PlateReviewIn(BaseModel):
    action: str  # confirm | reject
    plate_id: int | None = None
    reviewer: str | None = None
