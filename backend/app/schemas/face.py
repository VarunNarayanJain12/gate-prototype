"""Request and response shapes for the face scan, events and attendance API."""
from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel


class CandidateOut(BaseModel):
    worker_id: int
    name: str
    employee_code: str
    score: float


class ScanOut(BaseModel):
    event_id: str | None
    outcome: str
    worker: dict | None
    score: float | None
    second_score: float | None
    margin: float | None
    reason_code: str
    quality: dict
    candidates: list[dict]
    snapshot_url: str | None
    timestamp: datetime | None
    embedder: str | None
    dry_run: bool


class EventOut(BaseModel):
    id: str
    occurred_at: datetime
    outcome: str
    worker_id: int | None
    worker_name: str | None
    score: float | None
    second_score: float | None
    margin: float | None
    reason_code: str | None
    candidates: list | None
    quality: dict | None
    snapshot_url: str | None
    review_status: str
    reviewed_worker_id: int | None
    reviewed_by: str | None
    embedder_name: str | None
    policy_version: str | None


class EventList(BaseModel):
    items: list[EventOut]
    total: int


class ReviewIn(BaseModel):
    action: str  # confirm | reject
    worker_id: int | None = None
    reviewer: str | None = None


class AttendanceRow(BaseModel):
    worker_id: int
    employee_code: str
    full_name: str
    work_date: date
    first_in: datetime
    last_seen: datetime


class AttendanceOut(BaseModel):
    date: date
    items: list[AttendanceRow]
    total: int
