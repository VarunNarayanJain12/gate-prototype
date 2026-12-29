"""Request and response shapes for the workers and enrollment API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class WorkerCreate(BaseModel):
    employee_code: str = Field(min_length=1, max_length=50)
    full_name: str = Field(min_length=1, max_length=200)
    department: str | None = Field(default=None, max_length=100)


class WorkerUpdate(BaseModel):
    full_name: str | None = Field(default=None, min_length=1, max_length=200)
    department: str | None = Field(default=None, max_length=100)
    status: str | None = Field(default=None, pattern="^(active|inactive)$")


class WorkerOut(BaseModel):
    id: int
    employee_code: str
    full_name: str
    department: str | None
    status: str
    photo_count: int = 0
    accepted_count: int = 0


class WorkerList(BaseModel):
    items: list[WorkerOut]
    total: int


class PhotoOut(BaseModel):
    id: int
    status: str
    reject_reason: str | None
    tags: dict | None
    quality: dict | None
    url: str | None


class PhotoResultOut(BaseModel):
    filename: str
    status: str
    reject_reason: str | None = None
    photo_id: int | None = None
    quality: dict = {}


class EnrollmentOut(BaseModel):
    worker_id: int
    results: list[PhotoResultOut]
    warnings: list[str]
