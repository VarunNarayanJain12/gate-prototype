"""Database tables (SQLAlchemy 2.0). Portable types only so Postgres is a config change.

Embeddings are stored as float32 blobs, one row per photo per model. Photos and
snapshots live on disk; the database stores only their paths.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone

import numpy as np
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import enums as E
from app.db.base import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


def vector_to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype="<f4").tobytes()


def blob_to_vector(blob: bytes, dim: int) -> np.ndarray:
    arr = np.frombuffer(blob, dtype="<f4")
    if arr.shape[0] != dim:
        raise ValueError(f"embedding has {arr.shape[0]} values, expected {dim}")
    return arr.copy()


class Site(Base):
    __tablename__ = "site"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))


class Gate(Base):
    __tablename__ = "gate"
    __table_args__ = (CheckConstraint(E.in_list("kind", E.GATE_KINDS), name="kind"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    site_id: Mapped[int] = mapped_column(ForeignKey("site.id"))
    code: Mapped[str] = mapped_column(String(50), unique=True)
    kind: Mapped[str] = mapped_column(String(10))
    name: Mapped[str] = mapped_column(String(200))


class Worker(Base):
    __tablename__ = "worker"
    __table_args__ = (
        CheckConstraint(E.in_list("status", E.WORKER_STATUS), name="status"),
        Index("ix_worker_status", "status"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    employee_code: Mapped[str] = mapped_column(String(50), unique=True)
    full_name: Mapped[str] = mapped_column(String(200))
    department: Mapped[str | None] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(10), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)

    photos: Mapped[list[FacePhoto]] = relationship(back_populates="worker", cascade="all, delete-orphan")


class FacePhoto(Base):
    __tablename__ = "face_photo"
    __table_args__ = (
        CheckConstraint(E.in_list("status", E.PHOTO_STATUS), name="status"),
        Index("ix_face_photo_worker_id", "worker_id"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    worker_id: Mapped[int] = mapped_column(ForeignKey("worker.id", ondelete="CASCADE"))
    file_path: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64))
    tags: Mapped[dict | None] = mapped_column(JSONType)  # angle, ppe, lighting
    quality_json: Mapped[dict | None] = mapped_column(JSONType)
    status: Mapped[str] = mapped_column(String(10))
    reject_reason: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    worker: Mapped[Worker] = relationship(back_populates="photos")
    embeddings: Mapped[list[FaceEmbedding]] = relationship(
        back_populates="photo", cascade="all, delete-orphan"
    )


class FaceEmbedding(Base):
    __tablename__ = "face_embedding"
    __table_args__ = (
        UniqueConstraint("photo_id", "model_name", "model_version", name="uq_face_embedding_photo_model"),
        Index("ix_face_embedding_model_active", "model_name", "model_version", "is_active"),
        Index("ix_face_embedding_worker_id", "worker_id"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    photo_id: Mapped[int] = mapped_column(ForeignKey("face_photo.id", ondelete="CASCADE"))
    worker_id: Mapped[int] = mapped_column(ForeignKey("worker.id", ondelete="CASCADE"))
    model_name: Mapped[str] = mapped_column(String(50))
    model_version: Mapped[str] = mapped_column(String(50))
    dim: Mapped[int] = mapped_column(Integer)
    vector: Mapped[bytes] = mapped_column(LargeBinary)
    detector_name: Mapped[str] = mapped_column(String(50))
    detector_version: Mapped[str] = mapped_column(String(50))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    photo: Mapped[FacePhoto] = relationship(back_populates="embeddings")

    def to_vector(self) -> np.ndarray:
        return blob_to_vector(self.vector, self.dim)


class FaceEvent(Base):
    """Log of every face scan attempt. Rows leave only when a person deletes them."""

    __tablename__ = "face_event"
    __table_args__ = (
        CheckConstraint(E.in_list("outcome", E.FACE_OUTCOMES), name="outcome"),
        CheckConstraint(E.in_list("liveness_status", E.LIVENESS), name="liveness"),
        CheckConstraint(E.in_list("review_status", E.REVIEW_STATUS), name="review"),
        Index("ix_face_event_occurred_at", "occurred_at"),
        Index("ix_face_event_worker_time", "worker_id", "occurred_at"),
        Index("ix_face_event_outcome_review", "outcome", "review_status"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    gate_id: Mapped[int | None] = mapped_column(ForeignKey("gate.id"))
    snapshot_path: Mapped[str | None] = mapped_column(String(500))
    outcome: Mapped[str] = mapped_column(String(15))
    worker_id: Mapped[int | None] = mapped_column(ForeignKey("worker.id"))
    score: Mapped[float | None] = mapped_column(Float)
    second_score: Mapped[float | None] = mapped_column(Float)
    margin: Mapped[float | None] = mapped_column(Float)
    reason_code: Mapped[str | None] = mapped_column(String(50))
    candidates: Mapped[list | None] = mapped_column(JSONType)  # top 3: worker_id + score
    quality: Mapped[dict | None] = mapped_column(JSONType)
    liveness_status: Mapped[str] = mapped_column(String(15), default="not_checked")
    policy_version: Mapped[str | None] = mapped_column(String(50))
    embedder_name: Mapped[str | None] = mapped_column(String(50))
    embedder_version: Mapped[str | None] = mapped_column(String(50))
    review_status: Mapped[str] = mapped_column(String(10), default="none")
    reviewed_by: Mapped[str | None] = mapped_column(String(100))
    reviewed_worker_id: Mapped[int | None] = mapped_column(ForeignKey("worker.id"))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    track_id: Mapped[str | None] = mapped_column(String(36))  # future tracking
    camera_id: Mapped[str | None] = mapped_column(String(50))  # future tracking


class AttendanceDay(Base):
    """One row per worker per day; derived from PASS events and confirmed reviews."""

    __tablename__ = "attendance_day"
    __table_args__ = (UniqueConstraint("worker_id", "work_date", name="uq_attendance_day_worker_date"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    worker_id: Mapped[int] = mapped_column(ForeignKey("worker.id"))
    work_date: Mapped[date] = mapped_column(Date)
    first_in: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    first_event_id: Mapped[str | None] = mapped_column(ForeignKey("face_event.id"))


class ApprovedPlate(Base):
    __tablename__ = "approved_plate"
    __table_args__ = (
        CheckConstraint(E.in_list("source", E.PLATE_SOURCE), name="source"),
        Index("ix_approved_plate_norm", "plate_norm"),
        # only one ACTIVE row per normalised plate
        Index(
            "uq_approved_plate_active_norm",
            "plate_norm",
            unique=True,
            sqlite_where=text("is_active = 1"),
            postgresql_where=text("is_active"),
        ),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    plate_raw: Mapped[str] = mapped_column(String(30))
    plate_norm: Mapped[str] = mapped_column(String(30))
    owner_label: Mapped[str | None] = mapped_column(String(200))
    vehicle_note: Mapped[str | None] = mapped_column(String(200))
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    source: Mapped[str] = mapped_column(String(10), default="manual")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class ApprovedPlateAudit(Base):
    __tablename__ = "approved_plate_audit"
    __table_args__ = (CheckConstraint(E.in_list("action", E.AUDIT_ACTIONS), name="action"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    plate_id: Mapped[int | None] = mapped_column(ForeignKey("approved_plate.id"))
    action: Mapped[str] = mapped_column(String(12))
    before: Mapped[dict | None] = mapped_column(JSONType)
    after: Mapped[dict | None] = mapped_column(JSONType)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    actor: Mapped[str | None] = mapped_column(String(100))


class PlateEvent(Base):
    """Log of every plate scan attempt. Rows leave only when a person deletes them."""

    __tablename__ = "plate_event"
    __table_args__ = (
        CheckConstraint(E.in_list("outcome", E.PLATE_OUTCOMES), name="outcome"),
        CheckConstraint(E.in_list("country", E.COUNTRIES), name="country"),
        CheckConstraint(E.in_list("review_status", E.REVIEW_STATUS), name="review"),
        Index("ix_plate_event_occurred_at", "occurred_at"),
        Index("ix_plate_event_normalised", "normalised_text"),
        Index("ix_plate_event_outcome", "outcome"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    gate_id: Mapped[int | None] = mapped_column(ForeignKey("gate.id"))
    snapshot_path: Mapped[str | None] = mapped_column(String(500))
    crop_path: Mapped[str | None] = mapped_column(String(500))
    raw_text: Mapped[str | None] = mapped_column(String(50))
    normalised_text: Mapped[str | None] = mapped_column(String(50))
    read_confidence: Mapped[float | None] = mapped_column(Float)
    det_confidence: Mapped[float | None] = mapped_column(Float)
    country: Mapped[str] = mapped_column(String(10), default="UNKNOWN")
    country_rule_id: Mapped[str | None] = mapped_column(String(50))
    outcome: Mapped[str] = mapped_column(String(15))
    reason_code: Mapped[str | None] = mapped_column(String(40))
    matched_plate_id: Mapped[int | None] = mapped_column(ForeignKey("approved_plate.id"))
    match_cost: Mapped[float | None] = mapped_column(Float)
    candidates: Mapped[list | None] = mapped_column(JSONType)
    detector_name: Mapped[str | None] = mapped_column(String(50))
    detector_version: Mapped[str | None] = mapped_column(String(50))
    reader_name: Mapped[str | None] = mapped_column(String(50))
    reader_version: Mapped[str | None] = mapped_column(String(50))
    policy_version: Mapped[str | None] = mapped_column(String(50))
    review_status: Mapped[str] = mapped_column(String(10), default="none")
    reviewed_by: Mapped[str | None] = mapped_column(String(100))
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    track_id: Mapped[str | None] = mapped_column(String(36))  # future tracking


class ImportBatch(Base):
    __tablename__ = "import_batch"
    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(300))
    rows_total: Mapped[int] = mapped_column(Integer, default=0)
    rows_added: Mapped[int] = mapped_column(Integer, default=0)
    rows_updated: Mapped[int] = mapped_column(Integer, default=0)
    rows_skipped: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[list | None] = mapped_column(JSONType)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvalRun(Base):
    __tablename__ = "eval_run"
    __table_args__ = (CheckConstraint(E.in_list("kind", E.EVAL_KINDS), name="kind"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(10))
    config_snapshot: Mapped[dict | None] = mapped_column(JSONType)
    dataset_path: Mapped[str] = mapped_column(String(500))
    report_path: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
