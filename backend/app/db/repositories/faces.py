"""Face photo and embedding queries."""
from __future__ import annotations

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import FaceEmbedding, FacePhoto, Worker


def photo_exists(s: Session, worker_id: int, sha256: str) -> bool:
    return s.scalar(
        select(FacePhoto.id).where(FacePhoto.worker_id == worker_id, FacePhoto.sha256 == sha256,
                                   FacePhoto.status == "accepted")
    ) is not None


def photos_for_worker(s: Session, worker_id: int) -> list[FacePhoto]:
    return list(s.scalars(select(FacePhoto).where(FacePhoto.worker_id == worker_id).order_by(FacePhoto.id)))


def accepted_count(s: Session, worker_id: int) -> int:
    return len(list(s.scalars(select(FacePhoto.id).where(
        FacePhoto.worker_id == worker_id, FacePhoto.status == "accepted"))))


def other_workers_best_match(s: Session, model_name: str, model_version: str, vector: np.ndarray,
                             exclude_worker_id: int) -> tuple[int, float] | None:
    """Highest cosine similarity between `vector` and active workers' embeddings (not this worker)."""
    rows = s.execute(
        select(FaceEmbedding.worker_id, FaceEmbedding.vector, FaceEmbedding.dim)
        .join(Worker, Worker.id == FaceEmbedding.worker_id)
        .where(FaceEmbedding.model_name == model_name, FaceEmbedding.model_version == model_version,
               FaceEmbedding.is_active.is_(True), Worker.status == "active",
               FaceEmbedding.worker_id != exclude_worker_id)
    ).all()
    if not rows:
        return None
    mat = np.stack([np.frombuffer(r.vector, dtype="<f4") for r in rows])
    scores = mat @ vector
    i = int(np.argmax(scores))
    return rows[i].worker_id, float(scores[i])
