"""Gallery cache: keeps one in-memory matcher per fingerprint model.

It rebuilds itself when the database changes, detected by a cheap signature query
on every scan, so enrollments, photo deletions and worker status changes take
effect without any manual invalidation.
"""
from __future__ import annotations

import threading

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.face.matcher import GalleryMatcher, WorkerScore
from app.db.models import FaceEmbedding, Worker


class GalleryCache:
    def __init__(self, aggregation: str = "topk_mean", k: int = 2):
        self.aggregation, self.k = aggregation, k
        self._lock = threading.Lock()
        self._signature: tuple | None = None
        self._matchers: dict[tuple[str, str], GalleryMatcher] = {}

    @staticmethod
    def _active_filter():
        return (FaceEmbedding.is_active.is_(True), Worker.status == "active")

    def _signature_now(self, s: Session) -> tuple:
        row = s.execute(
            select(func.count(FaceEmbedding.id), func.max(FaceEmbedding.id), func.max(Worker.updated_at))
            .join(Worker, Worker.id == FaceEmbedding.worker_id)
            .where(*self._active_filter())
        ).one()
        return tuple(row)

    def _rebuild(self, s: Session) -> dict[tuple[str, str], GalleryMatcher]:
        rows = s.execute(
            select(FaceEmbedding.worker_id, FaceEmbedding.model_name, FaceEmbedding.model_version,
                   FaceEmbedding.vector)
            .join(Worker, Worker.id == FaceEmbedding.worker_id)
            .where(*self._active_filter())
        ).all()
        by_model: dict[tuple[str, str], tuple[list[int], list[np.ndarray]]] = {}
        for r in rows:
            ids, vecs = by_model.setdefault((r.model_name, r.model_version), ([], []))
            ids.append(r.worker_id)
            vecs.append(np.frombuffer(r.vector, dtype="<f4"))
        matchers = {}
        for key, (ids, vecs) in by_model.items():
            m = GalleryMatcher(self.aggregation, self.k)
            m.load(np.array(ids), np.stack(vecs))
            matchers[key] = m
        return matchers

    def match(self, s: Session, model_name: str, model_version: str, query: np.ndarray,
              top_n: int = 5) -> list[WorkerScore]:
        sig = self._signature_now(s)
        with self._lock:
            if sig != self._signature:
                self._matchers = self._rebuild(s)
                self._signature = sig
            matcher = self._matchers.get((model_name, model_version))
        return matcher.match(query, top_n) if matcher else []
