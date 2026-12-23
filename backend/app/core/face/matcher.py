"""In-memory gallery matcher: cosine similarity of a query against every stored template.

Each worker has several templates (photos). Per-worker score is either the best
template ("max") or the mean of the best k templates ("topk_mean"), which is
steadier when one template happens to be a lucky match.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WorkerScore:
    worker_id: int
    score: float
    n_templates: int


class GalleryMatcher:
    def __init__(self, aggregation: str = "topk_mean", k: int = 2):
        if aggregation not in ("max", "topk_mean"):
            raise ValueError(f"unknown aggregation {aggregation!r}")
        self.aggregation = aggregation
        self.k = max(1, k)
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._groups: list[tuple[int, np.ndarray]] = []  # (worker_id, row indices)

    def __len__(self) -> int:
        return len(self._groups)

    def load(self, worker_ids: np.ndarray, matrix: np.ndarray) -> None:
        """worker_ids[i] owns row i of matrix (rows are unit-length vectors)."""
        self._matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        self._groups = []
        for wid in np.unique(worker_ids):
            self._groups.append((int(wid), np.where(worker_ids == wid)[0]))

    def match(self, query: np.ndarray, top_n: int = 5) -> list[WorkerScore]:
        if not self._groups:
            return []
        sims = self._matrix @ query.astype(np.float32)
        out: list[WorkerScore] = []
        for wid, idx in self._groups:
            s = np.sort(sims[idx])[::-1]
            if self.aggregation == "max" or len(s) == 1:
                score = float(s[0])
            else:
                score = float(s[: self.k].mean())
            out.append(WorkerScore(wid, score, len(idx)))
        out.sort(key=lambda w: w.score, reverse=True)
        return out[:top_n]
