"""Plain data types shared by the core pipelines. No web or DB imports here."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[float, float, float, float]  # x, y, w, h in image pixels
    score: float
    # 5 landmarks, image-left first: eye, eye, nose, mouth corner, mouth corner
    landmarks: np.ndarray  # shape (5, 2), float32


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Embedding:
    model_name: str
    model_version: str
    vector: np.ndarray  # L2-normalised float32


@dataclass(frozen=True)
class FaceResult:
    """Result of running one image through the face pipeline."""

    detection: FaceDetection | None
    quality: QualityReport | None
    embeddings: list[Embedding]  # primary first; more than one when all_models=True
    n_faces: int
    reason: str  # "ok", "no_face", "low_quality", "embedding_failed"
    failed_models: list[str] = field(default_factory=list)

    @property
    def embedding(self) -> Embedding | None:
        """The embedding to use for matching: the first one that succeeded."""
        return self.embeddings[0] if self.embeddings else None
