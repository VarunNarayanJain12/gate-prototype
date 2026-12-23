"""Fallback embeddings with SFace (OpenCV Zoo, Apache-2.0), 128-d, via cv2.FaceRecognizerSF."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class SFaceEmbedder:
    name = "sface"
    version = "2021dec"
    dim = 128

    def __init__(self, model_path: str | Path):
        self._rec = cv2.FaceRecognizerSF.create(str(model_path), "")

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        # The input is already the 112x112 ArcFace-template crop, so skip SFace's own alignCrop.
        feat = self._rec.feature(aligned_bgr).astype(np.float32).reshape(-1)
        return feat / max(float(np.linalg.norm(feat)), 1e-12)

    def embed_batch(self, aligned_bgr: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.embed(a) for a in aligned_bgr])
