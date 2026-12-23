"""Face embeddings with AuraFace glintr100.onnx (ResNet100, ArcFace-style) via onnxruntime."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


class AuraFaceEmbedder:
    name = "auraface_glintr100"
    version = "v1"

    def __init__(self, model_path: str | Path):
        self._sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        self.dim = int(self._sess.get_outputs()[0].shape[-1])

    def embed_batch(self, aligned_bgr: list[np.ndarray]) -> np.ndarray:
        # (x - 127.5) / 127.5, BGR -> RGB, NCHW: the ArcFace convention
        blob = cv2.dnn.blobFromImages(
            aligned_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        out = self._sess.run(None, {self._input: blob})[0].astype(np.float32)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        return self.embed_batch([aligned_bgr])[0]
