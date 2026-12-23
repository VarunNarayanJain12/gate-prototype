"""Face detection with YuNet (OpenCV Zoo, MIT) through cv2.FaceDetectorYN."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.core.types import FaceDetection

MAX_SIDE = 1280  # detect on a downscaled copy of big photos, then scale boxes back


class YuNetDetector:
    name = "yunet"
    version = "2023mar"

    def __init__(self, model_path: str | Path, score_threshold: float = 0.7, nms: float = 0.3):
        self._model_path = str(model_path)
        self._score_threshold = score_threshold
        self._nms = nms
        self._det = cv2.FaceDetectorYN.create(
            self._model_path, "", (320, 320), score_threshold, nms, 5000
        )

    def detect(self, image_bgr: np.ndarray) -> list[FaceDetection]:
        h, w = image_bgr.shape[:2]
        scale = min(1.0, MAX_SIDE / max(h, w))
        img = image_bgr if scale == 1.0 else cv2.resize(
            image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
        ih, iw = img.shape[:2]
        self._det.setInputSize((iw, ih))
        _, faces = self._det.detect(img)
        if faces is None:
            return []
        out: list[FaceDetection] = []
        for row in faces:
            x, y, bw, bh = (row[0:4] / scale).tolist()
            lm = (row[4:14].reshape(5, 2) / scale).astype(np.float32)
            out.append(FaceDetection((x, y, bw, bh), float(row[14]), lm))
        out.sort(key=lambda d: d.bbox[2] * d.bbox[3], reverse=True)
        return out
