"""Quality gates. Each check adds a reason code; thresholds come from config."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.core.types import FaceDetection, QualityReport


@dataclass(frozen=True)
class QualityConfig:
    min_det_score: float = 0.7
    min_face_px: int = 80
    min_blur: float = 60.0  # variance of Laplacian on the aligned crop
    brightness_range: tuple[float, float] = (40.0, 220.0)
    max_yaw_ratio: float = 0.35


def assess_quality(aligned_bgr: np.ndarray, det: FaceDetection, cfg: QualityConfig) -> QualityReport:
    reasons: list[str] = []
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    face_px = float(min(det.bbox[2], det.bbox[3]))

    # yaw proxy: horizontal nose offset from the eye midpoint, relative to eye distance
    eye_l, eye_r, nose = det.landmarks[0], det.landmarks[1], det.landmarks[2]
    eye_dist = float(np.linalg.norm(eye_r - eye_l)) or 1.0
    yaw = float(abs(nose[0] - (eye_l[0] + eye_r[0]) / 2.0) / eye_dist)

    if det.score < cfg.min_det_score:
        reasons.append("low_detection_score")
    if face_px < cfg.min_face_px:
        reasons.append("face_too_small")
    if blur < cfg.min_blur:
        reasons.append("too_blurry")
    if not cfg.brightness_range[0] <= brightness <= cfg.brightness_range[1]:
        reasons.append("bad_lighting")
    if yaw > cfg.max_yaw_ratio:
        reasons.append("face_turned_away")

    metrics = {"det_score": det.score, "face_px": face_px, "blur": blur,
               "brightness": brightness, "yaw_ratio": yaw}
    return QualityReport(passed=not reasons, reasons=reasons, metrics=metrics)
