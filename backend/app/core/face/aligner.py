"""Align a face to the standard 112x112 ArcFace template using 5 landmarks."""
from __future__ import annotations

import cv2
import numpy as np

# Standard ArcFace 112x112 template (image-left eye first).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face(image_bgr: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    matrix, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32), ARCFACE_TEMPLATE * (size / 112.0), method=cv2.LMEDS
    )
    if matrix is None:
        raise ValueError("could not estimate alignment from landmarks")
    return cv2.warpAffine(image_bgr, matrix, (size, size), borderValue=0.0)
