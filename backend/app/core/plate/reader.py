"""Plate reader: find plates in a photo, read their text.

Detector sits behind a small interface so it can be swapped for a
permissively licensed one in the product (YOLOv9 is GPL-3.0).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import re

import numpy as np


@dataclass(frozen=True)
class PlateBox:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


@dataclass(frozen=True)
class PlateRead:
    box: PlateBox
    text: str
    confidence: float  # worst per-character confidence (cautious)


class PlateDetector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[PlateBox]: ...


class YoloV9Detector:
    def __init__(self, model: str = "yolo-v9-t-640-license-plate-end2end") -> None:
        from open_image_models import LicensePlateDetector

        self._det = LicensePlateDetector(detection_model=model)

    def detect(self, image_bgr: np.ndarray) -> list[PlateBox]:
        out = []
        for d in self._det.predict(image_bgr):
            b = d.bounding_box
            out.append(PlateBox(int(b.x1), int(b.y1), int(b.x2), int(b.y2), float(d.confidence)))
        return sorted(out, key=lambda p: -p.confidence)


def _clean(txt: str) -> str:
    """Keep A-Z/0-9 and drop the small 'IND' hologram text some Indian plates carry."""
    t = re.sub(r"[^A-Z0-9]", "", txt.upper())
    if len(t) >= 12 and "IND" in t:      # the longest valid Indian plate is 11 characters
        t = t.replace("IND", "", 1)
    return t


class PlateReader:
    """engine 'rapidocr' (default; handles stacked 2-row plates) or 'fast-plate-ocr'."""

    def __init__(self, detector: PlateDetector | None = None, engine: str = "rapidocr",
                 ocr_model: str = "cct-s-v2-global-model", pad: float = 0.05,
                 stacked_below: float = 2.6) -> None:
        self.detector = detector or YoloV9Detector()
        self.engine, self._pad, self.stacked_below = engine, pad, stacked_below
        if engine == "rapidocr":
            from rapidocr import RapidOCR

            self._rapid = RapidOCR()
        else:
            from fast_plate_ocr import LicensePlateRecognizer

            self._ocr = LicensePlateRecognizer(ocr_model)

    def read_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        if self.engine == "rapidocr":
            return self._read_rapid(crop_bgr)
        h, w = crop_bgr.shape[:2]
        if w / max(h, 1) < self.stacked_below:
            top, bot = crop_bgr[: h // 2 + h // 12], crop_bgr[h // 2 - h // 12:]
            (t1, c1), (t2, c2) = self._read_line(top), self._read_line(bot)
            return t1 + t2, min(c1, c2)
        return self._read_line(crop_bgr)

    def _read_rapid(self, crop: np.ndarray) -> tuple[str, float]:
        r = self._rapid(crop)
        if r.txts is None or not len(r.txts):
            return "", 0.0
        # group text pieces into rows by vertical position, then read each row left to right
        pieces = [(float(bx[:, 1].mean()), float(bx[:, 1].max() - bx[:, 1].min()), float(bx[:, 0].mean()), t, sc)
                  for bx, t, sc in zip(r.boxes, r.txts, r.scores)]
        pieces.sort()
        gap = 0.35 * float(np.median([p[1] for p in pieces]))
        rows, cur = [], [pieces[0]]
        for p in pieces[1:]:
            if p[0] - cur[-1][0] > gap:
                rows.append(cur); cur = []
            cur.append(p)
        rows.append(cur)
        items = [(0, 0, 0, p[3], p[4]) for row in rows for p in sorted(row, key=lambda q: q[2])]
        items = [(None, i[3], i[4]) for i in items]
        text = _clean("".join(i[1] for i in items))
        return text, float(min(i[2] for i in items))

    def _read_line(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        p = self._ocr.run(crop_bgr, return_confidence=True)[0]
        conf = p.char_probs
        c = float(np.min(conf[: len(p.plate.rstrip("_"))])) if conf is not None and len(p.plate.rstrip("_")) else 0.0
        return p.plate.replace("_", "").strip().upper(), c

    def read(self, image_bgr: np.ndarray) -> list[PlateRead]:
        h, w = image_bgr.shape[:2]
        reads = []
        for b in self.detector.detect(image_bgr):
            px, py = int((b.x2 - b.x1) * self._pad), int((b.y2 - b.y1) * self._pad)
            crop = image_bgr[max(0, b.y1 - py):min(h, b.y2 + py), max(0, b.x1 - px):min(w, b.x2 + px)]
            if crop.size == 0:
                continue
            text, conf = self.read_crop(crop)
            reads.append(PlateRead(b, text, conf))
        return reads
