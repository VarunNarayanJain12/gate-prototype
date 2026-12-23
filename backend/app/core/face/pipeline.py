"""FacePipeline: detect -> quality -> align -> embed, with a fallback embedder.

Scan mode (all_models=False): use the first embedder that works; if the primary
raises, fall back to the next one. Enrollment mode (all_models=True): compute
every embedder so a worker has fingerprints for each model and the fallback can
match later. Fingerprints from different models are never compared.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app.core.face.aligner import align_face
from app.core.face.detector_yunet import YuNetDetector
from app.core.face.embedder_auraface import AuraFaceEmbedder
from app.core.face.embedder_sface import SFaceEmbedder
from app.core.face.quality import QualityConfig, assess_quality
from app.core.types import Embedding, FaceResult

log = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).resolve().parents[4] / "models"


class FacePipeline:
    def __init__(self, detector, embedders: list, quality: QualityConfig | None = None):
        if not embedders:
            raise ValueError("at least one embedder is required")
        self.detector = detector
        self.embedders = embedders  # primary first
        self.quality = quality or QualityConfig()

    @classmethod
    def default(cls, models_dir: Path = MODELS_DIR) -> "FacePipeline":
        embedders = []
        # primary first. SFace leads since the 2,053-worker test (see docs/PROJECT_LOG.md); AuraFace is the fallback.
        for factory, file in ((SFaceEmbedder, "face_recognition_sface_2021dec.onnx"),
                              (AuraFaceEmbedder, "glintr100.onnx")):
            try:
                embedders.append(factory(models_dir / file))
            except Exception:  # a broken or missing primary must not stop the fallback
                log.exception("could not load embedder from %s", file)
        return cls(YuNetDetector(models_dir / "face_detection_yunet_2023mar.onnx"), embedders)

    def process(self, image_bgr: np.ndarray, all_models: bool = False) -> FaceResult:
        faces = self.detector.detect(image_bgr)
        if not faces:
            return FaceResult(None, None, [], 0, "no_face")
        det = faces[0]  # largest face
        aligned = align_face(image_bgr, det.landmarks)
        report = assess_quality(aligned, det, self.quality)
        if not report.passed:
            return FaceResult(det, report, [], len(faces), "low_quality")

        embeddings: list[Embedding] = []
        failed: list[str] = []
        for emb in self.embedders:
            try:
                vec = emb.embed(aligned)
            except Exception:
                log.exception("embedder %s failed", emb.name)
                failed.append(emb.name)
                continue
            embeddings.append(Embedding(emb.name, emb.version, vec))
            if not all_models:
                break
        reason = "ok" if embeddings else "embedding_failed"
        return FaceResult(det, report, embeddings, len(faces), reason, failed)


def _main(paths: list[str]) -> int:
    pipe = FacePipeline.default()
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"{p}: cannot read image")
            continue
        t0 = time.perf_counter()
        res = pipe.process(img, all_models=True)
        ms = (time.perf_counter() - t0) * 1000
        q = res.quality.metrics if res.quality else {}
        print(f"{Path(p).name}: {res.reason} faces={res.n_faces} {ms:.0f}ms "
              f"models={[e.model_name for e in res.embeddings]} failed={res.failed_models} "
              f"quality={ {k: round(v, 2) for k, v in q.items()} } "
              f"reasons={res.quality.reasons if res.quality else []}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
