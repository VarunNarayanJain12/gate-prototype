"""Enrollment: turn uploaded photos into stored face fingerprints for one worker."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.core.face.pipeline import FacePipeline
from app.db.models import FaceEmbedding, FacePhoto, Worker, vector_to_blob
from app.db.repositories import faces as faces_repo
from app.services.storage import Storage, sha256_of
from app.settings import FacePolicy


@dataclass
class PhotoOutcome:
    filename: str
    status: str  # "accepted" | "rejected"
    reject_reason: str | None = None
    photo_id: int | None = None
    quality: dict = field(default_factory=dict)


@dataclass
class EnrollmentResult:
    results: list[PhotoOutcome]
    warnings: list[str]


class SamePersonError(Exception):
    def __init__(self, matches: list[dict]):
        m = matches[0]
        super().__init__(f"This face is already enrolled as {m['full_name']} ({m['employee_code']}).")
        self.matches = matches


class EnrollmentService:
    def __init__(self, pipeline: FacePipeline, storage: Storage, policy: FacePolicy):
        self.pipeline = pipeline
        self.storage = storage
        self.policy = policy

    def add_photos(self, s: Session, worker_id: int, files: list[tuple[str, bytes]],
                   tags: dict | None = None, different_person: bool = False) -> EnrollmentResult:
        """Raises SamePersonError, saving nothing, when the photos show somebody who is already enrolled.
        different_person=True means a person looked and said they are not the same (twins, relatives)."""
        outcomes: list[PhotoOutcome] = []
        warnings: list[str] = []
        max_bytes = self.policy.enrollment.max_upload_mb * 1024 * 1024
        primary = self.pipeline.embedders[0]

        checked, seen = [], set()
        for filename, data in files:
            digest = sha256_of(data)
            reason, detail = ("duplicate_photo", None) if digest in seen else self._check(s, worker_id, data, digest, max_bytes)
            if reason is None:
                seen.add(digest)
            checked.append((filename, data, digest, reason, detail))
        matches = self._same_person(s, worker_id, [d["result"] for *_, reason, d in checked if reason is None])
        if matches and not different_person:
            raise SamePersonError(matches)
        if matches:   # keep a record of the decision with the photos
            tags = {**(tags or {}), "confirmed_different_from": [m["worker_id"] for m in matches]}

        for filename, data, digest, reason, detail in checked:
            quality = detail["quality"] if detail else {}
            if reason is not None:
                outcomes.append(self._reject(s, worker_id, filename, data, digest, reason, quality, tags))
                continue

            result = detail["result"]
            rel = self.storage.save_worker_photo(worker_id, data)
            photo = FacePhoto(worker_id=worker_id, file_path=rel, sha256=digest, tags=tags,
                              quality_json=quality, status="accepted")
            s.add(photo)
            s.flush()
            for emb in result.embeddings:
                s.add(FaceEmbedding(
                    photo_id=photo.id, worker_id=worker_id, model_name=emb.model_name,
                    model_version=emb.model_version, dim=int(emb.vector.shape[0]),
                    vector=vector_to_blob(emb.vector), detector_name=self.pipeline.detector.name,
                    detector_version=self.pipeline.detector.version,
                ))
            outcomes.append(PhotoOutcome(filename, "accepted", photo_id=photo.id, quality=quality))

            if result.n_faces > 1:
                warnings.append(f"{filename}: {result.n_faces} faces found; the largest was used")
            primary_emb = next((e for e in result.embeddings if e.model_name == primary.name), None)
            if primary_emb is not None:
                other = faces_repo.other_workers_best_match(
                    s, primary_emb.model_name, primary_emb.model_version, primary_emb.vector, worker_id)
                if other and other[1] >= self.policy.enrollment.duplicate_identity_threshold:
                    warnings.append(
                        f"{filename}: looks like worker id {other[0]} "
                        f"(similarity {other[1]:.2f}); possible duplicate enrollment")
            missing = [e.name for e in self.pipeline.embedders if e.name not in
                       [x.model_name for x in result.embeddings]]
            if missing:
                warnings.append(f"{filename}: no fingerprint for {missing}; fallback not available for it")

        s.flush()
        accepted = faces_repo.accepted_count(s, worker_id)
        if accepted < self.policy.enrollment.min_photos:
            warnings.append(
                f"worker has {accepted} accepted photos; at least "
                f"{self.policy.enrollment.min_photos} are recommended (angles, cap, PPE, lighting)")
        return EnrollmentResult(outcomes, warnings)

    # --- helpers -------------------------------------------------------------------------

    def _same_person(self, s: Session, worker_id: int, results: list) -> list[dict]:
        """Other workers that at least two of these photos look like (or the only photo, if there is one)."""
        primary = self.pipeline.embedders[0]
        hits: dict[int, list[float]] = {}
        own = 0.0
        vectors = [(e.model_name, e.model_version, e.vector) for r in results for e in r.embeddings if e.model_name == primary.name]
        for name, version, vector in vectors:
            for other, score in faces_repo.best_match_per_worker(s, name, version, vector).items():
                if other == worker_id:
                    own = max(own, score)
                elif score >= self.policy.enrollment.duplicate_identity_threshold:
                    hits.setdefault(other, []).append(score)
        found = []
        for other, scores in sorted(hits.items(), key=lambda kv: -max(kv[1])):
            # more photos for a worker they already match at least as well: that is not a new enrolment
            if len(scores) >= min(2, len(vectors)) and own < max(scores):
                w = s.get(Worker, other)
                found.append({"worker_id": w.id, "employee_code": w.employee_code, "full_name": w.full_name,
                              "status": w.status, "similarity": round(max(scores), 2), "photos": len(scores)})
        return found

    def _check(self, s: Session, worker_id: int, data: bytes, digest: str, max_bytes: int):
        """Returns (reject_reason | None, {"result", "quality"} | None)."""
        if len(data) > max_bytes:
            return "file_too_large", None
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return "not_an_image", None
        if faces_repo.photo_exists(s, worker_id, digest):
            return "duplicate_photo", None
        result = self.pipeline.process(image, all_models=True)
        quality = dict(result.quality.metrics) if result.quality else {}
        if result.reason == "no_face":
            return "no_face_found", {"quality": quality}
        if result.reason == "low_quality":
            return ",".join(result.quality.reasons), {"quality": quality}
        if result.reason != "ok":
            return result.reason, {"quality": quality}
        return None, {"result": result, "quality": quality}

    def _reject(self, s, worker_id, filename, data, digest, reason, quality, tags) -> PhotoOutcome:
        # Rejected photos are not kept on disk; only the reason is recorded.
        photo = FacePhoto(worker_id=worker_id, file_path="", sha256=digest, tags=tags,
                          quality_json=quality, status="rejected", reject_reason=reason[:200])
        s.add(photo)
        s.flush()
        return PhotoOutcome(filename, "rejected", reason, photo.id, quality)
