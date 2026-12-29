"""Scan, event log, review queue and attendance, end to end with the real models."""
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.face.pipeline import MODELS_DIR, FacePipeline
from app.main import create_app
from app.settings import Settings

FIX = Path(__file__).resolve().parents[1] / "fixtures"
pytestmark = pytest.mark.skipif(not (MODELS_DIR / "glintr100.onnx").exists(),
                                reason="models not downloaded")


def _jpg(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture(scope="module")
def shared_pipeline():
    return FacePipeline.default()


@pytest.fixture()
def client(tmp_path, shared_pipeline):
    settings = Settings(db_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data")
    with TestClient(create_app(settings, shared_pipeline)) as c:
        c.data_dir = tmp_path / "data"
        yield c


@pytest.fixture(scope="module")
def lena():
    return cv2.imread(str(FIX / "lena.jpg"))


@pytest.fixture(scope="module")
def stranger():
    return cv2.resize(cv2.imread(str(FIX / "messi5.jpg")), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)


def _variants(img):
    return [img, cv2.convertScaleAbs(img, alpha=1, beta=25), cv2.GaussianBlur(img, (3, 3), 0),
            img[10:500, 10:500], cv2.convertScaleAbs(img, alpha=0.9, beta=-10)]


def _enroll(client, code, name, images):
    wid = client.post("/api/v1/workers", json={"employee_code": code, "full_name": name}).json()["id"]
    files = [("files", (f"{i}.jpg", _jpg(im), "image/jpeg")) for i, im in enumerate(images)]
    r = client.post(f"/api/v1/workers/{wid}/photos", files=files, data={"different_person": "true"})   # lets tests make twins
    assert all(x["status"] == "accepted" for x in r.json()["results"]), r.json()
    return wid


def _scan(client, img, **data):
    return client.post("/api/v1/face/scan", files={"image": ("s.jpg", _jpg(img), "image/jpeg")}, data=data)


def test_known_worker_passes_and_is_logged_with_snapshot_and_attendance(client, lena):
    wid = _enroll(client, "E1", "Lena", _variants(lena))
    r = _scan(client, cv2.convertScaleAbs(lena, alpha=1, beta=15), gate_code="face-1")
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == "PASS" and body["worker"]["id"] == wid
    assert body["score"] > 0.5 and body["reason_code"] == "MATCH"
    assert (client.data_dir / body["snapshot_url"].removeprefix("/files/")).exists()
    assert client.get(body["snapshot_url"]).status_code == 200   # served by /files

    ev = client.get(f"/api/v1/face/events/{body['event_id']}").json()
    assert ev["outcome"] == "PASS" and ev["worker_name"] == "Lena" and ev["policy_version"] == "face-policy-v1"

    today = client.get("/api/v1/attendance").json()
    assert today["total"] == 1 and today["items"][0]["employee_code"] == "E1"

    # a second scan the same day updates last_seen, never duplicates the day
    _scan(client, lena)
    assert client.get("/api/v1/attendance").json()["total"] == 1


def test_stranger_is_denied_and_not_marked_present(client, lena, stranger):
    _enroll(client, "E1", "Lena", _variants(lena))
    body = _scan(client, stranger).json()
    assert body["outcome"] == "DENY" and body["worker"] is None and body["reason_code"] == "NO_MATCH"
    assert client.get("/api/v1/attendance").json()["total"] == 0


def test_no_face_and_low_quality_outcomes(client, lena):
    _enroll(client, "E1", "Lena", _variants(lena))
    noise = np.random.default_rng(2).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    assert _scan(client, noise).json()["outcome"] == "NO_FACE"
    small = cv2.imread(str(FIX / "messi5.jpg"))  # a 31 px face
    body = _scan(client, small).json()
    assert body["outcome"] == "LOW_QUALITY" and "face_too_small" in body["reason_code"]
    assert client.get("/api/v1/attendance").json()["total"] == 0


def test_empty_gallery_denies_with_clear_reason(client, lena):
    body = _scan(client, lena).json()
    assert body["outcome"] == "DENY" and body["reason_code"] == "NO_ENROLLED_WORKERS"


def test_dry_run_changes_nothing(client, lena):
    _enroll(client, "E1", "Lena", _variants(lena))
    body = _scan(client, lena, dry_run="true").json()
    assert body["outcome"] == "PASS" and body["event_id"] is None and body["dry_run"] is True
    assert client.get("/api/v1/face/events").json()["total"] == 0
    assert client.get("/api/v1/attendance").json()["total"] == 0


def test_two_lookalike_workers_go_to_review_and_a_person_resolves_it(client, lena):
    a = _enroll(client, "E1", "Twin A", _variants(lena))
    b = _enroll(client, "E2", "Twin B", _variants(lena))
    body = _scan(client, lena).json()
    assert body["outcome"] == "REVIEW" and body["reason_code"] == "AMBIGUOUS"
    assert body["worker"]["unconfirmed"] is True
    assert client.get("/api/v1/attendance").json()["total"] == 0          # not present yet

    pending = client.get("/api/v1/face/events", params={"review_status": "pending"}).json()
    assert pending["total"] == 1
    eid = pending["items"][0]["id"]
    r = client.post(f"/api/v1/face/events/{eid}/review", json={"action": "confirm", "worker_id": b,
                                                              "reviewer": "guard1"})
    assert r.status_code == 200 and r.json()["review_status"] == "confirmed"
    att = client.get("/api/v1/attendance").json()
    assert att["total"] == 1 and att["items"][0]["worker_id"] == b
    # the same event cannot be reviewed twice
    assert client.post(f"/api/v1/face/events/{eid}/review", json={"action": "reject"}).status_code == 409
    assert a != b


def test_rejecting_a_review_marks_nobody_present(client, lena):
    _enroll(client, "E1", "Twin A", _variants(lena))
    _enroll(client, "E2", "Twin B", _variants(lena))
    eid = _scan(client, lena).json()["event_id"]
    r = client.post(f"/api/v1/face/events/{eid}/review", json={"action": "reject"})
    assert r.json()["review_status"] == "rejected"
    assert client.get("/api/v1/attendance").json()["total"] == 0


def test_inactive_worker_cannot_pass_and_gallery_refreshes_on_its_own(client, lena):
    wid = _enroll(client, "E1", "Lena", _variants(lena))
    assert _scan(client, lena, dry_run="true").json()["outcome"] == "PASS"
    client.delete(f"/api/v1/workers/{wid}")                      # soft delete
    assert _scan(client, lena, dry_run="true").json()["outcome"] == "DENY"
    client.patch(f"/api/v1/workers/{wid}", json={"status": "active"})
    assert _scan(client, lena, dry_run="true").json()["outcome"] == "PASS"


def test_bad_requests(client, lena):
    assert client.post("/api/v1/face/scan", files={"image": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert _scan(client, lena, gate_code="nope").status_code == 404
    assert client.post("/api/v1/face/events/none/review", json={"action": "confirm"}).status_code == 404
    day = datetime.now(timezone.utc).date().isoformat()
    assert client.get("/api/v1/attendance", params={"date": day}).status_code == 200
