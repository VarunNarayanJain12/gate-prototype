"""Enrollment API end to end with the real models and a temp database."""
import json
from datetime import date, datetime, timezone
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
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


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


def _worker(client, code="E1", name="Lena Test"):
    r = client.post("/api/v1/workers", json={"employee_code": code, "full_name": name})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _upload(client, wid, named_bytes, tags=None):
    files = [("files", (n, b, "image/jpeg")) for n, b in named_bytes]
    data = {"tags": json.dumps(tags)} if tags else {}
    return client.post(f"/api/v1/workers/{wid}/photos", files=files, data=data)


def test_health(client, monkeypatch):
    monkeypatch.setenv("PALLETS_SHOW_MODELS", "false")
    assert "models" not in client.get("/health").json() and "sface" not in client.get("/health").text
    monkeypatch.setenv("PALLETS_SHOW_MODELS", "true")
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["models"] == ["sface", "auraface_glintr100"]
    assert body["db"] == "ok" and body["plate_models_loaded"] is False


def test_enroll_accepts_good_photos_and_stores_both_fingerprints(client, lena):
    wid = _worker(client)
    photos = [("a.jpg", _jpg(lena)), ("b.jpg", _jpg(cv2.convertScaleAbs(lena, alpha=1, beta=30))),
              ("c.jpg", _jpg(cv2.GaussianBlur(lena, (5, 5), 0)))]
    r = _upload(client, wid, photos, tags={"angle": "front", "lighting": "day"})
    assert r.status_code == 200
    body = r.json()
    assert [x["status"] for x in body["results"]] == ["accepted"] * 3
    assert any("at least 5" in w for w in body["warnings"])  # only 3 photos

    # both fingerprint models were stored for each photo
    from app.db.models import FaceEmbedding
    from app.db.session import make_session_factory
    with make_session_factory(client.app.state.engine)() as s:
        rows = s.query(FaceEmbedding).all()
        assert len(rows) == 6
        assert {r.model_name for r in rows} == {"auraface_glintr100", "sface"}
        assert {r.dim for r in rows} == {512, 128}
    photos_out = client.get(f"/api/v1/workers/{wid}/photos").json()
    assert photos_out[0]["tags"] == {"angle": "front", "lighting": "day"}
    assert (client.data_dir / photos_out[0]["url"].removeprefix("/files/")).exists()


def test_rejections_have_clear_reasons(client, lena):
    wid = _worker(client)
    tiny_face = cv2.imread(str(FIX / "messi5.jpg"))
    noise = np.random.default_rng(1).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    r = _upload(client, wid, [("small.jpg", _jpg(tiny_face)), ("noise.jpg", _jpg(noise)),
                              ("note.txt", b"hello"), ("ok.jpg", _jpg(lena)),
                              ("ok_again.jpg", _jpg(lena))])
    got = {x["filename"]: x for x in r.json()["results"]}
    assert got["small.jpg"]["status"] == "rejected" and "face_too_small" in got["small.jpg"]["reject_reason"]
    assert got["noise.jpg"]["reject_reason"] == "no_face_found"
    assert got["note.txt"]["reject_reason"] == "not_an_image"
    assert got["ok.jpg"]["status"] == "accepted"
    assert got["ok_again.jpg"]["reject_reason"] == "duplicate_photo"


def _enroll(client, code, name, images, **data):
    return client.post("/api/v1/workers/enroll", data={"employee_code": code, "full_name": name, **data},
                       files=[("files", (f"{i}.jpg", _jpg(im), "image/jpeg")) for i, im in enumerate(images)])


def _shades(img, *betas):
    return [cv2.convertScaleAbs(img, alpha=1, beta=b) for b in betas]


def test_same_person_is_stopped_before_anything_is_saved(client, lena):
    first = _enroll(client, "V001", "Original", _shades(lena, 0, 10)).json()["worker_id"]
    r = _enroll(client, "V002", "Same face again", _shades(lena, 20, 30))
    err = r.json()["error"]
    assert r.status_code == 409 and err["code"] == "same_person" and "Original (V001)" in err["message"]
    assert err["matches"][0]["worker_id"] == first and err["matches"][0]["photos"] == 2
    assert client.get("/api/v1/workers").json()["total"] == 1
    assert len(list((client.data_dir / "photos").rglob("*.jpg"))) == 2
    # a switched-off worker is still recognised
    client.delete(f"/api/v1/workers/{first}")
    r = _enroll(client, "V002", "Same face again", _shades(lena, 20, 30))
    assert r.status_code == 409 and r.json()["error"]["matches"][0]["status"] == "inactive"


def test_more_photos_for_the_same_worker_are_fine(client, lena):
    wid = _enroll(client, "V001", "Original", _shades(lena, 0, 10)).json()["worker_id"]
    assert _upload(client, wid, [("n.jpg", _jpg(_shades(lena, 25)[0]))]).status_code == 200
    again = _enroll(client, "V001", "Original", _shades(lena, 30))
    assert again.status_code == 200 and again.json()["worker_id"] == wid
    assert client.get("/api/v1/workers").json()["items"][0]["accepted_count"] == 4


def test_a_person_can_say_they_are_different(client, lena):
    a = _enroll(client, "T1", "Twin A", _shades(lena, 0, 10)).json()["worker_id"]
    r = _enroll(client, "T2", "Twin B", _shades(lena, 20, 30), different_person="true")
    assert r.status_code == 200 and any("possible duplicate" in w for w in r.json()["warnings"])
    photos = client.get(f"/api/v1/workers/{r.json()['worker_id']}/photos").json()
    assert photos[0]["tags"] == {"confirmed_different_from": [a]}
    assert client.get("/api/v1/workers/duplicates").json()["items"] == []   # already answered


def test_different_people_are_not_stopped(client, lena):
    other = cv2.resize(cv2.imread(str(FIX / "messi5.jpg")), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    assert _enroll(client, "A", "Lena", _shades(lena, 0, 10)).status_code == 200
    r = _enroll(client, "B", "Someone else", _shades(other, 0, 10))
    assert r.status_code == 200 and {x["status"] for x in r.json()["results"]} == {"accepted"}


def test_merge_moves_everything_to_the_worker_that_is_kept(client, lena):
    from app.db.models import AttendanceDay, FaceEvent
    a = _enroll(client, "V001", "Keep", _shades(lena, 0, 10)).json()["worker_id"]
    b = _worker(client, "V002", "Copy")
    _upload_different = client.post(f"/api/v1/workers/{b}/photos", data={"different_person": "true"},
                                    files=[("files", (f"{i}.jpg", _jpg(im), "image/jpeg")) for i, im in enumerate(_shades(lena, 20, 30))])
    assert _upload_different.status_code == 200
    with client.app.state.session_factory() as s:   # two scans on one day, the copy's first; and one more day for the copy
        def ev(i, w, day, hour):
            t = datetime(2026, 12, day, hour, tzinfo=timezone.utc)
            s.add(FaceEvent(id=i, outcome="PASS", worker_id=w, occurred_at=t)); s.flush()
            return t
        t1, t2, t3 = ev("e1", b, 1, 6), ev("e2", a, 1, 8), ev("e3", b, 2, 7)
        s.add_all([AttendanceDay(worker_id=b, work_date=date(2026, 12, 1), first_in=t1, last_seen=t1, first_event_id="e1"),
                   AttendanceDay(worker_id=a, work_date=date(2026, 12, 1), first_in=t2, last_seen=t2, first_event_id="e2"),
                   AttendanceDay(worker_id=b, work_date=date(2026, 12, 2), first_in=t3, last_seen=t3, first_event_id="e3")])
        s.commit()
    r = client.post(f"/api/v1/workers/{a}/merge", json={"from_worker_id": b})
    assert r.status_code == 200 and r.json()["accepted_count"] == 4
    assert [w["employee_code"] for w in client.get("/api/v1/workers").json()["items"]] == ["V001"]
    day = client.get("/api/v1/attendance", params={"date": "2026-12-01"}).json()["items"]
    assert len(day) == 1 and day[0]["first_in"] == "2026-12-01T06:00:00Z" and day[0]["last_seen"] == "2026-12-01T08:00:00Z"
    assert client.get("/api/v1/attendance", params={"date": "2026-12-02"}).json()["items"][0]["worker_id"] == a
    assert {e["worker_id"] for e in client.get("/api/v1/face/events").json()["items"]} == {a}
    scan = client.post("/api/v1/face/scan", files={"image": ("s.jpg", _jpg(lena), "image/jpeg")}).json()
    assert scan["outcome"] == "PASS" and scan["worker"]["id"] == a   # no longer "two workers look alike"
    assert client.post(f"/api/v1/workers/{a}/merge", json={"from_worker_id": a}).status_code == 422
    assert client.post(f"/api/v1/workers/{a}/merge", json={"from_worker_id": 999}).status_code == 404


def test_duplicates_already_saved_are_listed(client, lena):
    a, b = _worker(client, "V001", "One"), _worker(client, "V002", "Two")
    _upload(client, a, [("a.jpg", _jpg(lena)), ("a2.jpg", _jpg(_shades(lena, 10)[0]))])
    client.app.state.enrollment_service.policy.enrollment.duplicate_identity_threshold = 2   # as if the check had missed it
    _upload(client, b, [("b.jpg", _jpg(_shades(lena, 20)[0])), ("b2.jpg", _jpg(_shades(lena, 30)[0]))])
    client.app.state.enrollment_service.policy.enrollment.duplicate_identity_threshold = 0.6
    items = client.get("/api/v1/workers/duplicates").json()["items"]
    assert len(items) == 1 and [w["employee_code"] for w in items[0]["workers"]] == ["V001", "V002"]


def test_worker_errors_and_listing(client):
    _worker(client, "E1", "Alice")
    assert client.post("/api/v1/workers", json={"employee_code": "E1", "full_name": "X"}).status_code == 409
    assert client.get("/api/v1/workers/999").json()["error"]["code"] == "worker_not_found"
    assert client.post("/api/v1/workers", json={"employee_code": "", "full_name": "X"}).status_code == 422
    listing = client.get("/api/v1/workers", params={"query": "ali"}).json()
    assert listing["total"] == 1 and listing["items"][0]["full_name"] == "Alice"


def test_soft_delete_and_photo_delete(client, lena):
    wid = _worker(client)
    pid = _upload(client, wid, [("a.jpg", _jpg(lena))]).json()["results"][0]["photo_id"]
    assert client.delete(f"/api/v1/workers/{wid}/photos/{pid}").status_code == 204
    assert client.get(f"/api/v1/workers/{wid}/photos").json() == []
    assert client.delete(f"/api/v1/workers/{wid}").json()["status"] == "inactive"
    assert client.patch(f"/api/v1/workers/{wid}", json={"status": "active"}).json()["status"] == "active"
