"""Enrollment API end to end with the real models and a temp database."""
import json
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


def test_health(client):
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


def test_duplicate_identity_warning_across_workers(client, lena):
    first = _worker(client, "E1", "Original")
    _upload(client, first, [("a.jpg", _jpg(lena))])
    second = _worker(client, "E2", "Same face again")
    r = _upload(client, second, [("b.jpg", _jpg(cv2.convertScaleAbs(lena, alpha=1, beta=20)))])
    assert any(f"worker id {first}" in w and "possible duplicate" in w for w in r.json()["warnings"])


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
