"""Plate scan, event log, review and debounce through the API, with a stand-in reader (no models)."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.plate.reader import PlateBox, PlateRead
from app.main import create_app
from app.settings import Settings


class _NoFacePipeline:
    embedders = []
    quality = None


class _FakeReader:
    engine = "fake"

    def __init__(self):
        self.reads: list[PlateRead] = []

    def read(self, image):
        return list(self.reads)


def _read(text, conf=0.95, size=100):
    return PlateRead(PlateBox(20, 20, 20 + size * 3, 20 + size, 0.9), text, conf)


@pytest.fixture()
def env(tmp_path):
    fake = _FakeReader()
    settings = Settings(db_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data")
    with TestClient(create_app(settings, _NoFacePipeline(), plate_reader_factory=lambda: fake)) as c:
        yield c, fake, tmp_path / "data"


def _jpg():
    img = np.full((240, 400, 3), 120, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _scan(c, **data):
    return c.post("/api/v1/plates/scan", files={"image": ("a.jpg", _jpg(), "image/jpeg")}, data=data)


def _add(c, *plates):
    c.post("/api/v1/plates/approved", json={"plates": [{"plate": p, "owner_label": "Truck 7"} for p in plates]})


def test_approved_plate_is_logged_with_snapshot_and_crop(env):
    c, fake, data = env
    _add(c, "ABC 1234")
    fake.reads = [_read("ABC1234")]
    r = _scan(c).json()
    assert (r["outcome"], r["reason"], r["country"]) == ("APPROVED", "EXACT_MATCH", "ZW")
    assert r["matched"]["owner_label"] == "Truck 7" and r["event_id"]
    assert (data / r["snapshot_url"].removeprefix("/files/")).exists()
    assert (data / r["crop_url"].removeprefix("/files/")).exists()
    ev = c.get("/api/v1/plates/events").json()
    assert ev["total"] == 1 and ev["items"][0]["matched_plate"] == "ABC 1234"


def test_same_plate_twice_in_a_row_is_logged_once(env):
    c, fake, _ = env
    _add(c, "ABC1234")
    fake.reads = [_read("ABC1234")]
    first, second = _scan(c).json(), _scan(c).json()
    assert not first["duplicate"] and second["duplicate"] and second["event_id"] == first["event_id"]
    assert c.get("/api/v1/plates/events").json()["total"] == 1


def test_near_match_goes_to_review_and_can_be_confirmed(env):
    c, fake, _ = env
    _add(c, "ABC1234")
    fake.reads = [_read("ABD1234")]
    r = _scan(c).json()
    assert (r["outcome"], r["reason"]) == ("REVIEW", "NEAR_MATCH")
    assert c.get("/api/v1/plates/events").json()["items"][0]["reason_code"] == "NEAR_MATCH"
    pending = c.get("/api/v1/plates/events", params={"review_status": "pending"}).json()
    assert pending["total"] == 1
    done = c.post(f"/api/v1/plates/events/{r['event_id']}/review", json={"action": "confirm", "reviewer": "sam"}).json()
    assert done["review_status"] == "confirmed" and done["matched_plate"] == "ABC1234"
    again = c.post(f"/api/v1/plates/events/{r['event_id']}/review", json={"action": "reject"})
    assert again.status_code == 409


def test_not_approved_no_plate_and_unreadable(env):
    c, fake, _ = env
    _add(c, "ABC1234")
    fake.reads = [_read("XYZ9876")]
    assert _scan(c).json()["outcome"] == "NOT_APPROVED"
    fake.reads = []
    assert _scan(c).json()["outcome"] == "NO_PLATE"
    fake.reads = [_read("QRS4455", conf=0.2)]
    assert _scan(c).json()["outcome"] == "UNREADABLE"


def test_dry_run_logs_nothing_and_biggest_plate_wins(env):
    c, fake, _ = env
    _add(c, "ABC1234")
    fake.reads = [_read("XYZ9876", size=40), _read("ABC1234", size=120)]
    r = _scan(c, dry_run="true").json()
    assert r["outcome"] == "APPROVED" and r["event_id"] is None and r["other_plates"][0]["text"] == "XYZ9876"
    assert c.get("/api/v1/plates/events").json()["total"] == 0


def test_bad_upload_and_unknown_gate(env):
    c, _, _ = env
    bad = c.post("/api/v1/plates/scan", files={"image": ("a.jpg", b"not an image", "image/jpeg")})
    assert bad.status_code == 400 and bad.json()["error"]["code"] == "not_an_image"
    assert _scan(c, gate_code="nope").status_code == 404
