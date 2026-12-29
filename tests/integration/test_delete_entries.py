"""Deleting single entries, with their files, and what that does to attendance (no models needed)."""
from datetime import date, datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.db.models import AttendanceDay, FaceEvent, FacePhoto, PlateEvent, Worker
from app.main import create_app
from app.settings import Settings

DAY = "/api/v1/attendance?date=2026-12-01"


class _NoFacePipeline:
    embedders = []
    quality = None


def at(hour):
    return datetime(2026, 12, 1, hour, tzinfo=timezone.utc)


@pytest.fixture
def client(tmp_path):
    data = tmp_path / "data"
    app = create_app(Settings(db_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=data), _NoFacePipeline())
    with TestClient(app) as c:
        def file(name):
            path = data / "snapshots" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
            return f"snapshots/{name}"
        with app.state.session_factory() as s:
            s.add_all([Worker(id=1, employee_code="A", full_name="Ann"), Worker(id=2, employee_code="B", full_name="Ben")])
            s.flush()
            s.add(FacePhoto(worker_id=1, file_path=file("face.jpg"), sha256="x", status="accepted"))
            s.add_all([FaceEvent(id="e1", outcome="PASS", worker_id=1, occurred_at=at(6), snapshot_path=file("e1.jpg")),
                       FaceEvent(id="e2", outcome="REVIEW", worker_id=2, review_status="confirmed", reviewed_worker_id=1,
                                 occurred_at=at(7), snapshot_path=file("e2.jpg")),
                       FaceEvent(id="e3", outcome="PASS", worker_id=1, occurred_at=at(9), snapshot_path=file("e3.jpg")),
                       FaceEvent(id="e4", outcome="PASS", worker_id=2, occurred_at=at(8), snapshot_path=file("e4.jpg"))])
            s.flush()
            s.add_all([AttendanceDay(worker_id=1, work_date=date(2026, 12, 1), first_in=at(6), last_seen=at(9), first_event_id="e1"),
                       AttendanceDay(worker_id=2, work_date=date(2026, 12, 1), first_in=at(8), last_seen=at(8), first_event_id="e4"),
                       PlateEvent(id="p1", outcome="APPROVED", snapshot_path=file("p1.jpg"), crop_path=file("p1_plate.jpg"))])
            s.commit()
        c.files = lambda: {p.name for p in (data / "snapshots").iterdir()}
        yield c


def rows(c):
    return {r["employee_code"]: (r["first_in"][11:13], r["last_seen"][11:13]) for r in c.get(DAY).json()["items"]}


def test_deleting_scans_corrects_the_day(client):
    assert rows(client) == {"A": ("06", "09"), "B": ("08", "08")}
    assert client.delete("/api/v1/face/events/e1").status_code == 204
    assert rows(client)["A"] == ("07", "09") and "e1.jpg" not in client.files()
    client.delete("/api/v1/face/events/e3")
    assert rows(client)["A"] == ("07", "07")
    client.delete("/api/v1/face/events/e2")
    assert rows(client) == {"B": ("08", "08")}
    assert client.delete("/api/v1/face/events/e1").status_code == 404


def test_deleting_attendance_keeps_the_scans(client):
    assert client.delete("/api/v1/attendance/1/2026-12-01").status_code == 204
    assert set(rows(client)) == {"B"} and client.get("/api/v1/face/events").json()["total"] == 4
    assert client.delete("/api/v1/attendance/1/2026-12-01").status_code == 404
    assert client.delete("/api/v1/face/events/e1").status_code == 204   # must not bring the day back
    assert set(rows(client)) == {"B"}


def test_deleting_a_worker_removes_only_their_things(client):
    assert client.delete("/api/v1/workers/1?permanent=true").status_code == 200
    assert client.get("/api/v1/workers/1").status_code == 404 and set(rows(client)) == {"B"}
    assert [e["id"] for e in client.get("/api/v1/face/events").json()["items"]] == ["e4"]
    assert client.files() == {"e4.jpg", "p1.jpg", "p1_plate.jpg"}


def test_deleting_a_plate_scan_removes_both_photos(client):
    assert client.delete("/api/v1/plates/events/p1").status_code == 204
    assert client.get("/api/v1/plates/events").json()["total"] == 0 and not {"p1.jpg", "p1_plate.jpg"} & client.files()
    assert client.delete("/api/v1/plates/events/p1").status_code == 404


def test_times_say_they_are_utc(client):
    assert client.get("/api/v1/face/events").json()["items"][0]["occurred_at"] == "2026-12-01T09:00:00Z"
    assert client.get("/api/v1/plates/events").json()["items"][0]["occurred_at"].endswith("Z")
    assert client.get("/health").json()["timezone"] == "Africa/Harare"
