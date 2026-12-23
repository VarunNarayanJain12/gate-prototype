"""Approved plate list and plate checks through the API (no models needed)."""
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.settings import Settings


class _NoFacePipeline:           # the plate API never touches the face models
    embedders = []
    quality = None


@pytest.fixture()
def client(tmp_path):
    settings = Settings(db_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data")
    with TestClient(create_app(settings, _NoFacePipeline())) as c:
        yield c


def _add(c, *plates, **extra):
    return c.post("/api/v1/plates/approved", json={"plates": [{"plate": p, **extra} for p in plates]})


def test_add_list_and_country(client):
    r = _add(client, "abc 1234", "MH 12 AB 1234", "ZZ")
    body = r.json()
    assert r.status_code == 201 and body["added"] == 2 and body["skipped"] == 1
    assert [x["status"] for x in body["results"]] == ["added", "added", "invalid"]
    items = client.get("/api/v1/plates/approved").json()["items"]
    assert {(i["plate_norm"], i["country"]) for i in items} == {("ABC1234", "ZW"), ("MH12AB1234", "IN")}
    assert all(i["active_today"] for i in items)


def test_duplicates_are_skipped_and_deactivate_then_readd_reactivates(client):
    first = _add(client, "ABC 1234").json()["results"][0]
    assert _add(client, "abc-1234").json()["results"][0]["status"] == "already_approved"
    assert client.delete(f"/api/v1/plates/approved/{first['id']}").json()["is_active"] is False
    assert client.get("/api/v1/plates/approved").json()["total"] == 0
    again = _add(client, "ABC1234").json()["results"][0]
    assert again["status"] == "reactivated" and again["id"] == first["id"]


def test_check_uses_todays_list_and_validity_window(client):
    _add(client, "ABC 1234")
    _add(client, "AED 1733", valid_from=str(date.today() + timedelta(days=2)))     # not valid yet
    ok = client.post("/api/v1/plates/check", json={"text": "ABC1234", "confidence": 0.95}).json()
    assert (ok["outcome"], ok["country"]) == ("APPROVED", "ZW")
    future = client.post("/api/v1/plates/check", json={"text": "AED1733", "confidence": 0.95}).json()
    assert future["outcome"] == "NOT_APPROVED"
    near = client.post("/api/v1/plates/check", json={"text": "ABD1234", "confidence": 0.95}).json()
    assert (near["outcome"], near["reason"]) == ("REVIEW", "NEAR_MATCH") and near["candidates"][0]["plate"] == "ABC1234"
    fixed = client.post("/api/v1/plates/check", json={"text": "A8C1234", "confidence": 0.95}).json()
    assert fixed["reason"] == "MATCH_AFTER_CORRECTION" and fixed["corrections"] == [{"position": 1, "read": "8", "fixed_to": "B"}]


def test_update_and_audit_trail(client, tmp_path):
    pid = _add(client, "ABC1234").json()["results"][0]["id"]
    r = client.patch(f"/api/v1/plates/approved/{pid}", json={"owner_label": "Tendai Transport"})
    assert r.json()["owner_label"] == "Tendai Transport"
    client.delete(f"/api/v1/plates/approved/{pid}")
    import sqlite3
    con = sqlite3.connect(tmp_path / "t.db")
    assert [a[0] for a in con.execute("select action from approved_plate_audit order by id")] == ["create", "update", "deactivate"]


def test_unknown_plate_id_is_404(client):
    assert client.delete("/api/v1/plates/approved/999").status_code == 404
    assert client.patch("/api/v1/plates/approved/999", json={}).status_code == 404
