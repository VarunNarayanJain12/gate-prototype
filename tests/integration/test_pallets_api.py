import json
import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.pallet import counter
from app.core.pallet.schema import Analysis, checks
from app.main import create_app
from app.services.pallet_service import write_json
from app.settings import Settings

API = "/api/v1/pallets"


class _NoFacePipeline:           # the pallet pages never touch the face models
    embedders = []
    quality = None


def answer(total=10, layers=(6, 4)):
    return {"summary": "s", "background": "b", "people_visible": 0, "other_observations": [], "image_quality": "ok",
            "pallets": [{"pallet_id": 1, "item_type": "carton", "brand": "B", "product": "P", "pack_size": "1x1",
                         "item_colour": "white", "visible_count": 8, "estimated_total": total, "confidence": "high",
                         "layers": [{"layer": i + 1, "count": c, "basis": "seen", "note": ""} for i, c in enumerate(layers)],
                         "counting_notes": "", "stacking": "", "wrapping": "", "damage": "", "label_text": [],
                         "pallet_base": ""}]}


def body(text):
    return {"steps": [{"type": "thought"}, {"type": "model_output", "content": [{"type": "text", "text": text}]}],
            "usage": {"total_tokens": 5}}


def make(tmp_path, enabled=True):
    settings = Settings(db_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data")
    return create_app(settings, _NoFacePipeline(), pallets_enabled=enabled)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("PALLETS_SHOW_MODELS", "true")
    source = tmp_path / "data" / "pallets" / "source"
    source.mkdir(parents=True)
    w = cv2.VideoWriter(str(source / "clip 1.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    rng = np.random.default_rng(0)
    for i in range(60):
        img = rng.integers(0, 255, (240, 320, 3), np.uint8)
        w.write(cv2.GaussianBlur(img, (31, 31), 0) if i % 5 else img)
    w.release()
    with TestClient(make(tmp_path)) as c:
        c.root = tmp_path / "data" / "pallets"
        yield c


def test_layer_sum_is_checked():
    assert checks(Analysis.model_validate(answer())) == []
    assert "add up to 10" in checks(Analysis.model_validate(answer(total=12)))[0]


def test_schema_has_no_refs():
    s = counter._schema()
    assert "$ref" not in json.dumps(s) and "pallets" in s["properties"]
    assert json.dumps(s).count('"additionalProperties": false') == 3   # analysis, pallet, layer


def test_busy_model_falls_back_and_is_recorded(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")

    def handler(req):
        busy = json.loads(req.content)["model"] == "gemini-4-hydrogen"
        return httpx.Response(503, json={"error": {"message": "busy"}}) if busy else httpx.Response(200, json=body(json.dumps(answer())))

    cfg = counter.PalletConfig(gemini_api_key="k", _env_file=None)
    _, meta = counter.analyse([tmp_path / "a.jpg"], cfg, httpx.Client(transport=httpx.MockTransport(handler)), lambda s: None)
    assert meta["model"] == "gemini-helium"
    always = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(counter.CountError, match="busy"):
        counter.analyse([tmp_path / "a.jpg"], cfg, always, lambda s: None)


def paid(tmp_path, replies):
    """Run the paid route against scripted replies; returns (result or error, models called, requests)."""
    (tmp_path / "a.jpg").write_bytes(b"x")
    sent, left = [], list(replies)

    def handler(req):
        sent.append(json.loads(req.content))
        r = left.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    cfg = counter.PalletConfig(ai_provider="cheaper", cheaper_inference_api_key="k", pallet_model="main",
                        pallet_backups="spare,never", _env_file=None)
    try:
        out = counter.analyse([tmp_path / "a.jpg"], cfg, httpx.Client(transport=httpx.MockTransport(handler)), lambda s: None)
    except counter.CountError as e:
        out = e
    return out, [x["model"] for x in sent], sent


def chat(text, cost=0.02):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": {"cost": cost}})


def test_paid_route_uses_main_model_with_no_retention(tmp_path):
    (res, meta), models, sent = paid(tmp_path, [chat(json.dumps(answer()))])
    assert res.pallets[0].estimated_total == 10 and models == ["main"] and sent[0]["zdr"] is True
    assert meta["backup_used"] is False and meta["cost"] == 0.02


@pytest.mark.parametrize("bad,called", [
    ([httpx.Response(503), httpx.Response(503)], ["main", "main", "spare"]),
    ([httpx.ReadTimeout("slow")], ["main", "spare"]),
    ([httpx.Response(404)], ["main", "spare"]),
    ([chat('{"summary":')], ["main", "spare"])])
def test_paid_route_moves_to_backup_once(tmp_path, bad, called):
    (_, meta), models, _ = paid(tmp_path, bad + [chat(json.dumps(answer()), 0.07)])
    assert models == called and meta["model"] == "spare" and meta["backup_used"] is True
    assert meta["cost"] == (0.09 if bad[0].__class__ is httpx.Response and bad[0].status_code == 200 else 0.07)


def test_paid_route_stops(tmp_path):
    out, models, _ = paid(tmp_path, [httpx.Response(503)] * 3)
    assert "busy" in str(out) and models == ["main", "main", "spare"]
    out, models, _ = paid(tmp_path, [httpx.Response(402, json={"error": {"message": "no credits"}})])
    assert "no credits" in str(out) and models == ["main"]


def test_analyse_retries_then_parses(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    calls = []

    def handler(req):
        calls.append(json.loads(req.content))
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, json=body(json.dumps(answer())))

    cfg = counter.PalletConfig(gemini_api_key="k", _env_file=None)
    res, meta = counter.analyse([tmp_path / "a.jpg"], cfg, httpx.Client(transport=httpx.MockTransport(handler)), lambda s: None)
    assert res.pallets[0].estimated_total == 10 and len(calls) == 2 and calls[0]["store"] is False


@pytest.mark.parametrize("resp,msg", [(httpx.Response(400, json={"error": {"message": "bad key"}}), "bad key"),
                                      (httpx.Response(200, json=body('{"summary":')), "not complete JSON")])
def test_analyse_errors_are_readable(tmp_path, resp, msg):
    (tmp_path / "a.jpg").write_bytes(b"x")
    with pytest.raises(counter.CountError, match=msg):
        counter.analyse([tmp_path / "a.jpg"], counter.PalletConfig(gemini_api_key="k", _env_file=None),
                       httpx.Client(transport=httpx.MockTransport(lambda r: resp)), lambda s: None)


def test_full_flow(client, monkeypatch):
    seen = {}

    def fake(photos):
        seen["n"] = len(photos)
        assert all(p.exists() for p in photos)
        return Analysis.model_validate(answer()), {"model": "m", "seconds": 1, "usage": {}, "backup_used": True, "cost": 0.03}

    monkeypatch.setattr(counter, "analyse", fake)
    assert client.get(API + "/videos").json()["videos"][0]["id"] == "clip_1"
    assert client.get(API + "/videos/clip_1/results").json() == []
    r = client.post(API + "/videos/clip_1/count").json()
    assert seen["n"] == 12 and r["result"]["pallets"][0]["estimated_total"] == 10
    assert "the backup was used" in r["checks"][0] and r["cost"] == 0.03
    assert client.get(API + "/videos/clip_1/photos/1").headers["content-type"] == "image/jpeg"
    client.put(API + "/videos/clip_1/confirmed", json={"count": 11})
    v = client.get(API + "/videos").json()["videos"][0]
    assert (v["total"], v["confirmed"]) == (10, 11)


def test_comparison_runs_are_listed(client):
    write_json(client.root / "compare.json", {"spent": 0.01, "runs": {"cheap/clip_1": {
        "total": 10, "layers": [[6, 4]], "cost": 0.002, "seconds": 3, "usage": {}, "result": answer()}}})
    assert [r["model"] for r in client.get(API + "/videos/clip_1/results").json()] == ["cheap"]
    assert client.get(API + "/compare").json()["models"]["cheap"]["clip_1"]["total"] == 10
    assert client.get(API + "/videos").json()["videos"][0]["total"] == 10


def test_normal_run_joins_the_comparison(client):
    run = {"total": 10, "layers": [[6, 4]], "cost": 0.002, "seconds": 3, "usage": {}, "result": answer()}
    write_json(client.root / "compare.json", {"spent": 0.01, "runs": {"cheap/clip_1": run}})
    write_json(client.root / "results" / "clip_1.json", {"model": "main", "cost": 0.02, "seconds": 5, "result": answer()})
    models = client.get(API + "/compare").json()["models"]
    assert set(models) == {"cheap", "main"} and models["main"]["clip_1"]["total"] == 10


def test_bad_requests(client):
    assert client.get(API + "/videos/..%2f..%2fapp/file").status_code == 404
    assert client.post(API + "/videos", files={"file": ("x.exe", b"1")}).status_code == 415
    vid = client.post(API + "/videos", files={"file": ("x.mp4", b"not a video")}).json()["id"]
    assert client.post(API + f"/videos/{vid}/count").status_code == 502


def test_files_never_serves_videos_or_the_database(client):
    data = client.root.parent
    (data / "app.db").write_bytes(b"secret")
    (data / "photos").mkdir()
    (data / "photos" / "a.jpg").write_bytes(b"ok")
    assert client.get("/files/photos/a.jpg").status_code == 200
    for path in ("app.db", "photos/..%2fapp.db", "photos/..%5capp.db", "Photos/..%2fapp.db", ".%2fapp.db",
                 "pallets/source/clip%201.avi", "PALLETS/source/clip%201.avi", "photos/..%2fpallets/source/clip%201.avi"):
        assert client.get("/files/" + path).status_code == 404, path


def test_switched_off_means_no_pallet_routes(tmp_path):
    with TestClient(make(tmp_path, enabled=False)) as c:
        assert c.get("/health").json()["pallets"] is False
        assert c.get(API + "/videos").status_code == 404 and c.get("/pallets.js").status_code == 404


def test_main_model_answer_is_shown_before_other_models(client, monkeypatch):
    monkeypatch.setenv("PALLET_MODEL", "good")
    run = {"layers": [[6, 4]], "cost": 0.002, "seconds": 3, "usage": {}}
    write_json(client.root / "compare.json", {"spent": 0, "runs": {
        "weak/clip_1": {**run, "total": 9, "result": answer(9, (5, 4))}, "good/clip_1": {**run, "total": 10, "result": answer()}}})
    assert [r["model"] for r in client.get(API + "/videos/clip_1/results").json()] == ["good", "weak"]
    assert client.get(API + "/videos").json()["videos"][0]["total"] == 10


def test_viewers_never_receive_model_names_or_costs(client, monkeypatch):
    run = {"total": 10, "layers": [[6, 4]], "cost": 0.0021, "seconds": 3, "usage": {"cost": 0.0021}, "result": answer()}
    write_json(client.root / "compare.json", {"spent": 0.01, "runs": {"secretmodel/clip_1": run, "other/clip_1": run}})
    monkeypatch.setenv("PALLETS_SHOW_MODELS", "false")
    monkeypatch.setenv("PALLET_MODEL", "secretmodel")
    monkeypatch.setattr(counter, "analyse", lambda photos: (Analysis.model_validate(answer()), {
        "model": "secretmodel", "provider": "cheaper", "seconds": 1, "usage": {"cost": 0.0021}, "backup_used": True, "cost": 0.0021}))
    shown = client.get(API + "/videos/clip_1/results")
    assert len(shown.json()) == 1 and shown.json()[0]["result"]["pallets"][0]["estimated_total"] == 10
    for r in (shown, client.get(API + "/videos"), client.post(API + "/videos/clip_1/count")):
        assert r.status_code == 200 and not any(x in r.text for x in ("secretmodel", "cheaper", "cost", "usage", "0.0021"))
    assert client.get(API + "/compare").status_code == 404


def test_deleting_a_video_removes_everything_made_from_it(client):
    run = {"total": 10, "layers": [[6, 4]], "cost": 0.002, "seconds": 3, "usage": {}, "result": answer()}
    write_json(client.root / "compare.json", {"spent": 0.5, "runs": {"m/clip_1": run, "m/other": run}})
    write_json(client.root / "results" / "clip_1.json", {"model": "m", "result": answer()})
    write_json(client.root / "frames" / "clip_1" / "frames.json", [])
    write_json(client.root / "truth.json", {"clip_1": 3, "other": 4})
    assert client.delete(API + "/videos/clip_1").status_code == 204
    assert client.get(API + "/videos").json()["videos"] == []
    left = {p.relative_to(client.root).as_posix() for p in client.root.rglob("*") if p.is_file()}
    assert left == {"compare.json", "truth.json"} and "clip_1" not in (client.root / "compare.json").read_text() + (client.root / "truth.json").read_text()
    assert client.delete(API + "/videos/clip_1").status_code == 404
