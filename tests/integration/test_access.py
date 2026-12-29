"""The shared access code in front of the site."""
import pytest
from fastapi.testclient import TestClient

from app import access
from app.main import create_app
from app.settings import Settings

CODE = "test-code-123"


class _NoFacePipeline:
    embedders = []
    quality = None


def site(tmp_path, code=CODE):
    s = Settings(db_url=f"sqlite:///{(tmp_path / 't.db').as_posix()}", data_dir=tmp_path / "data", access_code=code)
    return TestClient(create_app(s, _NoFacePipeline(), pallets_enabled=True), follow_redirects=False)


@pytest.fixture
def client(tmp_path):
    with site(tmp_path) as c:
        yield c


def login(c, code):
    return c.post("/login", data={"access_code": code})


def test_everything_is_locked_without_the_code(client):
    photo = client.app.state.settings.data_dir / "photos" / "a.jpg"
    photo.parent.mkdir(parents=True)
    photo.write_bytes(b"x")
    for path in ("/camera", "/api/v1/workers", "/api/v1/pallets/videos", "/files/photos/a.jpg", "/docs", "/openapi.json", "/pallets.js",
                 "//camera", "/login/", "/health/../camera"):
        assert client.get(path).status_code in (401, 307, 404) and b"openapi" not in client.get(path).content, path
    assert client.get("/files/photos/a.jpg").status_code == 401
    assert client.post("/api/v1/pallets/videos/x/count").status_code == 401
    page = client.get("/camera", headers={"accept": "text/html"})
    assert page.status_code == 303 and page.headers["location"] == "/login"
    assert client.get("/health").status_code == 200 and client.get("/login").status_code == 200


def test_right_code_opens_and_a_changed_code_locks_again(client, tmp_path):
    r = login(client, CODE)
    assert r.headers["location"] == "/camera" and "httponly" in r.headers["set-cookie"].lower()
    assert client.get("/camera").status_code == 200 and client.get("/api/v1/workers").status_code == 200
    with site(tmp_path, "another-code-9") as other:
        other.cookies.set(access.COOKIE, client.cookies[access.COOKIE])
        assert other.get("/camera").status_code == 401


def test_forged_and_expired_cookies_fail(client):
    for bad in ("1", "9999999999.", "9999999999.abc", "x.y", "1." + access._sign(CODE, 1), "²." + "a" * 64):
        assert not access._valid(CODE, bad)


def test_guessing_is_slowed_down(client):
    for _ in range(access.MAX_WRONG):
        assert login(client, "nope").headers["location"] == "/login?wrong"
    assert login(client, CODE).headers["location"] == "/login?wait"
    assert client.get("/camera").status_code == 401


def test_no_code_means_no_lock(tmp_path):
    with site(tmp_path, "") as c:
        assert c.get("/camera").status_code == 200
