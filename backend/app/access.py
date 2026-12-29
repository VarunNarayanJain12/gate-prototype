"""One shared access code in front of the whole site. A correct code sets a signed cookie; changing the code
signs everyone out. This is a simple lock for a demo, not user accounts."""
from __future__ import annotations

import hashlib
import hmac
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

COOKIE, KEEP_SECONDS = "gate_access", 7 * 24 * 3600
OPEN_PATHS = {"/login", "/health"}   # health shows no personal data and is needed by the deploy check
MAX_WRONG, WINDOW = 5, 15 * 60       # wrong codes per address, then wait
MAX_WRONG_ALL = 50                   # and from everywhere together


def _sign(code: str, expires: int) -> str:
    return hmac.new(code.encode(), f"gate|{expires}".encode(), hashlib.sha256).hexdigest()


def _valid(code: str, cookie: str | None) -> bool:
    expires, _, signature = (cookie or "").partition(".")
    if not (expires.isascii() and expires.isdigit() and signature.isascii()) or int(expires) < time.time():
        return False
    return hmac.compare_digest(signature, _sign(code, int(expires)))


def add_access_code(app: FastAPI, code: str) -> None:
    wrong: dict[str, deque] = defaultdict(deque)

    def recent(key: str) -> int:
        tries = wrong[key]
        while tries and tries[0] < time.time() - WINDOW:
            tries.popleft()
        n = len(tries)
        if not n:
            del wrong[key]
        return n

    @app.middleware("http")
    async def check(request: Request, call_next):
        if request.url.path in OPEN_PATHS or _valid(code, request.cookies.get(COOKIE)):
            return await call_next(request)
        if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
            return RedirectResponse("/login", status_code=303)
        return JSONResponse({"error": {"code": "locked", "message": "Please enter the access code."}}, status_code=401)

    @app.get("/login", include_in_schema=False)
    def login_page():
        return FileResponse(Path(__file__).parent / "static" / "login.html", headers={"Cache-Control": "no-store"})

    @app.post("/login", include_in_schema=False)
    async def login(request: Request, access_code: str = Form("", max_length=200)):
        who = request.client.host if request.client else "?"
        if recent(who) >= MAX_WRONG or recent("*") >= MAX_WRONG_ALL:
            return RedirectResponse("/login?wait", status_code=303)
        if not hmac.compare_digest(access_code.strip().encode(), code.encode()):
            for key in (who, "*"):
                wrong[key].append(time.time())
            return RedirectResponse("/login?wrong", status_code=303)
        wrong.pop(who, None)
        expires = int(time.time()) + KEEP_SECONDS
        out = RedirectResponse("/camera", status_code=303)
        out.set_cookie(COOKIE, f"{expires}.{_sign(code, expires)}", max_age=KEEP_SECONDS, httponly=True, samesite="lax",
                       secure=request.url.scheme == "https")
        return out
