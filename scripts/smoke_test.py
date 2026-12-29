"""End-to-end check of a running Gate server (local or deployed). Uses dry runs, so no events are logged.

    python scripts/smoke_test.py --base-url https://gatedemo.varunnarayanjain.me

Creates one temporary worker (removed at the end) and adds the five suggested test plates to the
approved list (they stay: they are the demo list). Prints PASS/FAIL per step and the time each took.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
PLATES = ["ABC 1234, Zim test truck", "ACD 9087", "KL 02 AY 6907", "KL 21 B 3784", "KL 24 U 7331, near-miss test"]
CASES = [  # photo, expected outcome
    ("zimbabwe/ABC1234.jpg", "APPROVED"), ("zimbabwe/ACD9087.jpg", "APPROVED"),
    ("india/KL02AY6907.jpg", "APPROVED"), ("india/KL21B3784.jpg", "APPROVED"),
    ("india/KL24U7337.jpg", "REVIEW"), ("india/KL01CR1247.jpg", "NOT_APPROVED"),
]
failures: list[str] = []
http = requests.Session()


def step(name, ok, detail="", secs=None):
    t = f" [{secs:.1f}s]" if secs is not None else ""
    print(f"{'PASS' if ok else 'FAIL'}  {name}{t}  {detail}")
    if not ok:
        failures.append(name)


def jpg(img) -> bytes:
    return cv2.imencode(".jpg", img)[1].tobytes()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    base = ap.parse_args().base_url.rstrip("/")
    api = f"{base}/api/v1"
    if os.environ.get("GATE_ACCESS_CODE"):   # the site's access code, if it has one
        http.post(f"{base}/login", data={"access_code": os.environ["GATE_ACCESS_CODE"]}, timeout=30)
    face = cv2.imread(str(ROOT / "tests/fixtures/lena.jpg"))

    r = http.get(f"{base}/health", timeout=30)
    step("health", r.status_code == 200 and r.json().get("status") == "ok", r.text[:150])

    code = f"SMOKE{int(time.time())}"
    wid = http.post(f"{api}/workers", json={"employee_code": code, "full_name": "Smoke Test"}, timeout=30).json()["id"]
    try:
        shifts = [0, 12, -12, 25, -20]
        files = [("files", (f"{i}.jpg", jpg(cv2.convertScaleAbs(face, alpha=1, beta=b)), "image/jpeg"))
                 for i, b in enumerate(shifts)]
        t = time.time()
        r = http.post(f"{api}/workers/{wid}/photos", files=files, timeout=300)
        step("enrol 5 photos", r.status_code == 200, r.text[:120], time.time() - t)

        t = time.time()
        r = http.post(f"{api}/face/scan", files={"image": ("s.jpg", jpg(face), "image/jpeg")},
                          data={"dry_run": "true"}, timeout=120)
        step("face scan: enrolled face", r.status_code == 200 and r.json().get("outcome") == "PASS",
             str(r.json().get("outcome")), time.time() - t)
        noise = np.random.default_rng(1).integers(0, 255, face.shape, dtype=np.uint8)
        r = http.post(f"{api}/face/scan", files={"image": ("n.jpg", jpg(noise), "image/jpeg")},
                          data={"dry_run": "true"}, timeout=120)
        step("face scan: no face in image", r.json().get("outcome") == "NO_FACE", str(r.json().get("outcome")))
    finally:
        http.delete(f"{api}/workers/{wid}", timeout=30)

    r = http.post(f"{api}/plates/approved", json={"plates": [
        {"plate": p.split(",")[0].strip(), "owner_label": (p.split(",")[1].strip() if "," in p else None)}
        for p in PLATES]}, timeout=30)
    step("add approved plates", r.status_code == 201, f"added={r.json().get('added')} skipped={r.json().get('skipped')}")

    for rel, want in CASES:
        path = ROOT / "data/test_plates" / rel
        t = time.time()
        r = http.post(f"{api}/plates/scan", files={"image": (path.name, path.read_bytes(), "image/jpeg")},
                          data={"dry_run": "true", "gate_code": "plate-1"}, timeout=120)
        got = r.json().get("outcome")
        step(f"plate scan {rel}", r.status_code == 200 and got == want,
             f"read={r.json().get('normalised')} got={got} want={want}", time.time() - t)

    r = http.get(f"{api}/plates/events", timeout=30)
    step("plate events list", r.status_code == 200, f"{len(r.json().get('items', []))} shown")
    step("camera page", http.get(f"{base}/camera", timeout=30).status_code == 200)
    print(f"\n{len(failures)} failed" if failures else "\nALL PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
