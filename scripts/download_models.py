"""Download the approved face models into models/ and write models/MODELS.md.

Only files listed in MODELS are fetched. The AuraFace repository also contains
InsightFace non-commercial files; we never download those, and we assert they
are absent from models/.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

MODELS = [
    {
        "file": "face_detection_yunet_2023mar.onnx",
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "size": 232589,
        "role": "face detector (5 landmarks)",
        "license": "MIT (OpenCV Zoo)",
    },
    {
        "file": "face_recognition_sface_2021dec.onnx",
        "url": "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        "size": 38696353,
        "role": "primary face embedder (SFace, 128-d)",
        "license": "Apache-2.0 (OpenCV Zoo)",
    },
    {
        "file": "glintr100.onnx",
        "url": "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx",
        "size": 260694151,
        "role": "fallback face embedder (AuraFace, ResNet100, 512-d)",
        "license": "Apache-2.0 (per model card; training-data terms are the publisher's claim)",
    },
]

FORBIDDEN = [
    "scrfd_10g_bnkps.onnx",
    "2d106det.onnx",
    "genderage.onnx",
    "1k3d68.onnx",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main() -> int:
    MODELS_DIR.mkdir(exist_ok=True)
    rows = []
    for m in MODELS:
        dest = MODELS_DIR / m["file"]
        if not dest.exists() or dest.stat().st_size != m["size"]:
            print(f"downloading {m['file']} ...", flush=True)
            download(m["url"], dest)
        if dest.stat().st_size != m["size"]:
            print(f"SIZE MISMATCH for {m['file']}", file=sys.stderr)
            return 1
        rows.append((m, sha256(dest)))
        print(f"ok {m['file']} {dest.stat().st_size} bytes")

    present = [n for n in FORBIDDEN if (MODELS_DIR / n).exists()]
    if present:
        print(f"FORBIDDEN non-commercial files present: {present}", file=sys.stderr)
        return 1

    lines = ["# Model files", "", "Downloaded by scripts/download_models.py. Not committed to git.", "",
             "| File | Role | License | Size | SHA-256 | Source |", "|---|---|---|---|---|---|"]
    for m, digest in rows:
        lines.append(f"| {m['file']} | {m['role']} | {m['license']} | {m['size']} | {digest} | {m['url']} |")
    lines += ["", "Never use: " + ", ".join(FORBIDDEN) + " (InsightFace, non-commercial).", ""]
    (MODELS_DIR / "MODELS.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote models/MODELS.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
