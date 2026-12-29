"""Pick a few sharp, evenly spread photos from a video."""
from __future__ import annotations

from pathlib import Path

import cv2


def pick_frames(video: Path, out_dir: Path, n: int = 12, step: int = 6, max_side: int = 1600) -> list[dict]:
    """Split the video into n equal parts and keep the sharpest frame of each (skips motion blur)."""
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])   # leave the PC usable
    try:
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30
        if not cap.isOpened() or total < 1:
            raise ValueError("This file could not be opened as a video.")
        step = min(step, max(1, total // (n * 3)))   # short clips: look at more of the frames
        best: dict[int, tuple] = {}
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, img = cap.retrieve()
                if ok:
                    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
                    sharp = cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                    part = min(n - 1, i * n // total)
                    if part not in best or sharp > best[part][0]:
                        scale = max_side / max(img.shape[:2])   # shrink now: full-size frames would fill a small server
                        best[part] = (sharp, i, cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                                      if scale < 1 else img.copy())
            i += 1
    finally:
        cap.release()
    if not best:
        raise ValueError("No frames could be read from this video.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    result = []
    for k, part in enumerate(sorted(best), 1):
        _, idx, img = best[part]
        name = f"{k:02d}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        (out_dir / name).write_bytes(buf.tobytes())
        result.append({"file": name, "second": round(idx / fps, 1)})
    return result
