"""File storage on disk. The database keeps only paths relative to the data directory."""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

_MAGIC = ((b"\xff\xd8\xff", ".jpg"), (b"\x89PNG\r\n\x1a\n", ".png"), (b"BM", ".bmp"), (b"RIFF", ".webp"))


def sniff_extension(data: bytes) -> str:
    for magic, ext in _MAGIC:
        if data.startswith(magic):
            return ext
    return ".bin"


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Storage:
    def __init__(self, data_dir: Path):
        self.root = Path(data_dir)

    def save_worker_photo(self, worker_id: int, data: bytes) -> str:
        rel = Path("photos") / "workers" / str(worker_id) / f"{uuid.uuid4().hex}{sniff_extension(data)}"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return rel.as_posix()

    def delete(self, rel_path: str) -> None:
        # never follow a path outside the data dir
        path = (self.root / rel_path).resolve()
        if self.root.resolve() in path.parents and path.exists():
            path.unlink()
