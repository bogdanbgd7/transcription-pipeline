"""File storage. Local filesystem for dev; the interface is intentionally narrow
so it can be swapped for S3/Supabase Storage in production without touching callers."""
from pathlib import Path
from typing import BinaryIO

from app.config import settings


class LocalStorage:
    def __init__(self, base_dir: Path = settings.storage_dir):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, key: str, source: BinaryIO) -> Path:
        """Stream a file-like object to disk under the given key. Returns the path."""
        path = self.base_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            # Stream in chunks so we don't load the whole file into memory.
            while chunk := source.read(1024 * 1024):
                f.write(chunk)
        return path

    def path_for(self, key: str) -> Path:
        return self.base_dir / key

    def exists(self, key: str) -> bool:
        return (self.base_dir / key).exists()

    def delete(self, key: str) -> None:
        p = self.base_dir / key
        if p.exists():
            p.unlink()


storage = LocalStorage()
