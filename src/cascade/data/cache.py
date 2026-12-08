"""On-disk response cache, keyed by URL and query.

Why bother
----------
Calibration is the API-hungry part of Cascade: a single backtest pulls OHLCV for
hundreds of pools across several historical windows. Without a cache, every tweak
to the fitting code re-downloads the same candles, which is slow, burns a credit
allowance that the hackathon key caps at a fixed monthly figure, and makes
results depend on when you ran them.

Entries are plain JSON on disk under a hash of the request, which also means a
calibration run can be replayed exactly later -- useful when the number in a
write-up has to match the number in the repository.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

__all__ = ["DiskCache"]


class DiskCache:
    """A TTL'd JSON cache. Not thread-safe; one per client is the intended use."""

    def __init__(self, root: Path, ttl_seconds: int = 900) -> None:
        self.root = root
        self.ttl = ttl_seconds
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode()).hexdigest()
        # Shard by first two characters: a calibration run can leave tens of
        # thousands of entries, and flat directories of that size are slow to
        # stat on macOS.
        return self.root / digest[:2] / f"{digest}.json"

    @staticmethod
    def key_for(url: str, params: dict[str, Any] | None) -> str:
        items = sorted((params or {}).items())
        return url + "?" + "&".join(f"{k}={v}" for k, v in items)

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            self.misses += 1
            return None
        try:
            payload = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            self.misses += 1
            return None
        if self.ttl > 0 and time.time() - payload.get("_cached_at", 0) > self.ttl:
            self.misses += 1
            return None
        self.hits += 1
        return payload.get("body")

    def set(self, key: str, body: Any) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"_cached_at": time.time(), "body": body}))
        tmp.replace(path)

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}
