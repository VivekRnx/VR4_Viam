"""Per-run log: runs/<run-id>/log.jsonl plus camera snapshots.

Useful for the design explanation and for debugging what the brain saw."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import RUNS_DIR


class RunLog:
    def __init__(self, name: str = "run", quiet: bool = False):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir: Path = RUNS_DIR / f"{stamp}-{name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._f = (self.dir / "log.jsonl").open("a", encoding="utf-8")
        self.t0 = time.monotonic()
        self.quiet = quiet
        self._n = 0

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def __call__(self, event: str, **data: Any) -> None:
        rec = {"t": round(self.elapsed(), 2), "wall": datetime.now().isoformat(timespec="milliseconds"),
               "event": event, **data}
        self._f.write(json.dumps(rec, default=str) + "\n")
        self._f.flush()
        if not self.quiet:
            short = {k: v for k, v in data.items() if k not in ("status_raw",)}
            print(f"[{rec['t']:7.1f}s] {event:<18} {json.dumps(short, default=str)[:220]}")

    def save_image(self, data: bytes, mime: str, label: str) -> str:
        self._n += 1
        ext = "png" if "png" in mime else "jpg"
        path = self.dir / f"{self._n:03d}-{label}.{ext}"
        path.write_bytes(data)
        return str(path.relative_to(RUNS_DIR.parent))

    def close(self) -> None:
        self._f.close()
