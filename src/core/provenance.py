"""SHA-256 integrity helpers and strict RFC-8259 JSON serialization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file without buffering large blobs in RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_strict_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    """Serialize JSON disallowing NaN/Infinity tokens."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def read_strict_json(path: Path) -> Any:
    """Deserialize JSON rejecting non-standard NaN or Infinity tokens."""

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Invalid non-standard JSON constant {token!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
