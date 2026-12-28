"""Append-only audit log where each entry contains the hash of the one before it.

Editing, reordering or removing an entry in the middle breaks the chain. With AUDIT_HMAC_KEY
set, someone without the key cannot rebuild a valid chain either. Cutting entries off the END
is not detectable from the file alone: store the latest hash somewhere else for that.
"""

import hashlib
import hmac
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


class AuditLog:
    """One process per file. Use a database if you run several server workers."""

    def __init__(self, path: Path, key: str = ""):
        self.path = path
        self._key = key.encode()
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = self.read()
        self._last = entries[-1]["hash"] if entries else GENESIS

    def _digest(self, entry: dict) -> str:
        body = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()
        if self._key:
            return hmac.new(self._key, body, hashlib.sha256).hexdigest()
        return hashlib.sha256(body).hexdigest()

    def append(self, **fields) -> None:
        with self._lock:
            entry = {
                "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                **fields,
                "prev": self._last,
            }
            entry["hash"] = self._digest(entry)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            self._last = entry["hash"]

    def read(self, limit: int | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in (lines[-limit:] if limit else lines)]

    def verify(self) -> tuple[bool, str]:
        prev = GENESIS
        count = 0
        try:
            for count, entry in enumerate(self.read(), 1):
                claimed = entry.pop("hash")
                if entry["prev"] != prev or not hmac.compare_digest(claimed, self._digest(entry)):
                    return False, f"entry {count} was changed, moved or follows a removed entry"
                prev = claimed
        except (KeyError, ValueError):
            return False, f"the log is not readable after entry {count}"
        return True, f"{count} entries verified"
