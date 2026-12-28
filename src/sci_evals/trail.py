"""Tamper-evident SHA-256 hash-chained audit trail for experimental eval runs."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any


class EvalAuditTrail:
    """Append-only SHA-256 chained JSONL record of every eval registration, run, ruling, and decision."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _last_hash(self) -> str:
        if not self.path.is_file():
            return "GENESIS"
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "GENESIS"
        return str(json.loads(lines[-1])["entry_hash"])

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        prev = self._last_hash()
        body = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "event_type": event_type,
            "prev_hash": prev,
            "payload": payload,
        }
        entry_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        record = {**body, "entry_hash": entry_hash}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def verify(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"valid": True, "entries": 0, "tampered_indices": []}
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        prev = "GENESIS"
        tampered: list[int] = []
        for idx, line in enumerate(lines):
            rec = json.loads(line)
            expected_hash = rec.get("entry_hash")
            body = {k: v for k, v in rec.items() if k != "entry_hash"}
            actual_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
            if rec.get("prev_hash") != prev or actual_hash != expected_hash:
                tampered.append(idx)
            prev = str(expected_hash)
        return {"valid": len(tampered) == 0, "entries": len(lines), "tampered_indices": tampered}
